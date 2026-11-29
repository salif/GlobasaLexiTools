# Assign pool glyphs to the symbols of each slot of the Globasa print script (Python reference search).
# Cost of a slot assignment a (symbol -> pool glyph):
#   sum_x f_x * complexity(a_x)/mean                       simple glyphs for frequent symbols
#   + CONFUSION * sum_{x<y} W_xy * Q(a_x, a_y)             look-alikes cost by misreading %
#   + TIE * sum_x f_x * write_ms(a_x)/mean                 tie-breaker: quick, one-stroke glyphs
#   + CONSISTENCY * sum_x dis(a_x, partner glyph of x)     a consonant keeps a similar form in every
#     position (user): onset <-> medial, final, half; flat per letter, so where compactness weighs
#     little (rare positions) the onset form wins. A reduced form may only DROP strokes of the onset
#     form (user): identical 0, REMOVE_COST per dropped stroke, MINOR_COST for another topological
#     minor (features collapsed or cut, user; topo.py); otherwise .5 + .5 x topological distance
# The consistency terms depend only on the partner slot's current glyphs, so each slot stays a
# per-glyph (unit) cost: slots are solved in ROUNDS of coordinate descent, onset first.
# f = symbol rate per block (block_stats.json), W = misreading % (+ FLOOR future risk), Q = P + Pr + Pr^T,
# P = exp(-D^2 / 2 tau^2) upright, Pr the same for glyph i rotated 180 deg against glyph j (boustrophedon).
# Hard: glyphs distinct; no pair closer than HARD_TAU * tau upright or rotated; blank only for the empty symbol.
# Search: print_script/search.py (Python reference) or globasa_fast.anneal_slot (Rust), RESTARTS chains.
# Inputs: print_script/out/block_stats.json, print_script/cache/ (glyph_pool.py).
# Writes print_script/out/assignment.json.
import json
import multiprocessing
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
sys.path.insert(0, B.ROOT)
from fast_ext import fast
import search
import topo

CACHE = os.path.join(B.ROOT, "print_script", "cache")
OUT = os.path.join(B.ROOT, "print_script", "out")
CONFUSION = 1.0
TIE = .05                 # tie-breaker weight relative to complexity (like LATIN_MS in the shorthand)
FLOOR = .05               # % misreading for every pair: new words may collide (FUTURE_RISK_PCT, shorthand)
SEP_WEIGHT = .5           # % for separator vs consonant: misreading it breaks the word (assumption)
TAU_FACTOR = .5           # tau = TAU_FACTOR x 10th percentile of pool distances in the slot
HARD_TAU = .3
RATE_FLOOR = 1e-5         # symbols unseen in the corpus still get a glyph
RESTARTS, STEPS, SEED = 16, 6000, 7
REMOVE_COST = .15        # per stroke dropped from the onset form in a reduced form
MINOR_COST = .25         # reduced form is a topological minor (strokes collapsed, cut or bent)
CONSISTENCY = .03        # per letter; about the complexity cost of a symbol at 3% of blocks
ROUNDS = 2
T0, T1 = 1.0, 1e-4        # temperature schedule, relative to the median |cost change|
EMPTY = "∅"
SYMBOLS = {"onset": list(B.CONSONANTS), "medial": list("rlyw"),
           "vowel": list("aeiou"),
           "final": list("nlrmsyw"), "half": list(B.CONSONANTS) + ["SEP"]}

stats = json.load(open(os.path.join(OUT, "block_stats.json"), encoding="utf8"))
meta = json.load(open(os.path.join(CACHE, "pool.json"), encoding="utf8"))
write_ms = np.array(meta["write_ms"], dtype=np.float32)
write_n = write_ms / write_ms[1:].mean()


def slot_problem(slot):
    syms = SYMBOLS[slot]
    rates = stats["rates_per_block"][slot]
    f = np.array([max(rates.get(s, 0.), RATE_FLOOR) for s in syms], dtype=np.float32)
    fl = stats["misreading_pct"][slot]
    names = syms + ([EMPTY] if slot != "half" else [])
    n = len(names)
    W = np.full((n, n), FLOOR, dtype=np.float32)
    for k, v in fl.items():
        a, b = k.split(" ")
        if a in names and b in names:
            W[names.index(a), names.index(b)] = W[names.index(b), names.index(a)] = FLOOR + v
    if "SEP" in names:
        s = names.index("SEP")
        W[s, :] = W[:, s] = SEP_WEIGHT
    np.fill_diagonal(W, 0)
    # cdist leaves D[i, j] and D[j, i] a few ulps apart; the search (and the Rust version, which reads
    # rows in place of columns) needs exactly symmetric Q and close, so both come from symmetric inputs
    D = np.load(os.path.join(CACHE, f"D_{slot}.npy"))
    D += D.T
    D *= .5
    tau = TAU_FACTOR * float(np.percentile(D[1:, 1:][np.triu_indices(len(D) - 1, 1)], 10))
    close = D < HARD_TAU * tau
    Q = np.exp(-np.square(D) / (2 * tau * tau)).astype(np.float32)          # P, upright
    del D
    R = np.load(os.path.join(CACHE, f"R_{slot}.npy"), mmap_mode="r")
    Rmin = np.minimum(R, R.T)                                                # rotated either way
    close |= Rmin < HARD_TAU * tau
    del Rmin
    Pr = np.exp(-np.square(R) / (2 * tau * tau)).astype(np.float32)
    Q += Pr
    Q += Pr.T
    del Pr
    np.fill_diagonal(Q, 0)                   # one glyph per symbol; the self term never applies
    np.fill_diagonal(close, False)
    c = np.array(meta["complexity"][slot], dtype=np.float32)
    c_n = c / c[1:].mean()
    unit = (f[:, None] * (c_n[None] + TIE * write_n[None]))           # (movable symbols, K)
    fixed = [(n - 1, 0)] if slot != "half" else []                    # empty symbol -> blank glyph
    return names, f, W, Q, close, unit, fixed




def topology(shape):
    """Signature of a stroke graph up to deformation: (ends, 3-way junctions, 4+-way junctions, loops);
    bends (degree-2 vertices) and curvature don't count. Blank and dot are classes of their own."""
    if not shape:
        return (-9, 0, 0, 0)
    if shape == ["dot"]:
        return (-5, 0, 0, 0)
    degree = {}
    for e in shape:
        a, b, _ = meta["prims"][e]
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    loops = len(shape) - len(degree) + 1                      # shapes are connected
    return (sum(d == 1 for d in degree.values()), sum(d == 3 for d in degree.values()),
            sum(d >= 4 for d in degree.values()), loops)


TOPO = np.array([topology(sh) for sh in meta["shapes"]], dtype=np.float32)   # (K, 4)
topo_dis = np.zeros((len(TOPO), len(TOPO)), dtype=np.float32)
for k in range(TOPO.shape[1]):                                  # one (K, K) at a time, not (K, K, 4)
    topo_dis += np.abs(TOPO[:, None, k] - TOPO[None, :, k])
np.minimum(1, .5 * topo_dis, out=topo_dis)

# A reduced form (medial, final, half) may only drop strokes of the full (onset) form (user):
# stroke sets as bitmasks over the pool primitives (two uint64 words), subset test for every pair.
masks = np.zeros((len(meta["shapes"]), 2), dtype=np.uint64)
for i, sh in enumerate(meta["shapes"]):
    for e in sh if sh != ["dot"] else []:
        masks[i, e // 64] |= np.uint64(1) << np.uint64(e % 64)
n_strokes = np.array([0 if sh == ["dot"] else len(sh) for sh in meta["shapes"]], dtype=np.float32)
subset = np.ones((len(masks), len(masks)), dtype=bool)          # [reduced, full]: strokes within full
for w in range(2):
    subset &= (masks[:, None, w] & ~masks[None, :, w]) == 0
subset[:2, :] = False                                            # blank and dot are no stroke subsets
# topological gate: the reduced form's stroke graph must be a minor of the full form's (topo.py)
classes = [topo.graph(sh, meta["prims"]) for sh in meta["shapes"]]
class_list = sorted({c for c in classes if c is not None}, key=lambda c: (topo.edge_count(c), c))
class_ix = np.array([class_list.index(c) if c is not None else -1 for c in classes])
minor_table = np.array([[a in topo.minors(b) for b in class_list] for a in class_list])
is_minor = minor_table[class_ix[:, None], class_ix[None, :]] & (class_ix[:, None] >= 0) & \
    (class_ix[None, :] >= 0)
# reduction_cost[reduced, full]: 0 identical; REMOVE_COST per dropped stroke; MINOR_COST for another
# minor (collapsed or bent); not a minor: .5 + .5 x topological distance
reduction_cost = np.where(subset, REMOVE_COST * (n_strokes[None, :] - n_strokes[:, None]),
                          np.where(is_minor, MINOR_COST, .5 + .5 * topo_dis)).astype(np.float32)
np.fill_diagonal(reduction_cost, 0)
del topo_dis, subset, is_minor



problems = {slot: slot_problem(slot) for slot in SYMBOLS}
chosen = {}                       # slot -> {symbol: glyph}


def consistency_unit(slot, names, m):
    """(m, K) pull of each symbol towards a reduction of its onset form (or, for the onset slot,
    towards a form that its reduced forms in the other slots are reductions of)."""
    extra = np.zeros((m, reduction_cost.shape[0]), dtype=np.float32)
    partners = [s for s in chosen if s != slot and (slot == "onset" or s == "onset")]
    for i, x in enumerate(names[:m]):
        for s in partners:
            if x in chosen[s]:
                g = chosen[s][x]
                extra[i] += CONSISTENCY * (reduction_cost[g] if slot == "onset" else reduction_cost[:, g])
    return extra


def solve(slot):
    names, f, W, Q, close, unit, fixed = problems[slot]
    unit = unit + consistency_unit(slot, names, len(unit))
    if fast is not None and hasattr(fast, "anneal_slot"):
        runs = fast.anneal_slot(W, Q, close, unit, [list(p) for p in fixed], SEED, RESTARTS, STEPS,
                                CONFUSION, T0, T1)
    else:                         # independent chains on all cores (fork: the tables are shared)
        global _job
        _job = (W, Q, close, unit, fixed)
        with multiprocessing.get_context("fork").Pool(min(RESTARTS, os.cpu_count() or 1)) as pool:
            runs = pool.map(_chain, range(RESTARTS))
    runs.sort(key=lambda r: r[0])
    return runs, unit


_job = None


def _chain(r):
    W, Q, close, unit, fixed = _job
    return search.anneal_chain(W, Q, close, unit, fixed, SEED + r, STEPS, CONFUSION, T0, T1)


result = {"settings": {"CONFUSION": CONFUSION, "TIE": TIE, "FLOOR": FLOOR, "SEP_WEIGHT": SEP_WEIGHT,
                       "TAU_FACTOR": TAU_FACTOR, "HARD_TAU": HARD_TAU, "RESTARTS": RESTARTS,
                       "STEPS": STEPS, "CONSISTENCY": CONSISTENCY, "ROUNDS": ROUNDS,
                       "pool_key": meta["key"]},
          "search": "rust globasa_fast.anneal_slot" if fast is not None and hasattr(fast, "anneal_slot")
          else "python (fallback: globasa_fast.anneal_slot not built)",
          "slots": {}}
for rnd in range(ROUNDS):
    for slot in SYMBOLS:
        t = time.time()
        names, f, W, Q, close, _, fixed = problems[slot]
        runs, unit = solve(slot)
        best_cost, a = runs[0][0], np.asarray(runs[0][1])
        chosen[slot] = {names[i]: int(a[i]) for i in range(len(names))}
        m = len(unit)
        comp = float(unit[np.arange(m), a[:m]].sum())
        conf = best_cost - comp
        pairs = sorted(((float(W[i, j] * Q[a[i], a[j]]), names[i], names[j])
                        for i in range(len(names)) for j in range(i + 1, len(names))), reverse=True)[:5]
        result["slots"][slot] = {
            "cost": best_cost, "unit_terms": comp, "confusion": conf,
            "restart_costs": [round(r[0], 4) for r in runs],
            "glyphs": {names[i]: {"shape": int(a[i]), "edges": meta["shapes"][a[i]],
                                  "complexity": round(meta["complexity"][slot][a[i]], 2),
                                  "pen_lifts": meta["pen_lifts"][a[i]],
                                  "write_ms": round(meta["write_ms"][a[i]]),
                                  "rate": float(f[i]) if i < m else None}
                       for i in range(len(names))},
            "worst_pairs": [[p[1], p[2], round(p[0], 4)] for p in pairs],
        }
        print(f"round {rnd + 1} {slot:6} cost {best_cost:.3f} (unit {comp:.3f}, confusion {conf:.3f}) "
              f"restarts {runs[0][0]:.3f}..{runs[-1][0]:.3f}  {time.time() - t:.1f}s")
relation = {}
for s in SYMBOLS:
    if s == "onset":
        continue
    rel = {}
    for x, g in chosen[s].items():
        if x == EMPTY or x not in chosen["onset"]:
            continue
        full = chosen["onset"][x]
        rel[x] = ("same" if g == full else "dropped strokes" if 0 < reduction_cost[g, full] < MINOR_COST
                  else "minor" if reduction_cost[g, full] < .5 else "other")
    relation[s] = rel
result["relation_to_onset_form"] = relation
with open(os.path.join(OUT, "assignment.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
for s, rel in relation.items():
    print(f"{s:6}", " ".join(f"{x}:{r}" for x, r in rel.items()))
print(result["search"])
