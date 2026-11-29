# Rule-based reduced forms for the Globasa print script (user, 2026-11-29: reductions should resemble
# how humans simplify letters: one rule per position, applied to every letter, as Devanagari half
# forms all drop the stem). Each reduced slot (medial r/l/y/w, final, half block) gets one RULE that
# derives a consonant's form there from its onset form:
#   squash      same strokes, fitted into the slot box (Tibetan subjoined letters, small kana)
#   drop_stem   remove the longest straight stroke run, verticals first (Devanagari half forms)
#   keep_start  keep the first strokes in writing order (minuscule r, Arabic initial forms); writing
#               order is estimated top-left first (fallback: no pen-path generator yet)
#   collapse    a dot where the writing starts (水 -> the dots of 氵; user: dots are fair game for
#               reduced consonants)
# A letter the rule cannot reduce to a pool glyph keeps its onset form as an exception (EXCEPTION per
# letter). The onset assignment is then searched jointly: one (W, Q) term for the onset slot and one
# per reduced slot, whose Q is that slot's table remapped through the rule, plus the reduced forms'
# complexity in the unit costs. Every rule combination is searched (Rust globasa_fast.anneal_slot;
# the Python fallback is slow here). Vowels are searched on their own. Punctuation and the compound
# separator are a separate visual language of filled marks (render_sample.py), not searched.
# Hard pair constraints (problem.py STRICT_*) apply to the onset forms and, remapped through each
# rule, to the derived forms of every reduced slot.
# Writes print_script/out/assignment.json (best combination, read by render_sample.py) and
# print_script/out/rule_combinations.json (every combination's cost).
import itertools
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
from problem import *       # settings, stats, meta, slot_problem (problem.py)

RULES = ("squash", "drop_stem", "keep_start", "collapse")
REDUCED = ("medial", "final", "half")
EXCEPTION = .02           # per letter whose form a slot's rule cannot reduce (it keeps its onset form)
LAMBDA_START = .05        # template penalty while ranking rule combinations (near the cap's multiplier)
LAMBDA_BISECTIONS = 5
PRIMS = meta["prims"]
NODES = meta["nodes"]
index_of = {frozenset(sh): i for i, sh in enumerate(meta["shapes"]) if sh and sh[0] != "dot"}
dot_at = {sh[1]: i for i, sh in enumerate(meta["shapes"]) if sh and sh[0] == "dot"}


def straight_runs(shape):
    """Maximal collinear chains of straight strokes: [(length, vertical, [prims])]."""
    straight = [e for e in shape if PRIMS[e][2] == 0]
    def direction(e):
        (ax, ay), (bx, by) = NODES[PRIMS[e][0]], NODES[PRIMS[e][1]]
        return (round(bx - ax, 3), round(by - ay, 3))
    runs, seen = [], set()
    for e in straight:
        if e in seen:
            continue
        run, todo = {e}, [e]
        d = direction(e)
        while todo:
            f = todo.pop()
            for g in straight:
                if g not in run and direction(g) in (d, (-d[0], -d[1])) and \
                        set(PRIMS[g][:2]) & set(PRIMS[f][:2]):
                    (ax, ay), (bx, by) = NODES[PRIMS[g][0]], NODES[PRIMS[g][1]]
                    (cx, cy) = NODES[PRIMS[f][0]]
                    if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < 1e-9:      # collinear
                        run.add(g)
                        todo.append(g)
        seen |= run
        length = sum(np.hypot(*direction(g)) for g in run)
        runs.append((length, d[0] == 0, sorted(run)))
    return runs


def apply_rule(rule, g):
    """Pool index of the reduced form of glyph g, or None when the rule cannot reduce it."""
    shape = meta["shapes"][g]
    if not shape or shape[0] == "dot" or rule == "squash":
        return g
    if rule == "collapse":                  # the writing starts at the top-left-most node (estimate)
        start = min((v for e in shape for v in PRIMS[e][:2]), key=lambda v: (NODES[v][1], NODES[v][0]))
        return dot_at[start]
    if rule == "drop_stem":
        runs = straight_runs(shape)
        if not runs:
            return None
        _, _, stem = max(runs, key=lambda r: (round(r[0], 3), r[1]))
        return index_of.get(frozenset(set(shape) - set(stem)))
    # keep_start: strokes in estimated writing order (top first, then left), keep the shortest
    # connected start that is itself a pool glyph (fallback: order not from a pen path)
    def start_key(e):
        pts = [NODES[PRIMS[e][0]], NODES[PRIMS[e][1]]]
        return (min(p[1] for p in pts), min(p[0] for p in pts))
    order = sorted(shape, key=start_key)
    kept = []
    for e in order[:-1]:
        kept.append(e)
        hit = index_of.get(frozenset(kept))
        if hit is not None:
            return hit
    return None


def derived_map(rule):
    """(K,) reduced-form glyph per onset glyph, and (K,) True where the rule fell back to the onset form."""
    K = len(meta["shapes"])
    r = np.arange(K)
    exc = np.zeros(K, dtype=bool)
    for g in range(K):
        h = apply_rule(rule, g)
        if h is None:
            exc[g] = True
        else:
            r[g] = h
    return r, exc


# held: 5 slot problems (Q float32 + close + close_strict); per combination: 3 remapped Q and their
# strict bans, the 4-term stack, plus slot_problem's transients while building
_K = len(meta["shapes"])
membudget.check("assign_rules (5 slots + one combination)",
                5 * (membudget.table_bytes(_K) + 2 * membudget.table_bytes(_K, 1))
                + 3 * (membudget.table_bytes(_K) + membudget.table_bytes(_K, 1))
                + 4 * (membudget.table_bytes(_K) + membudget.table_bytes(_K, 1))
                + slot_problem_bytes(_K))
problems = {s: slot_problem(s) for s in ("onset", "vowel") + REDUCED}
names_on, f_on, W_on, Q_on, close_on, unit_on, fixed_on, strict_on, cstrict_on = problems["onset"]
n_on, m_on = len(names_on), len(unit_on)


def slot_terms(slot, r, exc):
    """W (n_on, n_on), Q (K, K), strict pairs (n_on, n_on) and their glyph bans (K, K) of a reduced
    slot in onset-symbol order, all remapped through the rule, plus the slot's unit costs."""
    names, f, W, Q, close, unit, fixed, strict, close_strict = problems[slot]
    ix = {x: i for i, x in enumerate(names)}
    sel = [ix.get(x, -1) for x in names_on]
    Wt = np.zeros((n_on, n_on), dtype=np.float32)
    St = np.zeros((n_on, n_on), dtype=bool)
    for a, i in enumerate(sel):
        for b, j in enumerate(sel):
            if i >= 0 and j >= 0 and a != b:
                Wt[a, b] = W[i, j]
                St[a, b] = strict[i, j]
    Qt = Q[np.ix_(r, r)]
    Ct = close_strict[np.ix_(r, r)]
    # two onset glyphs with the SAME derived form: Q's diagonal is 0 (one glyph per symbol), so the
    # remapped table would call them perfectly distinct; they are identical: maximum penalty, banned
    same = r[:, None] == r[None, :]
    Qt[same] = 3.                           # P + Pr + Pr^T at zero distance
    Ct |= same
    del same
    np.fill_diagonal(Qt, 0)
    np.fill_diagonal(Ct, False)
    extra = np.zeros_like(unit_on)
    for a, i in enumerate(sel[:m_on]):
        if 0 <= i < len(unit):
            extra[a] = unit[i, r] + EXCEPTION * exc
    return Wt, Qt, St, Ct, extra


def run_search(W3, Q3, close, unit, fixed, S3, C3):
    # Rust borrows the buffers without copying: they must be C-contiguous (no-op when they already are)
    W3, Q3, close, unit, S3, C3 = (np.ascontiguousarray(x) for x in (W3, Q3, close, unit, S3, C3))
    if fast is not None and hasattr(fast, "anneal_slot"):
        return fast.anneal_slot(W3, Q3, close, unit, [list(p) for p in fixed], SEED, RESTARTS, STEPS,
                                CONFUSION, T0, T1, S3, C3)
    global _job
    _job = (W3, Q3, close, unit, fixed, S3, C3)
    with multiprocessing.get_context("fork").Pool(min(RESTARTS, os.cpu_count() or 1)) as pool:
        return pool.map(_chain, range(RESTARTS))


_job = None


def _chain(r):
    W3, Q3, close, unit, fixed, S3, C3 = _job
    return search.anneal_chain(W3, Q3, close, unit, fixed, SEED + r, STEPS, CONFUSION, T0, T1, S3, C3)


maps = {rule: derived_map(rule) for rule in RULES}
print("rule fallbacks (onset glyphs the rule cannot reduce):",
      {rule: int(maps[rule][1].sum()) for rule in RULES}, "of", len(meta["shapes"]))
def run_combo(combo, lam):
    """Joint onset search for one rule combination with Lagrange multiplier lam on the Tengwar
    template; (cost without the multiplier term, assignment, violated constraints, template count)."""
    W3, Q3, S3, C3, unit = [W_on], [Q_on], [strict_on], [cstrict_on], unit_on.copy()
    for slot, rule in zip(REDUCED, combo):
        Wt, Qt, St, Ct, extra = slot_terms(slot, *maps[rule])
        W3.append(Wt)
        Q3.append(Qt)
        S3.append(St)
        C3.append(Ct)
        unit += extra
    unit[:, TEMPLATE] += lam
    W3, Q3, S3, C3 = np.stack(W3), np.stack(Q3), np.stack(S3), np.stack(C3)
    runs = sorted(run_search(W3, Q3, close_on, unit, fixed_on, S3, C3), key=lambda r: r[0])
    a = np.asarray(runs[0][1])
    broken = search.violations(a, close_on, S3, C3)
    count = int(TEMPLATE[a[:m_on]].sum())
    return runs[0][0] - lam * count, list(map(int, a)), broken, count, runs


lam0 = LAMBDA_START
combos = []
for combo in itertools.product(RULES, repeat=len(REDUCED)):
    t = time.time()
    c, a, broken, count, runs = run_combo(combo, lam0)
    combos.append((c + 1e3 * broken, combo, a, broken))
    print(f"{'/'.join(combo):40} cost {c:.3f}  restarts {runs[0][0]:.3f}..{runs[-1][0]:.3f}"
          f"  violated {broken}  template {count}  {time.time() - t:.1f}s")
combos.sort()
best_cost, best_combo, a_on, best_broken = combos[0]

# ---- constrained: at most TENGWAR_MAX template letters, smallest Lagrange multiplier that holds ----
c, a, broken, count, _ = run_combo(best_combo, 0.)
lam, lam_lo, history = 0., 0., [(0., c, count)]
if count > TENGWAR_MAX:
    lam_hi = .02
    while True:
        c, a_hi, b_hi, count, _ = run_combo(best_combo, lam_hi)
        history.append((lam_hi, c, count))
        if count <= TENGWAR_MAX or lam_hi > 10:
            break
        lam_lo, lam_hi = lam_hi, lam_hi * 2
    best = (c, a_hi, b_hi, count, lam_hi)
    for _ in range(LAMBDA_BISECTIONS):
        mid = (lam_lo + lam_hi) / 2
        c, a_mid, b_mid, count, _ = run_combo(best_combo, mid)
        history.append((mid, c, count))
        if count <= TENGWAR_MAX:
            lam_hi, best = mid, (c, a_mid, b_mid, count, mid)
        else:
            lam_lo = mid
    c, a, broken, count, lam = best
best_cost, a_on, best_broken, template_count = c, a, broken, count
for l, cc, n in history:
    print(f"  lambda {l:.4f}: cost {cc:.3f}, template letters {n}")
print(f"tengwaritis cap {TENGWAR_MAX}: lambda {lam:.4f}, template letters {template_count}")

# ---- vowels on their own ----
names_v, f_v, W_v, Q_v, close_v, unit_v, fixed_v, strict_v, cstrict_v = problems["vowel"]
runs_v = sorted(run_search(W_v[None], Q_v[None], close_v, unit_v, fixed_v, strict_v[None], cstrict_v[None]),
                key=lambda r: r[0])
a_v = runs_v[0][1]
glyphs = {"onset": {x: a_on[i] for i, x in enumerate(names_on)},
          "vowel": {x: int(a_v[i]) for i, x in enumerate(names_v)}}
for slot, rule in zip(REDUCED, best_combo):
    r, exc = maps[rule]
    names = problems[slot][0]
    glyphs[slot] = {x: int(r[glyphs["onset"][x]]) if x in glyphs["onset"] else 0 for x in names}

result = {"settings": {"RULES": RULES, "EXCEPTION": EXCEPTION, "CONFUSION": CONFUSION, "TIE": TIE,
                       "RESTARTS": RESTARTS, "STEPS": STEPS, "pool_key": meta["key"]},
          "search": "rust globasa_fast.anneal_slot" if fast is not None and hasattr(fast, "anneal_slot")
          else "python (fallback: globasa_fast.anneal_slot not built)",
          "rules": dict(zip(REDUCED, best_combo)), "cost": best_cost, "violated_constraints": best_broken,
          "tengwar": {"max": TENGWAR_MAX, "lambda": lam, "template_letters": template_count,
                      "letters": [x for i, x in enumerate(names_on[:m_on]) if TEMPLATE[a_on[i]]]},
          "STRICT_PCT": STRICT_PCT, "STRICT_TAU": STRICT_TAU,
          "exceptions": {slot: [x for x in names_on[:m_on] if maps[rule][1][glyphs["onset"][x]]]
                         for slot, rule in zip(REDUCED, best_combo)},
          "slots": {}}
for slot, g in glyphs.items():
    rates = stats["rates_per_block"][slot]
    result["slots"][slot] = {"glyphs": {x: {"shape": int(i), "edges": meta["shapes"][i],
                                            "complexity": round(meta["complexity"][slot][i], 2),
                                            "rate": rates.get(x)} for x, i in g.items()}}
with open(os.path.join(OUT, "assignment.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
with open(os.path.join(OUT, "rule_combinations.json"), "w", encoding="utf8") as fh:
    json.dump([{"rules": dict(zip(REDUCED, c)), "cost": round(v, 4), "violated": b} for v, c, _, b in combos],
              fh, indent=1)
print("best:", result["rules"], f"cost {best_cost:.3f}; exceptions:", result["exceptions"])
print(result["search"])
