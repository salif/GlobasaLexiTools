# Shared problem data for the Globasa print-script searches (assign.py, assign_rules.py):
# settings, corpus statistics and pool metadata, per-slot problems (slot_problem) and the reduction
# tables between a consonant's onset form and its reduced forms. Loads the pool once on import.
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
import topo

CACHE = os.path.join(B.ROOT, "print_script", "cache")
OUT = os.path.join(B.ROOT, "print_script", "out")
CONFUSION = 1.0
TIE = .05                 # tie-breaker weight relative to complexity (like LATIN_MS in the shorthand)
FLOOR = .05               # % misreading for every pair: new words may collide (FUTURE_RISK_PCT, shorthand)
TAU_FACTOR = .5           # tau = TAU_FACTOR x 10th percentile of pool distances in the slot
HARD_TAU = .3
# constrained optimisation (user): symbol pairs whose misreading costs at least STRICT_PCT % must be
# at least STRICT_TAU x tau apart, upright and rotated: a hard constraint, not a penalty weight
STRICT_PCT = .5
STRICT_TAU = 1.0
RATE_FLOOR = 1e-5         # symbols unseen in the corpus still get a glyph
RESTARTS, STEPS, SEED = 16, 6000, 7
BANNED = np.inf           # unit cost of a glyph that may not be used in the slot
REMOVE_COST = .15        # per stroke dropped from the onset form in a reduced form
MINOR_COST = .25         # reduced form is a topological minor (strokes collapsed, cut or bent)
CONSISTENCY = .03        # per letter; about the complexity cost of a symbol at 3% of blocks
ROUNDS = 2
T0, T1 = 1.0, 1e-4        # temperature schedule, relative to the median |cost change|
EMPTY = "∅"
# tengwaritis (user: avoid it): at most TENGWAR_MAX onset letters may be a stem (strokes running from the
# top to the bottom row within one column, straight or curved) with something attached, the template
# of Tengwar; enforced by a Lagrange multiplier on the onset search (assign_rules.py)
TENGWAR_MAX = 4
SYMBOLS = {"onset": list(B.CONSONANTS), "medial": list("rlyw"),
           "vowel": list("aeiou"),
           "final": list("nlrmsyw"), "half": list(B.CONSONANTS)}
# punctuation and the compound separator are not letters: a separate visual language of filled marks
# (user), drawn by render_sample.py, never searched here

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
    np.fill_diagonal(W, 0)
    # cdist leaves D[i, j] and D[j, i] a few ulps apart; the search (and the Rust version, which reads
    # rows in place of columns) needs exactly symmetric Q and close, so both come from symmetric inputs
    D = np.load(os.path.join(CACHE, f"D_{slot}.npy"))
    D += D.T
    D *= .5
    tau = TAU_FACTOR * float(np.percentile(D[1:, 1:][np.triu_indices(len(D) - 1, 1)], 10))
    close = D < HARD_TAU * tau
    close_strict = D < STRICT_TAU * tau
    Q = np.exp(-np.square(D) / (2 * tau * tau)).astype(np.float32)          # P, upright
    del D
    R = np.load(os.path.join(CACHE, f"R_{slot}.npy"), mmap_mode="r")
    Rmin = np.minimum(R, R.T)                                                # rotated either way
    close |= Rmin < HARD_TAU * tau
    close_strict |= Rmin < STRICT_TAU * tau
    del Rmin
    Pr = np.exp(-np.square(R) / (2 * tau * tau)).astype(np.float32)
    Q += Pr
    Q += Pr.T
    del Pr
    np.fill_diagonal(Q, 0)                   # one glyph per symbol; the self term never applies
    np.fill_diagonal(close, False)
    np.fill_diagonal(close_strict, False)
    strict = W >= STRICT_PCT
    c = np.array(meta["complexity"][slot], dtype=np.float32)
    c_n = c / c[1:].mean()
    unit = (f[:, None] * (c_n[None] + TIE * write_n[None]))           # (movable symbols, K)
    unit[:, np.array(meta["blob"][slot])] = BANNED                    # loops without a counter
    if slot == "onset":                                               # dots and small marks: not onsets
        unit[:, np.array(meta["small"])] = BANNED
    fixed = [(n - 1, 0)] if slot != "half" else []                    # empty symbol -> blank glyph
    return names, f, W, Q, close, unit, fixed, strict, close_strict




def topology(shape):
    """Signature of a stroke graph up to deformation: (ends, 3-way junctions, 4+-way junctions, loops);
    bends (degree-2 vertices) and curvature don't count. Blank and dot are classes of their own."""
    if not shape:
        return (-9, 0, 0, 0)
    if shape[0] == "dot":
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
    for e in sh if sh[:1] != ["dot"] else []:
        masks[i, e // 64] |= np.uint64(1) << np.uint64(e % 64)
n_strokes = np.array([0 if sh[:1] == ["dot"] else len(sh) for sh in meta["shapes"]], dtype=np.float32)
not_strokes = np.array([not sh or sh[0] == "dot" for sh in meta["shapes"]])      # blank and dots
subset = np.ones((len(masks), len(masks)), dtype=bool)          # [reduced, full]: strokes within full
for w in range(2):
    subset &= (masks[:, None, w] & ~masks[None, :, w]) == 0
subset[not_strokes, :] = False                                   # blank and dots are no stroke subsets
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


def stem_with_appendage(shape):
    """True for the Tengwar template: a stem joining the top and bottom rows within one column
    (straight or curved strokes), with at least one other stroke attached to it."""
    if not shape or shape[0] == "dot":
        return False
    P, N = meta["prims"], meta["nodes"]
    for x in (0, .5, 1):
        col = [e for e in shape if N[P[e][0]][0] == x and N[P[e][1]][0] == x]
        reach = {v for v in range(9) if N[v][0] == x and N[v][1] == 0}
        grown = True
        while grown:
            grown = False
            for e in col:
                a, b = P[e][:2]
                if (a in reach) != (b in reach):
                    reach |= {a, b}
                    grown = True
        if any(N[v][1] == 1 for v in reach) and any(v in reach for e in col for v in P[e][:2]):
            stem = {v for e in col for v in P[e][:2]} & reach
            if any(e not in col and set(P[e][:2]) & stem for e in shape):
                return True
    return False


TEMPLATE = np.array([stem_with_appendage(sh) for sh in meta["shapes"]])

