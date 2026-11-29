# Shared problem data for the Globasa print-script searches (assign.py, assign_rules.py):
# settings, corpus statistics and pool metadata, per-slot problems (slot_problem) and, on demand
# (reduction_tables), the tables between a consonant's onset form and its reduced forms. Loads the
# pool once on import and sets the memory backstop (membudget.py).
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
import membudget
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
# each consonant should nicely fill its slot (user), a hard constraint on onset forms (reduced forms
# follow by rule): span the slot in both directions, ink in at least FILL_QUADRANTS of its 4 quadrants,
# centre of the ink within FILL_CENTRE of the slot centre in each direction
FILL_EXTENT = 1.0
FILL_QUADRANTS = 3
FILL_CENTRE = .25
SYMBOLS = {"onset": list(B.CONSONANTS), "medial": list("rlyw"),
           "vowel": list("aeiou"),
           "final": list("nlrmsyw"), "half": list(B.CONSONANTS)}
# punctuation and the compound separator are not letters: a separate visual language of filled marks
# (user), drawn by render_sample.py, never searched here

stats = json.load(open(os.path.join(OUT, "block_stats.json"), encoding="utf8"))
meta = json.load(open(os.path.join(CACHE, "pool.json"), encoding="utf8"))
membudget.backstop()                 # oversized allocations fail at once instead of swapping
write_ms = np.array(meta["write_ms"], dtype=np.float32)
write_n = write_ms / write_ms[1:].mean()


def fills_slot(lines):
    """True when a shape nicely fills its box: full extent both ways, ink in >= FILL_QUADRANTS
    quadrants, ink centre within FILL_CENTRE of the box centre (ink sampled along the polylines)."""
    pts = []
    for line in lines:
        for p, q in zip(line, line[1:]):
            n = max(2, int(np.hypot(q[0] - p[0], q[1] - p[1]) / .02))
            pts += [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in np.linspace(0, 1, n)]
    if len(pts) < 2:
        return False
    pts = np.array(pts)
    ext = pts.max(0) - pts.min(0)
    if (ext < FILL_EXTENT - 1e-6).any():
        return False
    quads = {(x > .5 + .05, y > .5 + .05) for x, y in pts if abs(x - .5) > .05 and abs(y - .5) > .05}
    return len(quads) >= FILL_QUADRANTS and (np.abs(pts.mean(0) - .5) <= FILL_CENTRE).all()


FILLS = np.array([fills_slot(lines) for lines in meta["polylines"]])


def style_ok(shape, style):
    """Stroke styles (layout_search.py): square = horizontal/vertical lines + at most one diagonal;
    square_arcs = straight lines and arcs; full = also sweeps, hooks, ticks. Blank and dots always."""
    if not shape or shape[0] == "dot" or style in (None, "full"):
        return True
    P, N = meta["prims"], meta["nodes"]
    kinds = [P[e][2] for e in shape]
    if any(isinstance(k, str) for k in kinds):
        return False
    if style == "square_arcs":
        return True
    diag = sum(1 for e in shape if P[e][2] == 0 and N[P[e][0]][0] != N[P[e][1]][0]
               and N[P[e][0]][1] != N[P[e][1]][1])
    return all(k == 0 for k in kinds) and diag <= 1


STYLE = meta["params"].get("layout", {}).get("style")
STYLE_OK = np.array([style_ok(sh, STYLE) for sh in meta["shapes"]])


def slot_problem_bytes(k):
    """Estimated peak of slot_problem: transient D, Rmin, Pr (float32) + kept Q, close, close_strict."""
    return 3 * membudget.table_bytes(k) + membudget.table_bytes(k) + 2 * membudget.table_bytes(k, 1)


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
    tau = TAU_FACTOR * meta["tau10"][slot]       # 10th percentile of pool distances (glyph_pool.py)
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
    unit[:, ~STYLE_OK] = BANNED                                       # the chosen layout's stroke style
    if slot == "onset":                                               # dots and small marks: not onsets
        unit[:, np.array(meta["small"])] = BANNED
        unit[:, ~FILLS] = BANNED                                      # consonants fill their slot
    fixed = [(n - 1, 0)] if slot != "half" else []                    # empty symbol -> blank glyph
    return names, f, W, Q, close, unit, fixed, strict, close_strict




def topology(shape):
    """Signature of a stroke graph up to deformation: (ends, 3-way junctions, 4+-way junctions, loops);
    bends (degree-2 vertices) and curvature don't count. Blank and dot are classes of their own."""
    if not shape:
        return (-9, 0, 0, 0)
    if shape[0] == "dot":
        return (-5, 0, 0, 0)
    g = topo.graph(shape, meta["prims"])                         # ticks and hook flicks: free ends
    degree = {}
    for a, b in g[1]:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    loops = len(g[1]) - g[0] + 1                              # shapes are connected
    return (sum(d == 1 for d in degree.values()), sum(d == 3 for d in degree.values()),
            sum(d >= 4 for d in degree.values()), loops)


_reduction = None


def reduction_tables():
    """reduction_cost[reduced, full] (float32, K x K), built on first use (only assign.py's free mode
    needs it): 0 identical; REMOVE_COST per dropped stroke; MINOR_COST for another topological minor
    (collapsed or bent); not a minor: .5 + .5 x topological distance. Built in row blocks, so no
    K x K uint64 or float64 temporaries (they helped exhaust RAM on 2026-11-29)."""
    global _reduction
    if _reduction is not None:
        return _reduction
    K = len(meta["shapes"])
    membudget.check("reduction tables", 3 * membudget.table_bytes(K))
    topo_sig = np.array([topology(sh) for sh in meta["shapes"]], dtype=np.float32)          # (K, 4)
    masks = np.zeros((K, (len(meta["prims"]) + 63) // 64), dtype=np.uint64)
    for i, sh in enumerate(meta["shapes"]):
        for e in sh if sh[:1] != ["dot"] else []:
            masks[i, e // 64] |= np.uint64(1) << np.uint64(e % 64)
    n_strokes = np.array([0 if sh[:1] == ["dot"] else len(sh) for sh in meta["shapes"]], dtype=np.float32)
    not_strokes = np.array([not sh or sh[0] == "dot" for sh in meta["shapes"]])      # blank and dots
    classes = [topo.graph(sh, meta["prims"]) for sh in meta["shapes"]]
    class_list = sorted({c for c in classes if c is not None}, key=lambda c: (topo.edge_count(c), c))
    class_ix = np.array([class_list.index(c) if c is not None else -1 for c in classes])
    minor_table = np.array([[a in topo.minors(b) for b in class_list] for a in class_list])
    out = np.empty((K, K), dtype=np.float32)
    for r0 in range(0, K, 512):
        r1 = min(K, r0 + 512)
        dis = np.zeros((r1 - r0, K), dtype=np.float32)
        for k in range(topo_sig.shape[1]):
            dis += np.abs(topo_sig[r0:r1, None, k] - topo_sig[None, :, k])
        np.minimum(1, .5 * dis, out=dis)
        sub = np.ones((r1 - r0, K), dtype=bool)                  # reduced (row) strokes within full
        for w in range(masks.shape[1]):
            sub &= (masks[r0:r1, None, w] & ~masks[None, :, w]) == 0
        sub[not_strokes[r0:r1], :] = False
        ci = class_ix[r0:r1]
        minor = minor_table[ci[:, None], class_ix[None, :]] & (ci[:, None] >= 0) & (class_ix[None, :] >= 0)
        block = np.float32(.5) + np.float32(.5) * dis
        block[minor] = MINOR_COST
        removed = (n_strokes[None, :] - n_strokes[r0:r1, None]) * np.float32(REMOVE_COST)
        block[sub] = removed[sub]
        out[r0:r1] = block
        del dis, sub, minor, block, removed
    np.fill_diagonal(out, 0)
    _reduction = out
    return out


def stem_with_appendage(shape):
    """True for the Tengwar template: a stem joining the top and bottom rows within one column
    (straight or curved strokes), with at least one other stroke attached to it."""
    if not shape or shape[0] == "dot":
        return False
    P, N = meta["prims"], meta["nodes"]
    for x in (0, .5, 1):
        col = [e for e in shape if P[e][0] != P[e][1] and N[P[e][0]][0] == x and N[P[e][1]][0] == x]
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


# ---- template families (generalised tengwaritis, user 2026-11-29: "too much tengwaritis" with only the
# stem template capped, alphabets drifted into other families: arches, bar+hook) ----
TEMPLATE_MAX = 4               # most onset letters per template family


def template_family(lines):
    """Coarse structural template from the shape's strokes (one polyline per stroke): stem-like strokes
    span >= 80% of the height and <= half the width (any position or slope, curved or not), bar-like
    strokes the same sideways; the family is (stems, bars, where the other strokes sit: t/m/b)."""
    stems = bars = 0
    rest = []
    for line in lines:
        pts = np.array(line)
        if len(pts) < 2:
            rest.append("m")
            continue
        w, h = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
        if h >= .8 and w <= .5:
            stems += 1
        elif w >= .8 and h <= .5:
            bars += 1
        else:
            cy = pts[:, 1].mean()
            rest.append("t" if cy < 1 / 3 else "b" if cy > 2 / 3 else "m")
    return stems, bars, tuple(sorted(rest))


def _family(i):
    sh = meta["shapes"][i]
    if not sh or sh[0] == "dot":
        return None
    g = topo.graph(sh, meta["prims"])
    return template_family(meta["polylines"][i]) + (len(g[1]) - g[0] + 1 > 0,)


_fams = [_family(i) for i in range(len(meta["shapes"]))]
FAMILY_LIST = sorted({f for f in _fams if f is not None}, key=str)
FAMILY = np.array([FAMILY_LIST.index(f) if f is not None else -1 for f in _fams])

