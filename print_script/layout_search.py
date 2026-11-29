# Discrete optimisation of the script's LAYOUT STRUCTURE by dynamic programming (plan M3/M4; user: the
# script first commits to a structure of slots, then letters are optimised to fill it; DP over
# structures; sizes follow the choice in each slot; marks and margins welcome; stroke style a choice).
#
# 1. Reduced pool (~POOL_N shapes, stratified from pool.json): blank, dots, every single stroke, sample
#    of 2-segment shapes. The glyph set is the same for every slot, so observer tables are needed per
#    ZONE SIZE only: each shape is rendered in a zone of w x h em, centred in the 1-em canvas, with ONE
#    band scale and tau for all sizes (pool.json onset values), so smaller zones really are less distinct.
# 2. g[style][slot][w, h] = best constrained alphabet cost of the slot in that zone (Rust anneal_slot):
#    letter frequencies GIVEN FILLED (user: occupancy must not size the layout), complexity at the real
#    size, hard constraints (distinct, close pairs, strict pairs upright and rotated, blobs, onset fills
#    its zone and uses no small marks), complexity ceiling c <= CEIL_K x zone height. Infeasible: inf.
# 3. Guillotine DP over the cell (height 1 em, width a choice) on a GRID-em grid: best(rect, parts) =
#    min over cuts and splits of the parts; one partition holds all parts (C onset, m medial, V vowel,
#    F final), so each part has the same place in every syllable; empty rectangles cost 0. Thin edge
#    bands (marginal parts), mark bands above/below (abugida) and Musa's 2x3 block are special cases.
#    Each zone loses GUTTER em to gutters (crowding). Linear (Latin-like) layouts: a 1-D DP over a row
#    of part letters on a body band, the onset optionally taller (a simple extension band).
# 4. Score = sum of part costs + lam x cell width x line pitch (leading per tradition: blocks
#    BLOCK_PITCH, linear LINEAR_PITCH; working values, see README); lam swept for the Pareto front.
#    Text area on real text uses the corpus syllable mix. Pleasing guard: cell aspect within the
#    traditions' range. The hand-made current layout is scored the same way for comparison.
# Writes print_script/out/layouts.json; caches size tables in print_script/cache/layout_sizes/.
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyph_lib as GL
from problem import *       # settings, stats, meta, membudget, FILLS (problem.py)
sys.path.insert(0, B.ROOT)
from fast_ext import fast
import search
import layout_dp

POOL_N = 2000
GRID = 8                      # cuts and zone sizes in 1/GRID em
GUTTER = 1 / 16               # em lost per zone to gutters (crowding margin)
WIDTHS = (6, 7, 8, 9, 10)     # cell widths in 1/GRID em (0.75 .. 1.25 em)
CEIL_K = None                 # complexity ceiling per em of zone height; fitted below
BLOCK_PITCH, LINEAR_PITCH = 1.6, 1.35   # line pitch in em: CJK/Hangul body practice vs Latin (working)
LAMBDAS = (0, .5, 1, 2, 4)
RESTARTS_G, STEPS_G = 8, 3000
STYLES = ("square", "square_arcs", "full")
PARTS = ("onset", "medial", "vowel", "final")
CODE = {"onset": "C", "medial": "m", "vowel": "V", "final": "F"}
SIZE_DIR = os.path.join(CACHE, "layout_sizes")
ASPECT_RANGE = (.6, 1.4)      # pleasing guard: cell width / height within the traditions' range
# no zone narrower or lower than MIN_STEPS grid steps: after the gutter, 1/8 em leaves 1/16 em, less
# than the pen (0.07 em), and letters there differ only by where a blob sits (first full run, 2026-11-29)
MIN_STEPS = 2
# zone proportions by choice (plan: a high-choice part never ends up in a sliver; low-choice parts may be
# thin marginal bands): longest/shortest side of the zone after the gutter at most this
MAX_ASPECT = {"onset": 2., "vowel": 4., "final": 4., "medial": math.inf}

if os.environ.get("LAYOUT_SMOKE"):          # quick end-to-end check of the code path
    POOL_N, GRID, WIDTHS, STYLES, LAMBDAS = 400, 4, (4,), ("full",), (0, 1)
    GUTTER = 1 / 16
    SIZE_DIR = os.path.join(CACHE, "layout_sizes_smoke")

prims = meta["prims"]
shapes = meta["shapes"]


def style_ok(shape, style):
    if not shape or shape[0] == "dot":
        return True
    kinds = [prims[e][2] for e in shape]
    if style == "full":
        return True
    if any(isinstance(k, str) for k in kinds):
        return False
    if style == "square_arcs":
        return True
    nodes = meta["nodes"]
    diag = sum(1 for e in shape if prims[e][2] == 0 and nodes[prims[e][0]][0] != nodes[prims[e][1]][0]
               and nodes[prims[e][0]][1] != nodes[prims[e][1]][1])
    return all(k == 0 for k in kinds) and diag <= 1


# ---- reduced pool: blank, dots, singles, stratified 2-segment sample (fixed seed) ----
rng = np.random.default_rng(7)
idx_keep = [i for i, s in enumerate(shapes) if not s or s[0] == "dot" or len(s) == 1]
rest = [i for i in range(len(shapes)) if i not in set(idx_keep)]
new = [i for i in rest if any(isinstance(prims[e][2], str) for e in shapes[i])]
old = [i for i in rest if i not in set(new)]
room = POOL_N - len(idx_keep)
take_old = min(len(old), room // 2)
sub = sorted(idx_keep + list(rng.choice(old, take_old, replace=False))
             + list(rng.choice(new, min(len(new), room - take_old), replace=False)))
assert sub[0] == 0
K = len(sub)
sub_shapes = [shapes[i] for i in sub]
sub_lines = [meta["polylines"][i] for i in sub]
fills = FILLS[sub]
small = np.array(meta["small"])[sub]
write_sub = write_n[sub]
membudget.check(f"layout_search size tables ({K} shapes)", 6 * membudget.table_bytes(K) + 2 * K * 6912 * 4)

bank = GL.gabor_bank()
SCALE = torch.tensor(meta["band_scale"]["onset"])[None, :, None]
TAU = TAU_FACTOR * meta["tau10"]["onset"]
C0 = float(np.mean(meta["complexity"]["onset"][1:]))      # one complexity unit for every size


def size_tables(wi, hi):
    """D, R, complexity and blob flags of the reduced pool in a zone of wi x hi grid steps (cached)."""
    os.makedirs(SIZE_DIR, exist_ok=True)
    path = os.path.join(SIZE_DIR, f"{meta['key']}_{K}_{wi}x{hi}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["D"], z["R"], z["c"], z["blob"]
    w = wi / GRID - GUTTER
    h = hi / GRID - GUTTER
    box = (.5 - w / 2, .5 - h / 2, .5 + w / 2, .5 + h / 2)
    up = GL.render([GL.segments_from_lines(l, box, False) if l else [] for l in sub_lines])
    rot = GL.render([GL.segments_from_lines(l, box, True) if l else [] for l in sub_lines])
    c = GL.complexity(up).numpy().astype(np.float32)
    loops = [GL.loop_count(tuple(s) if s and s[0] != "dot" else s) if s else 0 for s in sub_shapes]
    blob = np.array(GL.blobs(up, loops))
    bands = len(GL.PARAMS["cycles_per_block"])
    fu = (GL.features(up, bank).reshape(K, bands, -1) / SCALE).reshape(K, -1)
    fr = (GL.features(rot, bank).reshape(K, bands, -1) / SCALE).reshape(K, -1)
    D = torch.cdist(fu, fu).numpy().astype(np.float32)
    R = torch.cdist(fr, fu).numpy().astype(np.float32)
    del up, rot, fu, fr
    np.savez(path, D=D, R=R, c=c, blob=blob)
    return D, R, c, blob


def slot_terms(slot):
    """Names, frequencies GIVEN FILLED, W (with the empty symbol for in-slot comparisons), strict."""
    syms = SYMBOLS[slot]
    rates = stats["rates_per_block"][slot]
    f = np.array([max(rates.get(s, 0.), RATE_FLOOR) for s in syms], dtype=np.float32)
    f /= f.sum()                                          # given filled: occupancy does not size zones
    names = syms + [EMPTY]
    n = len(names)
    W = np.full((n, n), FLOOR, dtype=np.float32)
    for k, v in stats["misreading_pct"][slot].items():
        a, b = k.split(" ")
        if a in names and b in names:
            W[names.index(a), names.index(b)] = W[names.index(b), names.index(a)] = FLOOR + v
    np.fill_diagonal(W, 0)
    return names, f, W, W >= STRICT_PCT


def size_problem(tables):
    """Q, close and close_strict of one zone size (shared by every slot and style)."""
    D, R, c, blob = tables
    D = (D + D.T) / 2
    Q = np.exp(-np.square(D) / (2 * TAU * TAU)).astype(np.float32)
    Rmin = np.minimum(R, R.T)
    close = (D < HARD_TAU * TAU) | (Rmin < HARD_TAU * TAU)
    close_strict = (D < STRICT_TAU * TAU) | (Rmin < STRICT_TAU * TAU)
    Pr = np.exp(-np.square(R) / (2 * TAU * TAU)).astype(np.float32)
    Q += Pr
    Q += Pr.T
    for a in (Q, close, close_strict):
        np.fill_diagonal(a, 0)
    return np.ascontiguousarray(Q), np.ascontiguousarray(close), np.ascontiguousarray(close_strict), c, blob


SLOT_TERMS = {p: slot_terms(p) for p in PARTS}
STYLE_BAN = {st: np.array([not style_ok(s, st) for s in sub_shapes]) for st in STYLES}


def g_value(slot, style, hi, sp, ceil_k):
    Q, close, close_strict, c, blob = sp
    names, f, W, strict = SLOT_TERMS[slot]
    unit = f[:, None] * (c[None] / C0 + TIE * write_sub[None])
    banned = blob | STYLE_BAN[style]
    banned |= c > ceil_k * (hi / GRID)                    # complexity ceiling by zone height
    if slot == "onset":
        banned |= small | ~fills
    unit[:, banned] = np.inf
    usable = (~banned).sum()
    if usable < len(names):
        return math.inf, None
    runs = fast.anneal_slot(W[None], Q[None], close, unit, [[len(names) - 1, 0]], SEED, RESTARTS_G, STEPS_G,
                            CONFUSION, T0, T1, strict[None], close_strict[None])
    best = min(runs, key=lambda r: r[0])
    a = np.asarray(best[1])
    if search.violations(a, close, strict[None], close_strict[None]) or not np.isfinite(best[0]):
        return math.inf, None
    return float(best[0]), [sub[g] for g in a]


# ---- complexity ceiling fitted to the current onset alphabet (sits at its zone height) ----
assign = json.load(open(os.path.join(OUT, "assignment.json"), encoding="utf8"))["slots"]
onset_box = meta["params"]["boxes"]["onset"]
onset_c = [meta["complexity"]["onset"][g["shape"]] for x, g in assign["onset"]["glyphs"].items() if x != EMPTY]
ceil_k = max(onset_c) / (onset_box[3] - onset_box[1])

t0 = time.time()
sizes = [(wi, hi) for wi in range(1, GRID + 1) for hi in range(1, GRID + 1)]
g = {st: {p: np.full((GRID + 1, GRID + 1), np.inf) for p in PARTS} for st in STYLES}
alphabets = {}
for n_done, (wi, hi) in enumerate(sizes):
    if wi < MIN_STEPS or hi < MIN_STEPS:
        continue                                             # stays inf: too small to hold strokes
    sp = size_problem(size_tables(wi, hi))
    for st in STYLES:
        for p in PARTS:
            zw, zh = wi / GRID - GUTTER, hi / GRID - GUTTER
            if max(zw, zh) / min(zw, zh) > MAX_ASPECT[p]:
                continue                                     # stays inf: sliver for a part with this much choice
            v, a = g_value(p, st, hi, sp, ceil_k)
            g[st][p][wi, hi] = v
            alphabets[(st, p, wi, hi)] = a
    del sp
    if n_done % 8 == 7:
        print(f"  sizes {n_done + 1}/{len(sizes)}  {time.time() - t0:.0f}s", flush=True)
# monotone envelope: a bigger zone can hold the smaller zone's alphabet scaled down; NOT for the onset,
# whose letters must fill their zone (a scaled-down onset alphabet breaks that constraint)
raw_g = {st: {p: g[st][p].copy() for p in PARTS} for st in STYLES}
for st in STYLES:
    for p in PARTS:
        if p == "onset":
            continue
        G = g[st][p]
        for wi in range(1, GRID + 1):
            for hi in range(1, GRID + 1):
                G[wi, hi] = min(G[wi, hi], G[wi - 1, hi] if wi > 1 else np.inf, G[wi, hi - 1] if hi > 1 else np.inf)


# ---- guillotine DP over the cell (layout_dp.py, checked against brute force in tests/test_layout_dp.py) ----
def run_dp(G, width, lam):
    return layout_dp.guillotine(G, width, GRID, PARTS, GRID)


def linear_dp(G, lam):
    """Parts as letters in a row on a body band of height xh (grid units); the onset may be taller
    (one simple extension band). Returns (cost, widths, xh, extension)."""
    best = (math.inf, None)
    for xh in range(3, GRID + 1):
        for ext in (0, 1, 2):
            if xh + ext > GRID:
                continue
            total, widths = 0., {}
            for p in PARTS:
                hh = xh + ext if p == "onset" else xh
                opts = [(G[p][w, hh] + lam * (w / GRID) * LINEAR_PITCH * (1 + ext / GRID), w)
                        for w in range(1, GRID + 1)]
                v, w = min(opts)
                total += v
                widths[p] = w
            if total < best[0]:
                best = (total, (widths, xh, ext))
    return best


# corpus syllable mix for real-text area (not used for sizing)
rates = stats["rates_per_block"]
occupancy = {p: 1 - rates[p].get(EMPTY, 0) for p in ("medial", "vowel", "final")}
occupancy["onset"] = 1 - rates["onset"].get(EMPTY, 0)


def text_area_block(width):
    return (width / GRID) * BLOCK_PITCH


def text_area_linear(widths):
    return sum(occupancy[p] * widths[p] / GRID for p in PARTS) * LINEAR_PITCH


def hand_layout_cost(G):
    """The current hand-made block layout, scored with the same g tables (zone sizes snapped down)."""
    total = 0.
    for p in PARTS:
        x0, y0, x1, y1 = meta["params"]["boxes"][p]
        wi = max(1, int(round((x1 - x0 + GUTTER) * GRID - .3)))
        hi = max(1, int(round((y1 - y0 + GUTTER) * GRID - .3)))
        total += G[p][min(wi, GRID), min(hi, GRID)]
    return total


results = {"settings": {"POOL_N": K, "GRID": GRID, "GUTTER": GUTTER, "WIDTHS": WIDTHS, "LAMBDAS": LAMBDAS,
                        "MIN_STEPS": MIN_STEPS, "MAX_ASPECT": {k: (v if math.isfinite(v) else None) for k, v in MAX_ASPECT.items()},
                        "BLOCK_PITCH": BLOCK_PITCH, "LINEAR_PITCH": LINEAR_PITCH, "ceil_k": ceil_k,
                        "ASPECT_RANGE": ASPECT_RANGE},
           "g": {st: {p: np.where(np.isfinite(g[st][p]), g[st][p], -1).round(4).tolist() for p in PARTS}
                 for st in STYLES},
           "g_monotonicity_violations": {st: {p: int(sum(raw_g[st][p][wi, hi] > raw_g[st][p][wi - 1, hi] + 1e-9
                                                         or raw_g[st][p][wi, hi] > raw_g[st][p][wi, hi - 1] + 1e-9
                                                         for wi in range(2, GRID + 1) for hi in range(2, GRID + 1)
                                                         if np.isfinite(raw_g[st][p][wi, hi])))
                                              for p in PARTS} for st in STYLES},
           "hand_layout": {st: hand_layout_cost(g[st]) for st in STYLES},
           "block": [], "linear": []}
for st in STYLES:
    for width in WIDTHS:
        legibility, zones = run_dp(g[st], width, 0)
        aspect = width / GRID
        results["block"].append({"style": st, "width_em": width / GRID, "legibility": legibility,
                                 "area_per_syllable": text_area_block(width),
                                 "pleasing": ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1],
                                 "zones": [[CODE[p], x0 / GRID, y0 / GRID, x1 / GRID, y1 / GRID]
                                           for p, x0, y0, x1, y1 in (zones or [])]})
    for lam in LAMBDAS:
        cost, found = linear_dp(g[st], lam)
        if found is None:                                  # no feasible linear layout for this style
            results["linear"].append({"style": st, "lambda": lam, "legibility": math.inf,
                                      "area_per_syllable": math.inf, "infeasible": True})
            continue
        widths, xh, ext = found
        legib = sum(g[st][p][widths[p], xh + ext if p == "onset" else xh] for p in PARTS)
        x, zones = 0, []
        for p in PARTS:                          # zones in a row, for the finalists' renderer
            hh = xh + ext if p == "onset" else xh
            zones.append([CODE[p], x / GRID, (GRID - hh) / GRID / 2, (x + widths[p]) / GRID,
                          (GRID + hh) / GRID / 2])
            x += widths[p]
        results["linear"].append({"style": st, "lambda": lam, "legibility": legib,
                                  "area_per_syllable": text_area_linear(widths), "x_height_em": xh / GRID,
                                  "onset_extension_em": ext / GRID, "zones": zones,
                                  "widths_em": {CODE[p]: widths[p] / GRID for p in PARTS}})
# Pareto front over everything (legibility vs area) and the choice within the budget
cands = [dict(r, family="block") for r in results["block"] if r["pleasing"] and math.isfinite(r["legibility"])] + \
        [dict(r, family="linear") for r in results["linear"] if math.isfinite(r["legibility"])]
front = [c for c in cands if not any(o["legibility"] <= c["legibility"] and o["area_per_syllable"] <= c["area_per_syllable"]
                                     and (o["legibility"] < c["legibility"] or o["area_per_syllable"] < c["area_per_syllable"])
                                     for o in cands)]
results["pareto"] = sorted(front, key=lambda c: c["area_per_syllable"])
# legibility budget: the hand-made layout if feasible; it is not since MIN_STEPS (its r/l/y/w zone is
# 0.16 em tall), so the reference is the best square block (cell 1 em, the Hangul standard) of any style
hand = [v for v in results["hand_layout"].values() if math.isfinite(v)]
square = [b["legibility"] for b in results["block"] if b["width_em"] == 1. and math.isfinite(b["legibility"])]
budget_eps = min(hand) if hand else min(square)
results["legibility_budget_reference"] = "hand-made layout" if hand else "best square block (cell 1.0 em)"
within = [c for c in cands if c["legibility"] <= budget_eps]
results["legibility_budget"] = budget_eps
results["best_within_budget"] = min(within, key=lambda c: c["area_per_syllable"]) if within else None
with open(os.path.join(OUT, "layouts.json"), "w", encoding="utf8") as fh:
    json.dump(results, fh, ensure_ascii=False, indent=1, default=float)
print(f"done in {time.time() - t0:.0f}s; hand layout {results['hand_layout']}")
for c in results["pareto"]:
    print(f"  {c['family']:6} {c['style']:12} area {c['area_per_syllable']:.3f}  legibility {c['legibility']:.3f}  "
          + (str(c.get('zones')) if c['family'] == 'block' else str(c.get('widths_em'))))
print("best within budget:", results["best_within_budget"])
