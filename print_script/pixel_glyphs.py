# Pixel-first glyphs (plan M6; user idea: like NES/SNES sprite fonts in reverse, design the script as
# a low-resolution pixel font first, then derive an elegant print form from it).
# Layout: the Hangul-like square block found by layout_search.py (cell 1 em, full style; zones from
# out/layouts.json). Each slot's zone (less the gutter) becomes a binary grid at PX_PER_EM pixels per em.
# Binary search (default): simulated annealing over pixel flips per slot, starting from the current
# stroke-based alphabet rasterised. Objective = the search's: sum f x complexity / C0 + CONFUSION x
# sum W x Q, with the SAME observer (glyph_lib render at 48 px/em, Gabor features, onset band scale and
# tau) so scores compare with the stroke alphabets.
# Shape assessment (user: clean on a grid): topology exact on the grid (8-connected ink, 4-connected
# background); geometry from maximal digital straight segments of the traced skeleton (corners where they
# turn >= CORNER_DEG); complexity (perimeter^2 / ink, Pelli) on the rendered traced form, so staircases
# count as no detail.
# Hard constraints (rejected moves): 1-px strokes (no 2x2 ink block), at most 2 parts (8-neighbour),
# at most 2 strokes (odd-degree pixels / 2 on the thin pixel graph), open counters >= MIN_HOLE pixels,
# onsets fill their zone (full extent both ways, 3 quadrants, centred), no glyph equals another's 180-
# degree turn, strict pairs at least STRICT_TAU x tau apart upright and rotated.
# Print form: the pixel skeleton traced into polylines through pixel centres, simplified
# (Douglas-Peucker) and drawn with the round pen, scored by the same observer.
# Writes out/pixel_glyphs.json, out/pixel_key.png (pixel font and print form side by side).
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyph_lib as GL
from problem import *       # settings, stats, meta (problem.py)

PX_PER_EM = 16
STEPS = int(os.environ.get("PIXEL_STEPS", 4000))   # annealing steps per slot
T_START, T_END = .05, .0005
MIN_HOLE = 2
MAX_PARTS = 2                 # separate parts (calibrate_sdf.py: Latin i j, Kana ハ ニ)
# easy to write (user: even in pixel form): from the traced skeleton path, at most MAX_CORNERS corners,
# no turn sharper than MIN_TURN_DEG interior angle, i.e. no near-retrace; sharp apexes like A or Λ
# (~40 deg) stay allowed (user; Callendar: sharp joins under 90 deg are the easiest to write); writing
# time (Cao & Zhai stroke time over the simplified path + corners + pen lifts) in the objective with
# weight WRITE per unit of frequency, like the stroke pool's tie-breaker
MAX_CORNERS = 4
CORNER_DEG = 35               # a turn of at least this between digital straight segments is a corner
MIN_TURN_DEG = 20
WRITE = TIE
SEED = 11
PARTS = ("onset", "medial", "vowel", "final")
CANVAS = GL.PARAMS["px"]     # observer canvas (48 px per em)

res = json.load(open(os.path.join(OUT, "layouts.json"), encoding="utf8"))
gutter = res["settings"]["GUTTER"]
square = [b for b in res["block"] if b["width_em"] == 1. and b["style"] == "full" and b["zones"]]
layout = {({"C": "onset", "m": "medial", "V": "vowel", "F": "final"}[z[0]]): z[1:] for z in square[0]["zones"]}
bank = GL.gabor_bank()
SCALE = torch.tensor(meta["band_scale"]["onset"])[None, :, None]
TAU = TAU_FACTOR * meta["tau10"]["onset"]
C0 = float(np.mean(meta["complexity"]["onset"][1:]))
WRITE_MS0 = float(np.mean(meta["write_ms"][1:]))          # one writing-time unit (the pool's mean)
assign = json.load(open(os.path.join(OUT, "assignment.json"), encoding="utf8"))["slots"]
rng = np.random.default_rng(SEED)


def zone_px(part):
    x0, y0, x1, y1 = layout[part]
    return max(2, round((y1 - y0 - gutter) * PX_PER_EM)), max(2, round((x1 - x0 - gutter) * PX_PER_EM))


def to_canvas(grids, part):
    """Pixel grids -> (n, 48, 48) observer images: zone centred in the em canvas, crisp pixels."""
    h, w = grids[0].shape
    cell = CANVAS / PX_PER_EM
    out = np.zeros((len(grids), CANVAS, CANVAS), dtype=np.float32)
    y0 = int(round(CANVAS / 2 - h * cell / 2))
    x0 = int(round(CANVAS / 2 - w * cell / 2))
    for i, g in enumerate(grids):
        up = np.kron(g.astype(np.float32), np.ones((int(cell), int(cell)), dtype=np.float32))
        out[i, y0:y0 + up.shape[0], x0:x0 + up.shape[1]] = up
    return torch.from_numpy(out)


def observe(imgs):
    bands = len(GL.PARAMS["cycles_per_block"])
    up = (GL.features(imgs, bank).reshape(len(imgs), bands, -1) / SCALE).reshape(len(imgs), -1)
    rot = (GL.features(torch.flip(imgs, (1, 2)), bank).reshape(len(imgs), bands, -1) / SCALE).reshape(len(imgs), -1)
    return up, rot


def pixel_complexity(g):
    ink = g.sum()
    if ink == 0:
        return 0.
    p = np.pad(g, 1)
    perim = (np.abs(np.diff(p, axis=0)).sum() + np.abs(np.diff(p, axis=1)).sum())
    return float(perim ** 2 / ink)


NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def pixel_graph(g):
    """Adjacency of ink pixels: orthogonal neighbours, plus diagonal ones unless an orthogonal path of
    two steps already joins them (so a thin line's corners don't form triangles)."""
    pts = list(zip(*np.nonzero(g)))
    S = set(pts)
    adj = {p: set() for p in pts}
    for (y, x) in pts:
        for dy, dx in NB8:
            q = (y + dy, x + dx)
            if q not in S:
                continue
            if dy and dx and ((y + dy, x) in S or (y, x + dx) in S):
                continue
            adj[(y, x)].add(q)
    return adj


def path_geometry(g):
    """(corners, sharpest interior angle in degrees, writing time in ms) of a glyph's skeleton path."""
    lines = skeleton_lines(g)
    corners, sharpest, t = 0, 180., 0.
    h, w = g.shape
    for line in lines:
        pts = [(x * (w - 1) / max(w, h), y * (h - 1) / max(w, h)) for x, y in line]   # true proportions
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            d = math.degrees(math.atan2(-(y1 - y0), x1 - x0)) % 360
            t += GL.SG.stroke_time((d, math.hypot(x1 - x0, y1 - y0) * 2, 0))       # box = 2 stroke units
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 and n2:
                ang = math.degrees(math.acos(max(-1, min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
                if 180 - ang >= CORNER_DEG:                  # a corner; smaller turns follow a curve
                    corners += 1
                sharpest = min(sharpest, ang)
    strokes = max(1, len(lines))
    t += GL.PARAMS["corner_ms"] * corners + GL.PARAMS["lift_ms"] * (strokes - 1)
    return corners, sharpest, t


def valid(g, part):
    """Hard constraints for one glyph (empty grids only for the empty symbol)."""
    if g.sum() == 0:
        return False
    if (g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:]).any():        # 1-px strokes
        return False
    adj = pixel_graph(g)
    # up to MAX_PARTS separate parts (calibrated on real scripts: Latin i j, Kana ハ ニ have two), and
    # at most 2 strokes in all: each part needs max(1, odd-degree pixels / 2) strokes
    left, strokes, parts = set(adj), 0, 0
    while left:
        start = left.pop()
        comp, todo = {start}, [start]
        while todo:
            p = todo.pop()
            for q in adj[p] - comp:
                comp.add(q)
                todo.append(q)
        left -= comp
        parts += 1
        strokes += max(1, sum(len(adj[p]) % 2 for p in comp) // 2)
    if parts > MAX_PARTS or strokes > 2:
        return False
    # counters: background components not touching the border must have >= MIN_HOLE pixels
    bg = ~g.astype(bool)
    lab = np.zeros(g.shape, dtype=int)
    n = 0
    for y in range(g.shape[0]):
        for x in range(g.shape[1]):
            if bg[y, x] and not lab[y, x]:
                n += 1
                stack, size, edge = [(y, x)], 0, False
                lab[y, x] = n
                while stack:
                    cy, cx = stack.pop()
                    size += 1
                    edge |= cy in (0, g.shape[0] - 1) or cx in (0, g.shape[1] - 1)
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < g.shape[0] and 0 <= nx < g.shape[1] and bg[ny, nx] and not lab[ny, nx]:
                            lab[ny, nx] = n
                            stack.append((ny, nx))
                if not edge and size < MIN_HOLE:
                    return False
    corners, sharpest, _ = path_geometry(g)                              # easy to write
    if corners > MAX_CORNERS or sharpest < MIN_TURN_DEG:
        return False
    if part == "onset":                                                  # fill the zone
        ys, xs = np.nonzero(g)
        h, w = g.shape
        if ys.min() > 0 or ys.max() < h - 1 or xs.min() > 0 or xs.max() < w - 1:
            return False
        cy, cx = (h - 1) / 2, (w - 1) / 2
        quads = {(y > cy, x > cx) for y, x in zip(ys, xs) if y != cy and x != cx}
        if len(quads) < 3 or abs(ys.mean() - cy) > .25 * h or abs(xs.mean() - cx) > .25 * w:
            return False
    return True


def rasterise(lines, h, w):
    """Stroke polylines (unit box) -> 1-px pixel grid (Bresenham through pixel centres)."""
    g = np.zeros((h, w), dtype=np.uint8)
    for line in lines:
        pts = [(min(w - 1, max(0, int(round(x * (w - 1))))), min(h - 1, max(0, int(round(y * (h - 1))))))
               for x, y in line]
        if len(pts) == 1:
            g[pts[0][1], pts[0][0]] = 1
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = max(abs(x1 - x0), abs(y1 - y0), 1)
            for t in range(n + 1):
                g[int(round(y0 + (y1 - y0) * t / n)), int(round(x0 + (x1 - x0) * t / n))] = 1
    # thin 2x2 blocks the rasteriser may create
    for y in range(h - 1):
        for x in range(w - 1):
            if g[y:y + 2, x:x + 2].all():
                g[y + 1, x + 1] = 0
    return g


def slot_setup(part):
    syms = SYMBOLS[part]
    rates = stats["rates_per_block"][part]
    f = np.array([max(rates.get(s, 0.), RATE_FLOOR) for s in syms], dtype=np.float32)
    f /= f.sum()                                         # given filled, as in layout_search.py
    names = syms + [EMPTY]
    n = len(names)
    W = np.full((n, n), FLOOR, dtype=np.float32)
    for k, v in stats["misreading_pct"][part].items():
        a, b = k.split(" ")
        if a in names and b in names:
            W[names.index(a), names.index(b)] = W[names.index(b), names.index(a)] = FLOOR + v
    np.fill_diagonal(W, 0)
    return names, f, W, W >= STRICT_PCT


def print_images(lines_list, part):
    """Polylines (unit box) drawn with the round pen in the zone, centred in the em canvas."""
    x0, y0, x1, y1 = layout[part]
    w, h = x1 - x0 - gutter, y1 - y0 - gutter
    box = (.5 - w / 2, .5 - h / 2, .5 + w / 2, .5 + h / 2)
    return GL.render([GL.segments_from_lines(l, box, False) if l else [] for l in lines_list])


def score(grids, part, names, f, W, strict, imgs=None):
    """(cost, broken constraints) of a full slot alphabet (last grid = empty symbol)."""
    if imgs is None:
        imgs = to_canvas(grids, part)
    up, rot = observe(imgs)
    D = torch.cdist(up, up).numpy()
    R = torch.cdist(rot, up).numpy()
    Q = np.exp(-D ** 2 / (2 * TAU * TAU)) + np.exp(-R ** 2 / (2 * TAU * TAU)) + np.exp(-R.T ** 2 / (2 * TAU * TAU))
    np.fill_diagonal(Q, 0)
    traced = print_images([skeleton_lines(g) if g.sum() else [] for g in grids], part)
    c_traced = GL.complexity(traced).numpy()                 # no staircase bias (diagonals not x1.41)
    comp = sum(f[i] * (c_traced[i] / C0 + WRITE * path_geometry(grids[i])[2] / WRITE_MS0)
               for i in range(len(f)))
    conf = float((W * Q).sum() / 2)
    Rmin = np.minimum(R, R.T)
    broken = int(sum(1 for i in range(len(names)) for j in range(i + 1, len(names))
                     if (strict[i, j] and min(D[i, j], Rmin[i, j]) < STRICT_TAU * TAU)
                     or min(D[i, j], Rmin[i, j]) < HARD_TAU * TAU))
    return comp + CONFUSION * conf, broken


def anneal(part):
    names, f, W, strict = slot_setup(part)
    h, w = zone_px(part)
    grids, seeded = [], []
    order = rng.permutation(len(meta["shapes"]))
    for x in names[:-1]:
        g = rasterise(meta["polylines"][assign[part]["glyphs"][x]["shape"]], h, w)
        if not valid(g, part) or any((g == o).all() or (np.rot90(g, 2) == o).all() for o in grids):
            # the rasterised start breaks a constraint: seed from another pool shape, rasterised, that
            # passes every constraint and is distinct (random pixel flips only produced noise)
            for k in order:
                if not meta["shapes"][k] or (part == "onset" and meta["small"][k]):
                    continue
                cand = rasterise(meta["polylines"][k], h, w)
                if valid(cand, part) and not any((cand == o).all() or (np.rot90(cand, 2) == o).all()
                                                 for o in grids):
                    g = cand
                    seeded.append(x)
                    break
        grids.append(g)
    grids.append(np.zeros((h, w), dtype=np.uint8))
    cost, broken = score(grids, part, names, f, W, strict)
    start = (cost, broken)
    best = (cost + 10 * broken, [g.copy() for g in grids], cost, broken)
    accepted = 0
    for step in range(STEPS):
        temp = T_START * (T_END / T_START) ** (step / STEPS)
        i = int(rng.integers(len(names) - 1))
        g = grids[i].copy()
        y, x = rng.integers(h), rng.integers(w)
        g[y, x] ^= 1
        if not valid(g, part):
            continue
        if any((g == other).all() or (np.rot90(g, 2) == other).all()
               for j, other in enumerate(grids) if j != i):
            continue
        trial = grids[:i] + [g] + grids[i + 1:]
        c, b = score(trial, part, names, f, W, strict)
        d = (c + 10 * b) - (cost + 10 * broken)
        if d < 0 or rng.random() < math.exp(-d / temp):
            grids, cost, broken = trial, c, b
            accepted += 1
            if cost + 10 * broken < best[0]:
                best = (cost + 10 * broken, [g.copy() for g in grids], cost, broken)
    return names, best[1], best[2], best[3], start, accepted, seeded


def skeleton_lines(g):
    """Trace the thin pixel graph into polylines (unit box), simplified by Douglas-Peucker."""
    adj = pixel_graph(g)
    h, w = g.shape
    used, lines = set(), []
    nodes = [p for p in adj if len(adj[p]) != 2] or list(adj)[:1]
    for s in nodes:
        for q in adj[s]:
            if (s, q) in used:
                continue
            path, prev, cur = [s], s, q
            used |= {(s, q), (q, s)}
            while True:
                path.append(cur)
                nxt = [r for r in adj[cur] if r != prev]
                if len(adj[cur]) != 2 or not nxt or (cur, nxt[0]) in used:
                    break
                used |= {(cur, nxt[0]), (nxt[0], cur)}
                prev, cur = cur, nxt[0]
            lines.append(dss_vertices(path))
    if not lines and adj:
        lines = [[next(iter(adj))]]
    return [[(x / max(1, w - 1), y / max(1, h - 1)) for y, x in line] for line in lines]


def is_dss(pts):
    """Digital straight segment test (naive 8-connected line through the end points): every pixel's
    offset a*x - b*y from the end points' line lies within one lattice band of width max(|a|, |b|)
    (Debled-Rennesson & Reveilles 1995; recognition simplified to the end-point direction)."""
    (y0, x0), (y1, x1) = pts[0], pts[-1]
    a, b = y1 - y0, x1 - x0
    if a == 0 and b == 0:
        return True
    v = [a * (x - x0) - b * (y - y0) for y, x in pts]
    return max(v) - min(v) < max(abs(a), abs(b))


def dss_vertices(path):
    """Vertices of the path split greedily into maximal digital straight segments: no tolerance
    parameter, and staircases of a straight or diagonal run stay one segment."""
    if len(path) < 3:
        return list(path)
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = i + 1
        while j + 1 < len(path) and is_dss(path[i:j + 2]):
            j += 1
        out.append(path[j])
        i = j
    return out


def douglas_peucker(pts, eps):
    if len(pts) < 3:
        return pts
    (y0, x0), (y1, x1) = pts[0], pts[-1]
    dmax, k = 0., 0
    for i in range(1, len(pts) - 1):
        y, x = pts[i]
        num = abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0))
        d = num / max(1e-9, math.hypot(x1 - x0, y1 - y0))
        if d > dmax:
            dmax, k = d, i
    if dmax <= eps:
        return [pts[0], pts[-1]]
    return douglas_peucker(pts[:k + 1], eps)[:-1] + douglas_peucker(pts[k:], eps)


def print_score(lines_list, part, names, f, W, strict):
    """Score a print-form alphabet (polylines drawn with the round pen in the zone, centred)."""
    x0, y0, x1, y1 = layout[part]
    w, h = x1 - x0 - gutter, y1 - y0 - gutter
    box = (.5 - w / 2, .5 - h / 2, .5 + w / 2, .5 + h / 2)
    imgs = GL.render([GL.segments_from_lines(l, box, False) if l else [] for l in lines_list])
    up, rot = observe(imgs)
    D = torch.cdist(up, up).numpy()
    R = torch.cdist(rot, up).numpy()
    Q = np.exp(-D ** 2 / (2 * TAU * TAU)) + np.exp(-R ** 2 / (2 * TAU * TAU)) + np.exp(-R.T ** 2 / (2 * TAU * TAU))
    np.fill_diagonal(Q, 0)
    c = GL.complexity(imgs).numpy()
    comp = float(sum(f[i] * c[i] / C0 for i in range(len(f))))
    Rmin = np.minimum(R, R.T)
    broken = int(sum(1 for i in range(len(names)) for j in range(i + 1, len(names))
                     if (strict[i, j] and min(D[i, j], Rmin[i, j]) < STRICT_TAU * TAU)
                     or min(D[i, j], Rmin[i, j]) < HARD_TAU * TAU))
    return comp + CONFUSION * float((W * Q).sum() / 2), broken


result, sheet_rows = {"px_per_em": PX_PER_EM, "layout_zones": layout, "slots": {}}, []
t0 = time.time()
for part in PARTS:
    names, grids, cost, broken, start, accepted, seeded = anneal(part)
    invalid = [x for x, g in zip(names[:-1], grids) if not valid(g, part)]
    lines = [skeleton_lines(g) if g.sum() else [] for g in grids]
    pcost, pbroken = print_score(lines, part, names, *slot_setup(part)[1:])
    # the stroke-based alphabet of the hand-made layout, re-scored in this zone for comparison
    stroke_lines = [meta["polylines"][assign[part]["glyphs"][x]["shape"]] for x in names[:-1]] + [[]]
    scost, sbroken = print_score(stroke_lines, part, names, *slot_setup(part)[1:])
    result["slots"][part] = {"zone_px": list(grids[0].shape), "pixel_cost": cost, "pixel_broken": broken,
                             "start_cost": start[0], "start_broken": start[1], "accepted_moves": accepted,
                             "seeded_from_pool": seeded, "invalid_glyphs": invalid,
                             "print_cost": pcost, "print_broken": pbroken,
                             "stroke_alphabet_cost": scost, "stroke_alphabet_broken": sbroken,
                             "glyphs": {x: g.tolist() for x, g in zip(names[:-1], grids)},
                             "print_lines": {x: l for x, l in zip(names[:-1], lines)}}
    sheet_rows.append((part, names[:-1], grids, lines))
    print(f"{part:6} pixels {cost:.3f} (broken {broken}; start {start[0]:.3f}/{start[1]})  print form "
          f"{pcost:.3f} (broken {pbroken})  stroke alphabet {scost:.3f} (broken {sbroken})  "
          f"accepted {accepted}  seeded {seeded}  invalid {invalid}  {time.time() - t0:.0f}s", flush=True)
with open(os.path.join(OUT, "pixel_glyphs.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, default=float)

# ---- key: pixel font (big pixels) and the print form beneath ----
P = 6                                                  # screen pixels per glyph pixel
font = ImageFont.load_default(size=14)
cols = max(len(n) for _, n, _, _ in sheet_rows)
cw = 13 * P
sheet = Image.new("RGB", (90 + cols * (cw + 10), len(sheet_rows) * (2 * cw + 50)), (252, 250, 245))
d = ImageDraw.Draw(sheet)
for r, (part, names, grids, lines) in enumerate(sheet_rows):
    y = 10 + r * (2 * cw + 50)
    d.text((8, y + cw // 2), part, fill=(20, 20, 20), font=font)
    for c, (x, g, l) in enumerate(zip(names, grids, lines)):
        X = 90 + c * (cw + 10)
        for (py, px) in zip(*np.nonzero(g)):
            d.rectangle([X + px * P, y + py * P, X + px * P + P - 1, y + py * P + P - 1], fill=(20, 20, 20))
        h, w = g.shape
        for line in l:
            pts = [(X + p[0] * (w - 1) * P + P / 2, y + cw + 12 + p[1] * (h - 1) * P + P / 2) for p in line]
            if len(pts) == 1:
                d.ellipse([pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3], fill=(20, 20, 20))
            else:
                d.line(pts, fill=(20, 20, 20), width=max(2, P - 1), joint="curve")
        d.text((X, y + 2 * cw + 18), x, fill=(150, 40, 40), font=font)
sheet.save(os.path.join(OUT, "pixel_key.png"))
print("wrote", os.path.join(OUT, "pixel_glyphs.json"), "and pixel_key.png")
