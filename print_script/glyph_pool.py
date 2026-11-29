# Candidate glyph pool and V1-like observer for the Globasa print script.
# Pool: connected sets of 1-3 strokes on a 3x3 grid of nodes, plus a dot and the blank. A stroke is a
# straight line between neighbouring nodes or a circular arc (quarter or half turn, either side) between
# neighbouring nodes or nodes one full step apart; 3-stroke shapes hold at most MAX_CURVED_IN_3 arcs
# (the full set is 31k shapes, too many for pairwise tables).
# Each shape is placed in every slot box of the block (onset, medial, vowel, final; half = narrow
# standalone element), rendered as soft signed-distance strokes with one pen width for all slots.
# Observer: a Gabor bank (3 frequencies x 8 orientations, quadrature pairs) by FFT, pooled at stride 4.
# The stage is linear, so the distance between two blocks that differ in one slot equals the distance
# between the two slot glyphs: per-slot tables are exact for such pairs.
# Writes print_script/cache/: pool.json (shapes, complexity, pen lifts, writing time) and per slot
# D_<slot>.npy (upright pairs) and R_<slot>.npy (glyph i rotated 180 deg in its box vs glyph j).
# Rebuilt only when PARAMS or the code of glyph_pool.py / topo.py change (key stored in pool.json).
import hashlib
import itertools
import json
import math
import os
import sys

import numpy as np
import scipy.ndimage
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
sys.path.insert(0, B.ROOT)
os.chdir(B.ROOT)                   # shorthand_geometry reads its JSON by relative path
import shorthand_geometry as SG
import topo

CACHE = os.path.join(B.ROOT, "print_script", "cache")
PARAMS = {
    "px": 48, "pen": 0.07, "soft": 0.012, "max_strokes": 3,
    # a glyph must span its whole slot in at least one direction: no corner fragments that differ
    # only by position, no filled blobs (small closed triangles) that game perimetric complexity
    "min_extent": 1.0,
    # dots (at any of the 9 nodes) and small marks (1-2 strokes not spanning the slot) are fair game for
    # vowels and reduced consonants (user), not for onsets (problem.py bans them there)
    "small_max_strokes": 2,
    "sweeps": (90, -90, 180, -180), "max_curved_in_3": 1, "arc_steps": 8,
    # slot boxes in block units (x0, y0, x1, y1), y down
    "boxes": {"onset": (0.06, 0.06, 0.44, 0.68), "medial": (0.06, 0.78, 0.44, 0.94),
              "vowel": (0.56, 0.06, 0.94, 0.44), "final": (0.56, 0.56, 0.94, 0.94),
              "half": (0.06, 0.06, 0.44, 0.94)},
    "cycles_per_block": (3, 5, 8), "orientations": 8, "pool_stride": 4,
    "corner_ms": 40, "lift_ms": 200,
    # a loop must keep an open counter in its slot: hole area >= (min_counter_pens x pen)^2
    "min_counter_pens": 1.5,
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)

NODES = [(x, y) for y in (0, .5, 1) for x in (0, .5, 1)]


def arc_points(a, b, sweep, steps):
    """Points along the stroke from node a to node b; sweep 0 = straight, else a circular arc
    turning |sweep| degrees, bulging to one side (sign)."""
    (ax, ay), (bx, by) = NODES[a], NODES[b]
    if sweep == 0:
        return [(ax, ay), (bx, by)]
    chord = math.hypot(bx - ax, by - ay)
    half = math.radians(abs(sweep) / 2)
    r = chord / (2 * math.sin(half))
    ux, uy = (bx - ax) / chord, (by - ay) / chord
    h = r * math.cos(half) * (1 if sweep > 0 else -1)
    cx, cy = (ax + bx) / 2 - uy * h, (ay + by) / 2 + ux * h
    a0, a1 = math.atan2(ay - cy, ax - cx), math.atan2(by - cy, bx - cx)
    d = (a1 - a0) % (2 * math.pi)
    if sweep < 0:
        d -= 2 * math.pi
    if abs(abs(d) - math.radians(abs(sweep))) > 1e-6:
        d = d - 2 * math.pi if d > 0 else d + 2 * math.pi
    return [(cx + r * math.cos(a0 + d * i / steps), cy + r * math.sin(a0 + d * i / steps))
            for i in range(steps + 1)]


def primitives():
    out = []
    for a, b in itertools.combinations(range(9), 2):
        dx, dy = abs(NODES[a][0] - NODES[b][0]), abs(NODES[a][1] - NODES[b][1])
        neighbours = max(dx, dy) == .5
        if neighbours:
            out.append((a, b, 0))
        if neighbours or (dx, dy) in ((1, 0), (0, 1)):
            for sw in PARAMS["sweeps"]:
                pts = arc_points(a, b, sw, PARAMS["arc_steps"])
                if all(-1e-6 <= x <= 1 + 1e-6 and -1e-6 <= y <= 1 + 1e-6 for x, y in pts):
                    out.append((a, b, sw))
    return out


PRIMS = primitives()
POLY = [arc_points(a, b, sw, PARAMS["arc_steps"]) for a, b, sw in PRIMS]


def shapes():
    """Blank, a dot at each node, connected primitive sets of 1..max_strokes spanning the box in one
    direction, then small ones (1..small_max_strokes strokes, not spanning it)."""
    out = [()] + [("dot", v) for v in range(9)]
    small = []
    for k in range(1, PARAMS["max_strokes"] + 1):
        for combo in itertools.combinations(range(len(PRIMS)), k):
            if k == 3 and sum(PRIMS[e][2] != 0 for e in combo) > PARAMS["max_curved_in_3"]:
                continue
            nodes = [{PRIMS[e][0], PRIMS[e][1]} for e in combo]
            reached, frontier = {0}, [0]
            while frontier:
                i = frontier.pop()
                for j in range(k):
                    if j not in reached and nodes[j] & nodes[i]:
                        reached.add(j)
                        frontier.append(j)
            if len(reached) < k:
                continue
            pts = [q for e in combo for q in POLY[e]]
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            if max(max(xs) - min(xs), max(ys) - min(ys)) >= PARAMS["min_extent"] - 1e-6:
                out.append(combo)
            elif k <= PARAMS["small_max_strokes"]:
                small.append(combo)
    return out + small


def is_dot(shape):
    return bool(shape) and shape[0] == "dot"


def is_small(shape):
    """Dots and marks that do not span the slot (only vowels and reduced consonants may use them)."""
    if not shape:
        return False
    if is_dot(shape):
        return True
    pts = [q for e in shape for q in POLY[e]]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    return max(max(xs) - min(xs), max(ys) - min(ys)) < PARAMS["min_extent"] - 1e-6


def pen_lifts_and_time(shape):
    if not shape:
        return 0, 0.
    if is_dot(shape):
        return 0, 60.                   # a tap (fallback: dots are not in the Cao & Zhai line model)
    degree = [0] * 9
    t = 0.
    for e in shape:
        a, b, sw = PRIMS[e]
        (ax, ay), (bx, by) = NODES[a], NODES[b]
        degree[a] += 1
        degree[b] += 1
        d = math.degrees(math.atan2(-(by - ay), bx - ax)) % 360     # counterclockwise from east, y up
        t += SG.stroke_time((d, math.hypot(bx - ax, by - ay), -sw))  # y down here: sense flips
    odd = sum(v % 2 for v in degree)
    strokes = max(1, odd // 2)
    lifts = strokes - 1
    t += PARAMS["corner_ms"] * (len(shape) - strokes) + PARAMS["lift_ms"] * lifts
    return lifts, t


def polylines(shape):
    """Unit-box polylines of a shape (render_sample.py draws these)."""
    if is_dot(shape):
        return [[tuple(NODES[shape[1]])]]
    return [POLY[e] for e in shape]


def segments(shape, box, rotate):
    """List of segments (x0, y0, x1, y1) in block units; a dot is a zero-length segment."""
    x0, y0, x1, y1 = box
    def place(p):
        x, y = (1 - p[0], 1 - p[1]) if rotate else p
        return x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    out = []
    for line in polylines(shape):
        pts = [place(p) for p in line]
        out += [pts[0] + pts[0]] if len(pts) == 1 else [p + q for p, q in zip(pts, pts[1:])]
    return out


def render(seg_lists, batch=256):
    """(G, px, px) float32 ink images from per-glyph segment lists (blank = no segments)."""
    px = PARAMS["px"]
    S = max(1, max(len(s) for s in seg_lists))
    c = (torch.arange(px, dtype=torch.float32) + .5) / px
    P = torch.stack(torch.meshgrid(c, c, indexing="xy"), -1).reshape(-1, 2)         # (N, 2) x, y
    out = []
    for i in range(0, len(seg_lists), batch):
        chunk = seg_lists[i:i + batch]
        segs = torch.full((len(chunk), S, 4), float("nan"))
        for j, s in enumerate(chunk):
            if s:
                segs[j, :len(s)] = torch.tensor(s)
        A, Bp = segs[..., None, :2], segs[..., None, 2:]                            # (b, S, 1, 2)
        AB = Bp - A
        t = (((P - A) * AB).sum(-1) / (AB * AB).sum(-1).clamp_min(1e-9)).clamp(0, 1)
        dist = torch.nan_to_num((P - (A + t[..., None] * AB)).norm(dim=-1), nan=9.).amin(1)
        out.append(torch.sigmoid((PARAMS["pen"] / 2 - dist) / PARAMS["soft"]).reshape(-1, px, px))
        del segs, A, Bp, AB, t, dist
    return torch.cat(out)


def loop_count(shape):
    g = topo.graph(list(shape), PRIMS)
    return 0 if g is None else len(g[1]) - g[0] + 1


def blobs(imgs, loops):
    """True where a shape with a loop shows no open counter at this slot's size (a lens of ink)."""
    min_area = (PARAMS["min_counter_pens"] * PARAMS["pen"] * PARAMS["px"]) ** 2
    out = []
    for img, lp in zip(imgs.numpy(), loops):
        if lp == 0:
            out.append(False)
            continue
        lab, n = scipy.ndimage.label(img < .5)
        edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        holes = [np.sum(lab == i) for i in range(1, n + 1) if i not in edge]
        out.append(bool(not holes or max(holes) < min_area))
    return out


def gabor_bank():
    px = PARAMS["px"]
    n = 2 * px                                          # zero-padded FFT size
    f = torch.fft.fftfreq(n) * n / px                   # cycles per block
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    bank = []
    for cyc in PARAMS["cycles_per_block"]:
        sigma_f = cyc * .35                             # about one-octave bandwidth
        for k in range(PARAMS["orientations"]):
            th = math.pi * k / PARAMS["orientations"]
            u0, v0 = cyc * math.cos(th), cyc * math.sin(th)
            # one-sided Gaussian in frequency = complex (even + odd phase) Gabor in space
            bank.append(torch.exp(-((fx - u0) ** 2 + (fy - v0) ** 2) / (2 * sigma_f ** 2)))
    return torch.stack(bank).to(DEVICE)                 # (F, n, n)


def features(imgs, bank, batch=256):
    """(G, dims) float32: pooled complex Gabor responses, each frequency band scaled to unit RMS."""
    px, n, st = PARAMS["px"], 2 * PARAMS["px"], PARAMS["pool_stride"]
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.fft.fft2(imgs[i:i + batch].to(DEVICE), s=(n, n))                   # (b, n, n)
        r = torch.fft.ifft2(x[:, None] * bank[None])[..., :px, :px]                  # (b, F, px, px)
        r = torch.view_as_real(r).permute(0, 1, 4, 2, 3).reshape(len(x), -1, px, px)
        out.append(torch.nn.functional.avg_pool2d(r, st).reshape(len(x), -1).cpu())
        del x, r
    return torch.cat(out)


def complexity(imgs):
    """Perimetric complexity: perimeter^2 / ink area (Pelli et al. 2006), from the soft render."""
    gy = imgs[:, 1:, :-1] - imgs[:, :-1, :-1]
    gx = imgs[:, :-1, 1:] - imgs[:, :-1, :-1]
    perim = (gx ** 2 + gy ** 2).sqrt().sum((1, 2))
    ink = imgs.sum((1, 2))
    return torch.where(ink > 0, perim ** 2 / ink.clamp_min(1e-9), torch.zeros_like(ink))


# the cache key covers PARAMS and the code that builds the tables, so editing either rebuilds them
_here = os.path.dirname(os.path.abspath(__file__))
_code = b"".join(open(os.path.join(_here, f), "rb").read() for f in ("glyph_pool.py", "topo.py"))
key = hashlib.sha1(json.dumps(PARAMS, sort_keys=True).encode() + _code).hexdigest()[:12]
meta_path = os.path.join(CACHE, "pool.json")
try:
    with open(meta_path, encoding="utf8") as fh:
        up_to_date = json.load(fh).get("key") == key
except (OSError, ValueError):            # missing or half-written: rebuild
    up_to_date = False
if up_to_date:
    print("pool cache up to date:", meta_path)
    sys.exit()

os.makedirs(CACHE, exist_ok=True)
pool = shapes()
lifts_time = [pen_lifts_and_time(s) for s in pool]
loops = [loop_count(s) for s in pool]
bank = gabor_bank()
meta = {"key": key, "params": PARAMS, "device": DEVICE,
        "shapes": [list(s) for s in pool], "nodes": NODES, "prims": PRIMS,
        "polylines": [[[[round(x, 4), round(y, 4)] for x, y in line] for line in polylines(s)] for s in pool],
        "pen_lifts": [lt[0] for lt in lifts_time], "write_ms": [lt[1] for lt in lifts_time],
        "complexity": {}, "blob": {}, "small": [is_small(s) for s in pool]}
print(f"{len(pool)} shapes, device {DEVICE}")
for slot, box in PARAMS["boxes"].items():
    up = render([segments(s, box, False) if s else [] for s in pool])
    rot = render([segments(s, box, True) if s else [] for s in pool])
    meta["complexity"][slot] = complexity(up).tolist()
    meta["blob"][slot] = blobs(up, loops)
    fu, fr = features(up, bank), features(rot, bank)
    del up, rot
    # rescale: each frequency band to unit RMS over the pool, so no band dominates the distance
    bands = len(PARAMS["cycles_per_block"])
    fu, fr = fu.reshape(len(pool), bands, -1), fr.reshape(len(pool), bands, -1)
    scale = fu.pow(2).mean((0, 2)).sqrt().clamp_min(1e-9)[None, :, None]
    fu, fr = (fu / scale).reshape(len(pool), -1), (fr / scale).reshape(len(pool), -1)
    np.save(os.path.join(CACHE, f"D_{slot}.npy"), torch.cdist(fu, fu).numpy().astype(np.float32))
    np.save(os.path.join(CACHE, f"R_{slot}.npy"), torch.cdist(fr, fu).numpy().astype(np.float32))
    print(f"  {slot}: features {fu.shape[1]} dims")
    del fu, fr
with open(meta_path + ".tmp", "w", encoding="utf8") as fh:     # atomic: no half-written cache key
    json.dump(meta, fh)
os.replace(meta_path + ".tmp", meta_path)
print("wrote", CACHE)
