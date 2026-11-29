# Stroke glyphs judged by a feature-based reader (literature basis: print_script/out/PROGRESS.md, "A better
# basis for optimising letters").
# 1. Representation: every letter is at most 2 strokes, each a clamped cubic B-spline (N_CTRL control
#    points in the zone's unit box, kept inside by a sigmoid), drawn with a round pen of PEN_EM; smooth by
#    construction (smoothing splines: Berio et al. 2025), stroke count fixed by construction. Starts: the
#    stroke alphabet (out/assignment.json), each primitive fitted by least squares. Rendered differentiably
#    (distance to the sampled spline, own small torch rasteriser, no new dependency).
# 2. Reader: humans identify letters from ~7 independently detected features, not by template matching
#    (Pelli et al. 2006); the features that matter are line ends first, then horizontals, crossings and
#    lines and curves in the top/bottom/left/right of the letter (Fiset et al. 2008; Wiley et al. 2016).
#    The feature reader maps each glyph to soft, differentiable feature maps on a coarse spatial grid:
#      lines by orientation (4), curves by opening direction (4), corners, line ends, junctions
#      (local degree >= 3: a passing line counts 2 branches, an ending line 1, so it does not depend on
#      how a shape is cut into strokes),
#    and identification error is the union bound under independent feature noise, upright and turned
#    180 degrees (boustrophedon). The noise is calibrated so Latin lowercase (DejaVu Sans skeletons) has
#    1% error; the glance reader pools the same features on a coarser grid, calibrated the same way.
#    The screen-pixel reader (script_sizes.py) stays only for the physical size limit: the comfortable size
#    is the smallest px/em at which every slot's pixel error is <= 1%.
# Optimiser as hybrid_glyphs.py: L-BFGS on an augmented Lagrangian (zone fill), exact rules per outer
# iteration with step halving (genus <= 2, near-retrace, corners, fill).
# PRINT_SCRIPT_STRUCTURE=block|baseline. Writes out/stroke_<structure>.json, out/stroke_<structure>_key.png.
import json
import math
import os
import sys
import time

import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyph_lib as GL
import pixel_lib as PL
import structures as S
from problem import *       # SYMBOLS, stats, RATE_FLOOR, FLOOR, EMPTY, CONFUSION, OUT, B (problem.py)

torch.set_num_threads(int(os.environ.get("PRINT_SCRIPT_THREADS", 2)))   # thermal limit (user)
torch.set_grad_enabled(True)
STRUCTURE = os.environ.get("PRINT_SCRIPT_STRUCTURE", "baseline")
PARTS = ("onset", "medial", "vowel", "final")
N_CTRL, N_SAMPLE = 5, 24
# pen width (user: thick lines encourage simplicity, like fonts made for low resolutions, the early system
# fonts): whole screen pixels at the design size, as Chicago (Mac, 12 px), the IBM VGA 8x16 font and Amiga
# Topaz draw their stems 2 px wide; PEN_PX at TARGET_PX, scaled with the size like a font. With the white-
# space rule (gap >= one pen) a thick pen leaves room for fewer strokes.
PEN_PX = float(os.environ.get("STROKE_PEN_PX", 2))
FINE = 4
SIZES = range(8, 29)
OPT_SIZES = (14, 16, 18, 20)
OUTER, INNER = int(os.environ.get("STROKE_OUTER", 20)), 10
# Complexity vs distinction, made explicit (user): the simplicity-informativeness trade-off of efficient
# communication (Kemp & Regier 2012; Kemp, Xu & Regier 2018; Han et al. 2022 for Chinese characters).
# Minimise frequency-weighted complexity (Pelli's perimeter^2 / ink at the design size) SUBJECT TO each
# reader's frequency-weighted identification error <= EPS at the design size TARGET_PX (pixel reader) and
# for the feature and glance readers (Latin lowercase = 1% on each by calibration). EPS and TARGET_PX are the
# knobs: "this distinct at this size, as simple as possible"; sweeping EPS traces the Pareto front
# (out/stroke_<structure>_eps<EPS>.json). Infeasible targets show up as unmet constraints, not as a silent
# trade.
EPS = float(os.environ.get("STROKE_EPS", .01))
TARGET_PX = int(os.environ.get("STROKE_TARGET_PX", 16))
# similarity penalised pair by pair (user): an average error can hide one near-identical pair, so every
# pair's confusion probability (upright and 180-degree twins) must also stay under EPS_PAIR, scaled by the
# pair's functional load (misreading weight W / mean, clipped to [1/4, 4]: pairs whose merger costs more
# words must be more distinct); a smooth maximum (log-sum-exp, temperature PAIR_TAU in log units) over pairs,
# for each of the three readers
EPS_PAIR = float(os.environ.get("STROKE_EPS_PAIR", EPS / 4))
PAIR_TAU = .5
PEN_EM = PEN_PX / TARGET_PX
BEND_W = .002
MU0, MU_GROWTH = 10., 2.
BACKTRACK = 4
# as simple as possible, more complex only to stay distinct (user): discrete simplification moves every
# SIMPLIFY_EVERY outer iterations, most complex letters first: drop one stroke, or replace the letter by one
# of the LIB_TRY simplest single-stroke shapes; accepted when the constrained merit improves and the exact
# rules hold
SIMPLIFY_EVERY, LIB_TRY = 4, 6
RHO = .08                      # junction / line-end radius in box units
CURVE_R = .15                  # bends tighter than this radius (box units) count as curves, not lines
GRID, GRID_SIGMA = 3, .25      # feature reader: 3 x 3 positions (top/middle/bottom x left/centre/right)
GLANCE_GRID, GLANCE_SIGMA = 2, .45
TARGET = .01

sizes = json.load(open(os.path.join(OUT, "script_sizes.json"), encoding="utf8"))
NOISE, EYE = sizes["noise_sd"], sizes["eye_sigma_px"]
st = S.load(STRUCTURE)


# ---------------- splines ----------------
def bspline_basis(k=N_CTRL, n=N_SAMPLE, degree=3):
    """(n, k) clamped uniform B-spline basis (Cox-de Boor), so sampled points = basis @ control points."""
    inner = np.linspace(0, 1, k - degree + 1)
    knots = np.concatenate([[0] * degree, inner, [1] * degree])
    t = np.linspace(0, 1, n)
    t[-1] -= 1e-9
    Bm = np.array([[1. if knots[i] <= tt < knots[i + 1] else 0. for i in range(len(knots) - 1)] for tt in t])
    for d in range(1, degree + 1):
        nb = np.zeros((n, len(knots) - 1 - d))
        for i in range(len(knots) - 1 - d):
            a = (t - knots[i]) / (knots[i + d] - knots[i]) if knots[i + d] > knots[i] else 0
            b = (knots[i + d + 1] - t) / (knots[i + d + 1] - knots[i + 1]) if knots[i + d + 1] > knots[i + 1] else 0
            nb[:, i] = a * Bm[:, i] + b * Bm[:, i + 1]
        Bm = nb
    return Bm


BASIS = torch.tensor(bspline_basis(), dtype=torch.float32)


def resample(line, n):
    """Polyline -> n points evenly spaced along its length."""
    pts = np.array(line, dtype=float)
    if len(pts) == 1:
        return np.repeat(pts, n, 0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.repeat(pts[:1], n, 0)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])], 1)


def fit_controls(line):
    pts = resample(line, N_SAMPLE)
    c = np.linalg.lstsq(bspline_basis(), pts, rcond=None)[0]
    return np.clip(c, .02, .98)


# ---------------- the feature reader ----------------
SAFE = torch.tensor([1e-6, 3e-7])         # tiny fixed offset: collapsed control points give zero-length
                                          # segments, whose direction (atan2) has no gradient


def _angle(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def features(P, M, grid=GRID, sigma=GRID_SIGMA):
    """P (G, S, N, 2) points in the unit box, M (G, S) stroke mask -> (G, C * grid^2) feature vectors."""
    return feature_maps(P, M, ((grid, sigma),))[0].reshape(len(P), -1)


def turned(maps):
    """Feature maps of the glyphs turned 180 degrees, without recomputing: positions flip both ways; line
    orientations are axial (unchanged); a curve opening in direction k*90 deg opens in (k+2)*90 deg;
    corners, line ends and junctions are unchanged. Channels: 0-3 lines, 4-7 curves, 8-10 the rest."""
    perm = [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10]
    return maps[:, perm].flip(2, 3)


def feature_maps(P, M, specs):
    """Feature maps (G, C, grid, grid) for each (grid, sigma) in specs, from one feature extraction."""
    G, Sn, N, _ = P.shape
    m = M[:, :, None].float()
    d = P[:, :, 1:] - P[:, :, :-1] + SAFE
    ds = torch.sqrt((d ** 2).sum(-1) + 1e-8)                               # (G, S, N-1)
    mid = (P[:, :, 1:] + P[:, :, :-1]) / 2
    theta = torch.atan2(d[..., 1], d[..., 0])
    turn = _angle(theta[:, :, 1:] - theta[:, :, :-1])                      # (G, S, N-2) at inner vertices
    ds_v = (ds[:, :, 1:] + ds[:, :, :-1]) / 2
    kappa = turn / (ds_v + 1e-3)
    kseg = F.pad(kappa.abs(), (1, 0)) / 2 + F.pad(kappa.abs(), (0, 1)) / 2  # per segment
    straight = torch.exp(-(kseg * CURVE_R) ** 2)
    sgn = torch.tanh(5 * (F.pad(turn, (1, 0)) + F.pad(turn, (0, 1))))
    normal = theta + sgn * math.pi / 2                                    # the side the curve opens to
    feats = []                                                            # (positions, weights (G, K, C))
    line_w = torch.stack([((1 + torch.cos(2 * (theta - k * math.pi / 4))) / 2) ** 2 for k in range(4)], -1)
    curve_w = torch.stack([torch.relu(torch.cos(normal - k * math.pi / 2)) ** 2 for k in range(4)], -1)
    w_seg = (ds * m)[..., None]
    feats.append((mid, torch.cat([line_w * (straight[..., None] * w_seg),
                                  curve_w * ((1 - straight)[..., None] * w_seg)], -1)))
    turn3 = F.avg_pool1d(turn.reshape(G * Sn, 1, -1), 3, 1, 1).reshape(G, Sn, -1) * 3
    corner = torch.sigmoid((turn3.abs() - .6) / .1) / 3 * m
    feats.append((P[:, :, 1:-1], corner[..., None]))
    # line ends and junctions from distances between strokes
    flat = P.reshape(G, Sn * N, 2)
    D = torch.cdist(flat, flat).reshape(G, Sn, N, Sn, N)
    idx = torch.arange(N)
    own_far = (idx[:, None] - idx[None, :]).abs() > 4                     # same stroke, away along it
    big = 10.
    valid_other = M[:, None, None, :, None].float()
    eye = torch.eye(Sn, dtype=torch.bool)
    allow = (~eye)[None, :, None, :, None] | own_far[None, None, :, None, :]
    Dm = torch.where(allow & (valid_other > 0), D, torch.full_like(D, big))
    ends = torch.stack([P[:, :, 0], P[:, :, -1]], 2)                      # (G, S, 2, 2)
    d_end = torch.stack([Dm[:, :, 0].amin((-1, -2)), Dm[:, :, -1].amin((-1, -2))], 2)
    free = torch.sigmoid((d_end - RHO) / (RHO / 4)) * M[:, :, None].float()
    feats.append((ends, free[..., None]))
    # local degree at every sample point: own stroke 2 (1 near its own end), each other line nearby
    # 2 (1 if it ends there)
    tau = RHO / 4
    near_l = torch.sigmoid((RHO - Dm.amin(-1)) / tau)                     # (G, S, N, S): line l near q
    end_pts = torch.cdist(flat, ends.reshape(G, Sn * 2, 2)).reshape(G, Sn, N, Sn, 2).amin(-1)
    end_l = torch.sigmoid((RHO - end_pts) / tau)
    contrib = near_l * (2 - end_l) * M[:, None, None, :].float()
    own = 2 - end_l.diagonal(dim1=1, dim2=3).permute(0, 2, 1)             # (G, S, N)
    other = (contrib * (~eye)[None, :, None, :]).sum(-1)
    selfx = contrib.diagonal(dim1=1, dim2=3).permute(0, 2, 1)             # a stroke crossing itself
    deg = own + other + selfx
    ds_pt = F.pad(ds, (1, 0)) / 2 + F.pad(ds, (0, 1)) / 2
    junction = torch.relu(deg - 2.4) * ds_pt / (2 * RHO) * m
    feats.append((P, junction[..., None]))
    pos = torch.cat([p.reshape(G, -1, 2) for p, _ in feats], 1)
    nch = sum(w.shape[-1] for _, w in feats)
    wts, c0 = [], 0
    for p, w in feats:                                                    # block-diagonal channel layout
        w = w.reshape(G, -1, w.shape[-1])
        wts.append(F.pad(w, (c0, nch - c0 - w.shape[-1])))
        c0 += w.shape[-1]
    wts = torch.cat(wts, 1)                                               # (G, K, C)
    out = []
    for grid, sigma in specs:
        g1 = (torch.arange(grid, dtype=torch.float32) + .5) / grid
        centres = torch.stack(torch.meshgrid(g1, g1, indexing="xy"), -1).reshape(-1, 2)  # (x, y), row-major in y
        kern = torch.exp(-((pos[:, :, None, :] - centres[None, None]) ** 2).sum(-1) / (2 * sigma ** 2))
        out.append(torch.einsum("gkc,gkp->gcp", wts, kern).reshape(G, nch, grid, grid))
    return out


def union_error(Fv, Fr, noise, f=None):
    """Per-letter identification error (union bound, upright competitors and 180-degree twins) of feature
    vectors Fv (n, d) with turned versions Fr; the last rows may be extra competitors (the empty symbol)."""
    n = len(Fv)
    D = torch.cdist(Fv, Fv) + 1e-6
    R = torch.cdist(Fr, Fv) + 1e-6
    P = torch.special.ndtr(-D / (2 * noise)) + torch.special.ndtr(-R / (2 * noise)) \
        + torch.special.ndtr(-R.T / (2 * noise))
    P = P * (1 - torch.eye(n))
    return torch.clamp(P.sum(1), max=1), P


# ---------------- Latin calibration of the feature readers ----------------
def latin_strokes(chars, font_path, px=64):
    """Letters as skeleton polylines in their typographic box (font ascent + descent x advance), unit box."""
    font = ImageFont.truetype(font_path, px)
    asc, desc = font.getmetrics()
    out = []
    for ch in chars:
        w = max(8, int(math.ceil(font.getlength(ch))))
        img = Image.new("L", (w, asc + desc), 0)
        ImageDraw.Draw(img).text((0, 0), ch, fill=255, font=font)
        sk = PL.zhang_suen(np.asarray(img) > 127)
        lines = PL.skeleton_lines(sk)
        out.append([resample(l, N_SAMPLE) for l in lines if len(l)])
    return out


def pack(glyph_lines):
    Smax = max(len(g) for g in glyph_lines)
    P = np.zeros((len(glyph_lines), Smax, N_SAMPLE, 2), dtype=np.float32)
    M = np.zeros((len(glyph_lines), Smax), dtype=bool)
    for i, g in enumerate(glyph_lines):
        for s, l in enumerate(g):
            P[i, s], M[i, s] = l, True
    return torch.tensor(P), torch.tensor(M)


def calibrate(P, M, grid, sigma, weights=None):
    with torch.no_grad():
        Fv, Fr = features(P, M, grid, sigma), features(1 - P, M, grid, sigma)
    lo, hi = 1e-4, 1e3
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        e = union_error(Fv, Fr, mid)[0]
        e = float(e.mean() if weights is None else (weights * e).sum())
        lo, hi = (mid, hi) if e < TARGET else (lo, mid)
    return lo


font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LATIN = "abcdefghijklmnopqrstuvwxyz"
lat_P, lat_M = pack(latin_strokes(LATIN, font_path))
FEAT_NOISE = calibrate(lat_P, lat_M, GRID, GRID_SIGMA)
GLANCE_NOISE = calibrate(lat_P, lat_M, GLANCE_GRID, GLANCE_SIGMA)
with torch.no_grad():                    # the re-indexed 180-degree twins equal recomputed ones
    _m = feature_maps(lat_P, lat_M, ((GRID, GRID_SIGMA),))[0]
    _r = feature_maps(1 - lat_P, lat_M, ((GRID, GRID_SIGMA),))[0]
    _dev = float((turned(_m) - _r).abs().max() / _r.abs().max())
    assert _dev < 1e-3, f"turned() deviates by {_dev:.3g}"
print(f"feature reader calibrated on Latin lowercase: noise {FEAT_NOISE:.4f}, glance {GLANCE_NOISE:.4f}", flush=True)


# ---------------- rendering for the pixel reader ----------------
def eye_kernel():
    r = 3
    ax = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * EYE ** 2))
    return (k / k.sum())[None, None]


KERNEL = eye_kernel()


_GRIDS = {}


def pixel_centres(H, W):
    if (H, W) not in _GRIDS:
        ys, xs = torch.meshgrid(torch.arange(H) + .5, torch.arange(W) + .5, indexing="ij")
        _GRIDS[(H, W)] = torch.stack([xs, ys], -1).reshape(-1, 2)
    return _GRIDS[(H, W)]


def blur_eye(scr):
    """(n, h, w) screen coverage -> eye-blurred, padded."""
    return F.conv2d(F.pad(scr[:, None], (3, 3, 3, 3)), KERNEL, padding=3)[:, 0]


def render(P, M, part, px, blur=True, fine=FINE, soft=.5):
    """Screen image (n, h, w) of strokes at px px/em in the snapped zone (area-averaged coverage)."""
    h, w = S.snap(st, px)["size"][part]
    r = PEN_EM * px / 2 * fine
    H, W = h * fine, w * fine
    q = pixel_centres(H, W)                                               # fine pixel centres
    X = r + P[..., 0] * max(W - 2 * r, 1)
    Y = r + P[..., 1] * max(H - 2 * r, 1)
    pts = torch.stack([X, Y], -1)
    a, b = pts[:, :, :-1].reshape(len(P), -1, 2), pts[:, :, 1:].reshape(len(P), -1, 2)
    seg_ok = M[:, :, None].expand(-1, -1, N_SAMPLE - 1).reshape(len(P), -1)
    ab = b - a
    t = (((q[None, :, None] - a[:, None]) * ab[:, None]).sum(-1) / ((ab ** 2).sum(-1)[:, None] + 1e-6)).clamp(0, 1)
    proj = a[:, None] + t[..., None] * ab[:, None]
    dist = torch.sqrt(((q[None, :, None] - proj) ** 2).sum(-1) + 1e-6)
    dist = torch.where(seg_ok[:, None], dist, torch.full_like(dist, 1e4)).amin(-1)
    cov = torch.sigmoid((r - dist) / (soft * fine / FINE)).reshape(len(P), 1, H, W)
    scr = F.avg_pool2d(cov, fine)
    if not blur:
        return scr[:, 0]
    scr = F.pad(scr, (3, 3, 3, 3))
    return F.conv2d(scr, KERNEL, padding=3)[:, 0]


def pixel_error(P, M, part, px, f, imgs=None):
    imgs = render(P, M, part, px) if imgs is None else imgs
    imgs = torch.cat([imgs, torch.zeros_like(imgs[:1])])                  # the empty symbol
    flat = imgs.reshape(len(imgs), -1)
    rot = torch.flip(imgs, (1, 2)).reshape(len(imgs), -1)
    e, Pm = union_error(flat, rot, NOISE)
    return (torch.tensor(f) * e[:len(f)]).sum(), Pm


def complexity(img):
    gy = img[:, 1:, :-1] - img[:, :-1, :-1]
    gx = img[:, :-1, 1:] - img[:, :-1, :-1]
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6).sum((1, 2)) ** 2 / (img.sum((1, 2)) + 1e-3)


# ---------------- exact rules ----------------
def topo_of(ink):
    _, parts = scipy.ndimage.label(ink, structure=np.ones((3, 3)))
    bg, nb = scipy.ndimage.label(~ink)
    edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
    return parts, sum(1 for i in range(1, nb + 1) if i not in edge)


def exact_ok(P, M, part):
    """One glyph (see exact_batch)."""
    return exact_batch(P[None], M[None], part)[0]


def exact_batch(P, M, part):
    """Per glyph None or the broken rule: genus <= 2; the low-resolution system-font rendering shows the
    same topology (user: a low-res system font should suffice to show the symbol's topology): at
    TARGET_PX with the PEN_PX pen, thresholded at half coverage, the same parts and counters as at high
    resolution (32 px/em); at most MAX_CORNERS corners, no near-retrace; first consonants fill the zone
    (to one screen pixel at 16 px/em). All glyphs rendered in one batch."""
    with torch.no_grad():
        hi_img = render(P, M, part, 32, blur=False, fine=2).numpy() > .5
        lo_img = render(P, M, part, TARGET_PX, blur=False, fine=4).numpy() > .5
    h, w = S.snap(st, 16)["size"][part]
    out = []
    for g in range(len(P)):
        hi, lo = topo_of(hi_img[g]), topo_of(lo_img[g])
        if hi[1] > PL.MAX_GENUS:
            out.append("genus")
            continue
        if lo != hi:
            out.append("pixel topology")
            continue
        corners, why = 0, None
        for s_ in range(P.shape[1]):
            if not M[g, s_]:
                continue
            d = P[g, s_, 1:] - P[g, s_, :-1]
            if float(torch.sqrt((d ** 2).sum(-1)).sum()) < 1e-3:
                continue                                                  # a dot
            th = torch.atan2(d[:, 1], d[:, 0])
            t3 = F.avg_pool1d(_angle(th[1:] - th[:-1])[None, None], 3, 1, 1)[0, 0] * 3
            if float(t3.abs().max()) > math.radians(180 - PL.MIN_TURN_DEG):
                why = "writing"
                break
            sharp = (t3.abs() > math.radians(PL.CORNER_DEG)).numpy()
            corners += int(np.sum(sharp[1:] & ~sharp[:-1]) + sharp[0])
        if why or corners > PL.MAX_CORNERS:
            out.append("writing")
            continue
        if part == "onset":
            pts = P[g][M[g]].reshape(-1, 2)
            tx, ty = 1 / w, 1 / h
            if pts[:, 0].min() > tx or pts[:, 0].max() < 1 - tx or pts[:, 1].min() > ty or pts[:, 1].max() < 1 - ty:
                out.append("fill")
                continue
        out.append(None)
    return out


# ---------------- per slot ----------------
assign = json.load(open(os.path.join(OUT, "assignment.json"), encoding="utf8"))["slots"]


def slot_setup(part):
    syms = SYMBOLS[part]
    rates = stats["rates_per_block"][part]
    f = np.array([max(rates.get(s, 0.), RATE_FLOOR) for s in syms], dtype=np.float32)
    f /= f.sum()
    names = syms + [EMPTY]
    W = np.full((len(names), len(names)), FLOOR, dtype=np.float32)
    for k, v in stats["misreading_pct"][part].items():
        a, b = k.split(" ")
        if a in names and b in names:
            W[names.index(a), names.index(b)] = W[names.index(b), names.index(a)] = FLOOR + v
    np.fill_diagonal(W, 0)
    return names, f, W


def start_controls(letter, part):
    """Control points (2, N_CTRL, 2) and mask (2,) from the stroke alphabet's glyph."""
    g = assign[part]["glyphs"][letter]
    edges = g.get("edges") or []
    C = np.full((2, N_CTRL, 2), .5, dtype=np.float32)
    Mk = np.zeros(2, dtype=bool)
    if not edges:                                                         # a dot (or blank)
        shape = g.get("shape")
        C[0] = .5
        C[0, :, 0] += np.linspace(-.02, .02, N_CTRL)
        Mk[0] = True
        return C, Mk
    for s, e in enumerate(edges[:2]):
        C[s], Mk[s] = fit_controls(GL.POLY[e]), True
    return C, Mk


LIBRARY = sorted({tuple(map(tuple, np.round(fit_controls(GL.POLY[e]), 3))) for e in range(len(GL.POLY))
                  if len(GL.POLY[e]) > 1},
                 key=lambda c: float(np.linalg.norm(np.diff(np.array(c), axis=0), axis=1).sum()))


def points(U):
    return torch.einsum("nk,gskd->gsnd", BASIS, torch.sigmoid(U))


# A consonant's variants across positions (user): its medial and final forms come from its first-consonant
# strokes by ONE rule per position that only removes or collapses features (the rule set of
# assign_rules.py): "squash" = the same strokes in the smaller zone; "drop_stem" = the most stem-like stroke
# removed and the rest refilling the zone (Brahmic half forms; a one-stroke consonant keeps its stroke).
# So consonants are optimised JOINTLY: one set of strokes per consonant, every slot's errors, worst pairs and
# rules acting on it. Vowels are their own group.
RULES = {"medial": os.environ.get("STROKE_RULE_MEDIAL", "squash"),
         "final": os.environ.get("STROKE_RULE_FINAL", "drop_stem" if STRUCTURE == "brahmic" else "squash")}
GROUPS = (("vowel", ("vowel",)), ("consonant", ("onset", "medial", "final")))


def derive(P, M, rule):
    """Reduced form of first-consonant strokes for a position (see RULES)."""
    if rule == "squash":
        return P, M
    M2 = M.clone()
    with torch.no_grad():                                                 # which stroke is the stem
        ext = P.amax(2) - P.amin(2)                                       # (G, S, 2)
        stem = (ext[..., 1] - ext[..., 0]).masked_fill(~M, -9).argmax(1)
    two = M.sum(1) == 2
    M2[two, stem[two]] = False
    big = torch.where(M2[:, :, None, None], P, torch.full_like(P, float("nan")))
    lo = torch.nan_to_num(big, nan=9.).amin((1, 2), keepdim=True)
    hi = torch.nan_to_num(big, nan=-9.).amax((1, 2), keepdim=True)
    c, e = (lo + hi) / 2, torch.clamp(hi - lo, min=.25)
    return (.5 + (P - c) / e).clamp(0, 1), M2


result = {"structure": STRUCTURE, "steps": f"{OUTER} outer x {INNER} L-BFGS", "pen_em": PEN_EM,
          "eps": EPS, "eps_pair": EPS_PAIR, "target_px": TARGET_PX, "rules": RULES,
          "feature_noise": FEAT_NOISE, "glance_noise": GLANCE_NOISE, "slots": {}}
fields, t0 = {}, time.time()
near_idx = (torch.arange(N_SAMPLE)[:, None] - torch.arange(N_SAMPLE)[None, :]).abs() <= 4
same = (torch.eye(2, dtype=torch.bool)[:, None, :, None] & near_idx[None, :, None, :]).reshape(2 * N_SAMPLE, -1)
pen16 = PEN_EM * 16


class Slot:
    """One position: its letters, frequencies given filled, misreading weights, how often it is written
    (weight of its complexity in the writing effort), and its owner indices into the group's strokes."""
    def __init__(self, part, owners):
        self.part = part
        self.names, self.f, self.W = slot_setup(part)
        self.letters = self.names[:-1]
        self.idx = torch.tensor([owners.index(x) for x in self.letters])
        self.ft, self.Wt = torch.tensor(self.f), torch.tensor(self.W)
        self.weight = float(sum(stats["rates_per_block"][part].values()))
        self.rule = RULES.get(part, "squash") if part in RULES else None
        self.h16, self.w16 = S.snap(st, 16)["size"][part]
        self.tol = torch.tensor([1 / self.w16, 1 / self.h16])
        self.iu = torch.triu_indices(len(self.names), len(self.names), 1)
        self.load = torch.clamp(self.Wt / self.Wt[self.iu[0], self.iu[1]].mean(), .25, 4)[self.iu[0], self.iu[1]]
        self.c_ref = 1.

    def forms(self, P, M):
        Ps, Ms = P[self.idx], M[self.idx]
        return derive(Ps, Ms, self.rule) if self.rule else (Ps, Ms)

    def worst_pair(self, Pm):
        lp = torch.log(Pm[self.iu[0], self.iu[1]] + 1e-9) + torch.log(self.load)
        k = int(lp.argmax())
        return PAIR_TAU * torch.logsumexp(lp / PAIR_TAU, 0), (self.names[self.iu[0][k]], self.names[self.iu[1][k]])

    def reader_error(self, maps, noise):
        z = torch.zeros_like(maps[:1].reshape(1, -1))
        e, Pm = union_error(torch.cat([maps.reshape(len(maps), -1), z]),
                            torch.cat([turned(maps).reshape(len(maps), -1), z]), noise)
        return (self.ft * e[:len(self.f)]).sum(), Pm

    def terms(self, P, M):
        """Complexity, 6 constraints (mean error x 3 readers, worst pair x 3), violations per glyph."""
        Ps, Ms = self.forms(P, M)
        G = len(Ps)
        maps, gmaps = feature_maps(Ps, Ms, ((GRID, GRID_SIGMA), (GLANCE_GRID, GLANCE_SIGMA)))
        (fe, fP), (ge, gP) = self.reader_error(maps, FEAT_NOISE), self.reader_error(gmaps, GLANCE_NOISE)
        scr = render(Ps, Ms, self.part, TARGET_PX, blur=False)
        pe, pP = pixel_error(Ps, Ms, self.part, TARGET_PX, self.f, imgs=blur_eye(scr))
        pairs = [self.worst_pair(x) for x in (pP, fP, gP)]
        comp = (self.ft * complexity(scr)).sum() / self.c_ref
        d = Ps[:, :, 1:] - Ps[:, :, :-1] + SAFE
        th = torch.atan2(d[..., 1], d[..., 0])
        bend = ((_angle(th[:, :, 1:] - th[:, :, :-1]) ** 2) * Ms[:, :, None]).sum() / G
        cons = torch.cat([torch.log(torch.stack([pe, fe, ge]) + 1e-5) - math.log(EPS),
                          torch.stack([p for p, _ in pairs]) - math.log(EPS_PAIR)])
        X = torch.stack([Ps[..., 0] * self.w16, Ps[..., 1] * self.h16], -1)
        dx = X[:, :, 1:] - X[:, :, :-1] + SAFE
        tx = torch.atan2(dx[..., 1], dx[..., 0])
        tf = torch.cat([tx, tx[:, :, -1:]], 2).reshape(G, -1)
        D = torch.cdist(X.reshape(G, -1, 2), X.reshape(G, -1, 2))
        par = torch.cos(tf[:, :, None] - tf[:, None, :]) ** 2
        mm = (Ms[:, :, None].expand(-1, -1, N_SAMPLE).reshape(G, -1)).float()
        pair_ok = (~same)[None].float() * mm[:, :, None] * mm[:, None, :]
        viol = (torch.relu(2 * pen16 - D) ** 2 * par * pair_ok).sum((1, 2)) / (2 * N_SAMPLE)
        if self.part == "onset":                                          # reach all four zone edges
            big = torch.where(Ms[:, :, None, None], Ps, torch.full_like(Ps, .5)).reshape(G, -1, 2)
            lo = -.02 * torch.logsumexp(-big / .02, 1)
            hi = .02 * torch.logsumexp(big / .02, 1)
            viol = viol + (torch.relu(lo - self.tol) ** 2).sum(1) + (torch.relu((1 - self.tol) - hi) ** 2).sum(1)
        return comp + BEND_W * bend, cons, viol, (pe, fe, ge, [k for _, k in pairs])


# Greedy construction by frequency (user: the most frequent letters use 1 stroke, a second stroke only when
# one stroke cannot cleanly keep the letter distinct from the MORE frequent letters): letters in order of
# total use each take the simplest candidate (Pelli complexity) whose confusion with every more frequent
# letter already placed (and the blank) stays under EPS_PAIR x functional load, for all three readers,
# upright and turned, in every position the letter occupies (through its derived forms), and which passes
# the exact rules; single strokes first, then two-stroke shapes of the stroke vocabulary. A prefix-code-like
# construction: frequent letters get the simplest shapes. STROKE_START=alphabet starts from the old stroke
# alphabet instead.
START = os.environ.get("STROKE_START", "greedy")
CHUNK = 128


def candidate_tensors(ctrl_lists):
    U = np.full((len(ctrl_lists), 2, N_CTRL, 2), .5, dtype=np.float32)
    M = np.zeros((len(ctrl_lists), 2), dtype=bool)
    for i, cl in enumerate(ctrl_lists):
        for s_, c in enumerate(cl):
            U[i, s_], M[i, s_] = c, True
    return torch.logit(torch.tensor(U).clamp(.02, .98)), torch.tensor(M)


def two_stroke_candidates():
    out = []
    for shape in GL.shapes():
        if shape and shape[0] != "dot" and len(shape) == 2:
            out.append([np.round(fit_controls(GL.POLY[e]), 3) for e in shape])
    return out


def pair_conf(sl, Pc, Mc, letter, placed_P, placed_M, placed_letters):
    """(C,) worst load-scaled confusion of each candidate (as `letter` in slot sl) with the placed letters
    of that slot and the blank, over the three readers, upright and turned."""
    Pcs, Mcs = derive(Pc, Mc, sl.rule) if sl.rule else (Pc, Mc)
    li = sl.names.index(letter)
    comp_idx = [sl.names.index(x) for x in placed_letters] + [sl.names.index(EMPTY)]
    full_load = torch.clamp(sl.Wt / sl.Wt[sl.iu[0], sl.iu[1]].mean(), .25, 4)
    load = full_load[li, comp_idx]
    if len(placed_letters):
        Pps, Mps = derive(placed_P, placed_M, sl.rule) if sl.rule else (placed_P, placed_M)
    worst = torch.zeros(len(Pc))

    def conf(a, ar, b, br, noise):
        D = torch.cdist(a, b)
        return (torch.special.ndtr(-D / (2 * noise)) + torch.special.ndtr(-torch.cdist(ar, b) / (2 * noise))
                + torch.special.ndtr(-torch.cdist(a, br) / (2 * noise)))
    # pixel reader
    ic = render(Pcs, Mcs, sl.part, TARGET_PX)
    ip = render(Pps, Mps, sl.part, TARGET_PX) if len(placed_letters) else ic[:0]
    ip = torch.cat([ip, torch.zeros_like(ic[:1])])
    pc = conf(ic.reshape(len(ic), -1), ic.flip(1, 2).reshape(len(ic), -1),
              ip.reshape(len(ip), -1), ip.flip(1, 2).reshape(len(ip), -1), NOISE)
    worst = torch.maximum(worst, (pc * load).amax(1))
    # feature and glance readers
    mc = feature_maps(Pcs, Mcs, ((GRID, GRID_SIGMA), (GLANCE_GRID, GLANCE_SIGMA)))
    mp = feature_maps(Pps, Mps, ((GRID, GRID_SIGMA), (GLANCE_GRID, GLANCE_SIGMA))) if len(placed_letters) else None
    for k, noise in enumerate((FEAT_NOISE, GLANCE_NOISE)):
        a, ar = mc[k].reshape(len(Pc), -1), turned(mc[k]).reshape(len(Pc), -1)
        if mp is not None:
            b, br = mp[k].reshape(len(placed_letters), -1), turned(mp[k]).reshape(len(placed_letters), -1)
        else:
            b = br = a[:0]
        z = torch.zeros_like(a[:1])
        fc = conf(a, ar, torch.cat([b, z]), torch.cat([br, z]), noise)
        worst = torch.maximum(worst, (fc * load).amax(1))
    return worst


def greedy_starts(slots, owners, use, parts):
    """U, M for the owners by the greedy frequency construction; also a log per letter."""
    lib1 = [[np.array(c, dtype=np.float32)] for c in LIBRARY]
    lib2 = None
    U = torch.zeros(len(owners), 2, N_CTRL, 2)
    M = torch.zeros(len(owners), 2, dtype=torch.bool)
    placed, log = [], {}
    for i in np.argsort(-use):
        letter = owners[i]
        choice = None
        best_fallback = (float("inf"), None, None)
        for n_strokes in (1, 2):
            if n_strokes == 2 and lib2 is None:
                lib2 = two_stroke_candidates()
            lib = lib1 if n_strokes == 1 else lib2
            Uc_all, Mc_all = candidate_tensors(lib)
            confs, comps = [], []
            with torch.no_grad():
                for c0 in range(0, len(lib), CHUNK):
                    Uc, Mc = Uc_all[c0:c0 + CHUNK], Mc_all[c0:c0 + CHUNK]
                    Pc = points(Uc)
                    w = torch.zeros(len(Uc))
                    for sl in slots:
                        if letter not in sl.letters:
                            continue
                        pl = [j for j in placed if owners[j] in sl.letters]
                        w = torch.maximum(w, pair_conf(sl, Pc, Mc, letter, points(U[pl]) if pl else None,
                                                       M[pl] if pl else None, [owners[j] for j in pl]))
                    confs.append(w)
                    comps.append(complexity(render(Pc, Mc, parts[0], TARGET_PX, blur=False)))
            conf, comp = torch.cat(confs), torch.cat(comps)
            ok = (conf <= EPS_PAIR).nonzero().flatten()
            k = first_admissible(slots, letter, Uc_all, Mc_all, ok[torch.argsort(comp[ok])], parts)
            if k is not None:
                choice = (Uc_all[k], Mc_all[k], n_strokes, float(conf[k]), float(comp[k]))
                break
            k = first_admissible(slots, letter, Uc_all, Mc_all, torch.argsort(conf), parts)
            if k is not None and float(conf[k]) < best_fallback[0]:   # closest admissible, if none is distinct
                best_fallback = (float(conf[k]), Uc_all[k], Mc_all[k], n_strokes, float(comp[k]), "admissible")
            if best_fallback[1] is None:                                 # nothing admissible at all
                k = int(torch.argmin(conf))
                best_fallback = (float(conf[k]), Uc_all[k], Mc_all[k], n_strokes, float(comp[k]), "rules broken")
        if choice:
            U[i], M[i] = choice[0], choice[1]
            log[letter] = {"strokes": choice[2], "worst_confusion": round(choice[3], 5), "complexity": round(choice[4], 1)}
        else:
            U[i], M[i] = best_fallback[1], best_fallback[2]
            log[letter] = {"strokes": best_fallback[3], "worst_confusion": round(best_fallback[0], 5),
                           "complexity": round(best_fallback[4], 1),
                           "note": "(fallback: no candidate under EPS_PAIR against the more frequent letters; closest "
                                   + ("admissible)" if best_fallback[5] == "admissible" else "candidate, NO candidate passes the exact rules)")}
        placed.append(int(i))
        print(f"    {letter}: {log[letter]}", flush=True)
    return U, M, log


def first_admissible(slots, letter, Uc, Mc, order, parts):
    """First candidate in `order` that passes the exact rules as `letter` (checked in batches)."""
    order = order.tolist()
    for c0 in range(0, len(order), CHUNK):
        ks = order[c0:c0 + CHUNK]
        whys = group_exact_batch(slots, letter, points(Uc[ks]), Mc[ks], parts)
        for k, w_ in zip(ks, whys):
            if w_ is None:
                return k
    return None


def group_exact_batch(slots, letter, P, Mg, parts):
    out = exact_batch(P, Mg, parts[0])
    for sl in slots[1:]:
        if letter in sl.letters:
            Ps, Ms = derive(P, Mg, sl.rule) if sl.rule else (P, Mg)
            for j, w_ in enumerate(exact_batch(Ps, Ms, sl.part)):
                if out[j] is None and w_ not in (None, "fill"):
                    out[j] = f"{sl.part}:{w_}"
    return out


def group_exact(slots, letter, P, Mg, parts):
    """Exact rules of one candidate as `letter`: its first form, and its derived forms (fill excepted)."""
    why = exact_batch(P, Mg, parts[0])[0]
    if why:
        return why
    for sl in slots[1:]:
        if letter in sl.letters:
            Ps, Ms = derive(P, Mg, sl.rule) if sl.rule else (P, Mg)
            w_ = exact_batch(Ps, Ms, sl.part)[0]
            if w_ not in (None, "fill"):
                return f"{sl.part}:{w_}"
    return None


for group, parts in GROUPS:
    owners = SYMBOLS[parts[0]]
    slots = [Slot(p, owners) for p in parts]
    n_own = len(owners)
    # total use of each letter (frequency given filled x how often the slot is written): the order of the
    # greedy construction and of the simple-shapes-to-frequent-sounds reassignment
    use = np.zeros(n_own)
    for sl in slots:
        use[sl.idx.numpy()] += sl.weight * sl.f
    if START == "greedy":
        print(f"  greedy construction ({group}):", flush=True)
        U, M, greedy_log = greedy_starts(slots, owners, use, parts)
        U = U.clone()
    else:
        starts = [start_controls(x, parts[0]) for x in owners]
        U = torch.logit(torch.tensor(np.stack([c for c, _ in starts])).clamp(.02, .98))
        M = torch.tensor(np.stack([m for _, m in starts]))
        greedy_log = None
    with torch.no_grad():
        for sl in slots:
            Ps, Ms = sl.forms(points(U), M)
            sl.c_ref = float(complexity(render(Ps, Ms, sl.part, TARGET_PX, blur=False)).mean())

    def terms(U):
        P = points(U)
        obj, cons, viol, info = 0., [], torch.zeros(n_own), {}
        for sl in slots:
            o, c, v, inf = sl.terms(P, M)
            obj = obj + sl.weight * o
            cons.append(c)
            viol = viol.index_add(0, sl.idx, v)
            info[sl.part] = inf
        return obj / sum(sl.weight for sl in slots), torch.cat(cons), viol, info

    def exact_owners(P, Mg, owners_idx):
        """exact_group restricted to some owners (derived forms checked for those owners only)."""
        out = exact_batch(P, Mg, parts[0])
        for sl in slots[1:]:
            sel = [(k, j) for k, o in enumerate(owners_idx) for j, oo in enumerate(sl.idx.tolist()) if oo == o]
            if not sel:
                continue
            kk = torch.tensor([k for k, _ in sel])
            Ps, Ms = derive(P[kk], Mg[kk], sl.rule) if sl.rule else (P[kk], Mg[kk])
            whys = exact_batch(Ps, Ms, sl.part)
            for (k, _), w_ in zip(sel, whys):
                if out[k] is None and w_ not in (None, "fill"):
                    out[k] = f"{sl.part}:{w_}"
        return out

    reasons, reverted, evals, swaps, simplified = {}, 0, 0, 0, {"drop stroke": 0, "simpler shape": 0}
    good = U.detach().clone()
    all_idx = list(range(n_own))

    def simplify(merit):
        """Discrete simplification moves (see SIMPLIFY_EVERY). Returns a Counter-like dict of accepted moves."""
        acc = {"drop stroke": 0, "simpler shape": 0}
        cx = complexity(render(points(U), M, parts[0], TARGET_PX, blur=False))
        base = merit()
        for i in torch.argsort(cx, descending=True).tolist():
            moves = []
            if int(M[i].sum()) == 2:
                for s_ in range(2):
                    m2 = M[i].clone()
                    m2[s_] = False
                    moves.append(("drop stroke", U[i].clone(), m2))
            for c in LIBRARY[:LIB_TRY]:
                u2 = U[i].clone()
                u2[0] = torch.logit(torch.tensor(c, dtype=torch.float32).clamp(.02, .98))
                m2 = torch.tensor([True, False])
                moves.append(("simpler shape", u2, m2))
            for kind, u2, m2 in moves:
                old_u, old_m = U[i].clone(), M[i].clone()
                U[i], M[i] = u2, m2
                ok = exact_owners(points(U[i:i + 1]), M[i:i + 1], [i])[0] in (None, "fill")
                m_ = merit() if ok else float("inf")
                if m_ < base - 1e-4:
                    base = m_
                    good[i] = U[i]
                    acc[kind] += 1
                    break
                U[i], M[i] = old_u, old_m
        return acc
    for why in exact_owners(points(good), M, all_idx):
        if why:
            reasons["start:" + why] = reasons.get("start:" + why, 0) + 1
    with torch.no_grad():
        hist = [float(terms(U)[0])]
    lam, mu = torch.zeros(n_own), MU0
    lam_r = torch.zeros(6 * len(slots))
    U.requires_grad_(True)
    for outer in range(OUTER):
        opt = torch.optim.LBFGS([U], lr=1, max_iter=INNER, history_size=10, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            obj, c, g, _ = terms(U)
            loss = obj + (lam * g).sum() + mu / 2 * (g * g).sum() \
                + (torch.relu(lam_r + mu * c) ** 2 - lam_r ** 2).sum() / (2 * mu)
            loss.backward()
            closure.n += 1
            return loss
        closure.n = 0
        opt.step(closure)
        evals += closure.n
        with torch.no_grad():
            bad = ~torch.isfinite(U).reshape(n_own, -1).all(1)          # a diverged glyph returns to its last state
            U[bad] = good[bad]
            # fill and system-font topology must not be LOST; a start that lacks them is driven there by the
            # penalties instead of being frozen. Step halving, all glyphs batched.
            before = exact_owners(points(good), M, all_idx)
            step = U - good
            active = list(all_idx)
            for t in [1 / 2 ** k for k in range(BACKTRACK + 1)]:
                if not active:
                    break
                trial = good[active] + t * step[active]
                whys = exact_owners(points(trial), M[active], active)
                rest = []
                for j, (i, why) in enumerate(zip(active, whys)):
                    lenient = why is not None and why == before[i] and why.split(":")[-1] in ("fill", "pixel topology")
                    if why is None or lenient:
                        good[i] = trial[j]
                    else:
                        reasons[why] = reasons.get(why, 0) + 1
                        rest.append(i)
                active = rest
            reverted += len(active)
            U.copy_(good)

            # simple shapes to frequent sounds (user; Zipf's law of brevity, Han et al. 2022): reassign the
            # shapes among the letters, the full sort by total use first, then single swaps of out-of-order
            # neighbours; accepted only if the constrained merit improves, so shapes needed for
            # distinctness stay where they are needed
            def merit():
                o, c_, g_, _ = terms(U)
                return float(o + (lam * g_).sum() + mu / 2 * (g_ * g_).sum()
                             + (torch.relu(lam_r + mu * c_) ** 2 - lam_r ** 2).sum() / (2 * mu))

            def permute(perm):
                U.copy_(U[perm].clone())
                M.copy_(M[perm].clone())
                good.copy_(good[perm].clone())
            cx = complexity(render(points(U), M, parts[0], TARGET_PX, blur=False))
            order_f = np.argsort(-use)
            target = torch.empty(n_own, dtype=torch.long)
            target[torch.tensor(order_f.copy())] = torch.argsort(cx)
            base = merit()
            permute(target)
            m_sorted = merit()
            if m_sorted < base - 1e-6:
                swaps += 1
                base = m_sorted
            else:
                permute(torch.argsort(target))
                cx = complexity(render(points(U), M, parts[0], TARGET_PX, blur=False))
                for r in range(n_own - 1):
                    a_, b_ = int(order_f[r]), int(order_f[r + 1])
                    if cx[a_] <= cx[b_]:
                        continue
                    perm = torch.arange(n_own)
                    perm[a_], perm[b_] = b_, a_
                    permute(perm)
                    m_ = merit()
                    if m_ < base - 1e-6:
                        swaps += 1
                        base = m_
                        cx[a_], cx[b_] = cx[b_].clone(), cx[a_].clone()
                    else:
                        permute(perm)
            if outer % SIMPLIFY_EVERY == 0 or outer == OUTER - 1:
                for k_, v_ in simplify(merit).items():
                    simplified[k_] += v_
            obj, c, g, _ = terms(U)
            lam = lam + mu * g
            lam_r = torch.relu(lam_r + mu * c)
            mu *= MU_GROWTH
            hist.append(float(obj))
    with torch.no_grad():
        P = points(U.detach())
        obj_end, cons, viol, info = terms(U.detach())
        broken = exact_owners(P, M, all_idx)
    rank = lambda v: np.argsort(np.argsort(v))
    for k, sl in enumerate(slots):
        Ps, Ms = sl.forms(P, M)
        with torch.no_grad():
            cx_end = complexity(render(Ps, Ms, sl.part, TARGET_PX, blur=False)).numpy()
            pe16 = float(pixel_error(Ps, Ms, sl.part, 16, sl.f)[0])
        pe_t, fe, ge, worst = info[sl.part]
        cs = cons[6 * k: 6 * k + 6]
        spearman = float(np.corrcoef(rank(sl.f), rank(-cx_end))[0, 1]) if len(sl.f) > 2 else None
        fields[sl.part] = (sl.letters, sl.f, Ps, Ms)
        result["slots"][sl.part] = {
            "group": group, "rule": sl.rule or "own strokes", "feature_error": float(fe), "glance_error": float(ge),
            "pixel_error_at_target": float(pe_t), "error_at_16px": pe16,
            "constraints": dict(zip(("pixel", "feature", "glance", "pixel pair", "feature pair", "glance pair"),
                                    [round(v, 3) for v in cs.tolist()])),
            "worst_pairs": dict(zip(("pixel", "feature", "glance"), ["/".join(p) for p in worst])),
            "frequency_simplicity_spearman": spearman,
            "complexity_by_letter": {x: round(float(cx_end[i]), 1) for i, x in enumerate(sl.letters)}}
        print(f"{sl.part:6} [{sl.rule or 'own'}] error at {TARGET_PX} px/em: pixel {float(pe_t):.4f} feature {float(fe):.4f} "
              f"glance {float(ge):.4f}  constraints {[round(v, 2) for v in cs.tolist()]}  worst {['/'.join(p) for p in worst]}  "
              f"freq~simple {spearman if spearman is None else round(spearman, 2)}", flush=True)
    result["slots"][parts[0]].update({
        "objective_start": hist[0], "objective_end": hist[-1], "reverted": reverted, "shape_swaps": swaps,
        "simplification_moves": simplified, "start": START, "greedy_construction": greedy_log,
        "rejected_by_reason": reasons, "objective_evaluations": evals,
        "violation": {x: round(float(viol[i]), 4) for i, x in enumerate(owners) if viol[i] > 1e-3},
        "rules_broken_at_end": {x: r for x, r in zip(owners, broken) if r},
        "controls": {x: torch.sigmoid(U[i]).detach()[M[i]].tolist() for i, x in enumerate(owners)}})
    print(f"  group {group}: objective {hist[0]:.3f} -> {hist[-1]:.3f}  reverted {reverted}  swaps {swaps}  "
          f"simplified {simplified}  evaluations {evals}  {time.time() - t0:.0f}s  {reasons}", flush=True)

# ---------------- goal metric ----------------
with torch.no_grad():
    curve = {px: {part: float(pixel_error(P, M, part, px, f)[0]) for part, (_, f, P, M) in fields.items()} for px in SIZES}
ok = [px for px in SIZES if max(curve[px].values()) <= TARGET]
passage, parses = S.passage_text(), B.load_parses()
px2 = {px: S.passage_pixels(st, px, passage, parses)[0] for px in SIZES}
comfortable = min(ok, key=lambda px: px2[px]) if ok else None
latin_ref = {}
with torch.no_grad():
    for name, (grid, sigma, noise) in {"feature": (GRID, GRID_SIGMA, FEAT_NOISE),
                                       "glance": (GLANCE_GRID, GLANCE_SIGMA, GLANCE_NOISE)}.items():
        e, _ = union_error(features(lat_P, lat_M, grid, sigma), features(1 - lat_P, lat_M, grid, sigma), noise)
        latin_ref[name] = float(e.mean())
result.update({"error_by_size": {str(k): {p: round(v, 4) for p, v in e.items()} for k, e in curve.items()},
               "comfortable_px_per_em": comfortable, "passage_px2_by_size": {str(k): v for k, v in px2.items()},
               "latin_reference_error": latin_ref,
               "passage": {"ours_px2_at_comfortable": px2[comfortable] if comfortable else None}})
NAME = f"stroke_{STRUCTURE}" + (f"_eps{EPS:g}" if "STROKE_EPS" in os.environ else "")
with open(os.path.join(OUT, f"{NAME}.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1, default=float)
print("pixel error by size (worst slot):", {px: round(max(e.values()), 4) for px, e in curve.items()})
print(f"comfortable size: {comfortable} px/em{'' if comfortable else ' (fallback: target not reached in range)'}; "
      f"passage pixels {result['passage']['ours_px2_at_comfortable']}")

# ---------------- key: screen pixels at the comfortable size and the strokes large ----------------
show = comfortable or 16
Pz, BIG = 8, 90
font = ImageFont.load_default(size=14)
cols = max(len(l) for l, *_ in fields.values())
rowh = {p: max(BIG, S.snap(st, show)["size"][p][0] * Pz) + BIG + 40 for p in fields}
sheet = Image.new("RGB", (100 + cols * max(BIG, 12 * Pz), sum(rowh.values()) + 20), (252, 250, 245))
d = ImageDraw.Draw(sheet)
y = 10
for part, (letters, f, P, M) in fields.items():
    d.text((8, y + 10), part, fill=(20, 20, 20), font=font)
    with torch.no_grad():
        scr = render(P, M, part, show, blur=False).numpy()
    h, w = scr.shape[1:]
    hz, wz = S.snap(st, 100)["size"][part]
    for c, x in enumerate(letters):
        X = 100 + c * max(BIG, 12 * Pz)
        for py in range(h):
            for px_ in range(w):
                v = int(252 - 232 * float(np.nan_to_num(scr[c, py, px_])))
                d.rectangle([X + px_ * Pz, y + py * Pz, X + px_ * Pz + Pz - 1, y + py * Pz + Pz - 1], fill=(v, v, v))
        Y0 = y + max(BIG, h * Pz) + 8
        sc = BIG * .8 / max(hz, wz)
        for s in range(2):
            if M[c, s]:
                pts = [(X + float(p[0]) * wz * sc, Y0 + float(p[1]) * hz * sc) for p in P[c, s]]
                d.line(pts, fill=(20, 20, 20), width=max(2, int(PEN_EM * 100 * sc)), joint="curve")
        d.text((X, Y0 + BIG - 4), x, fill=(150, 40, 40), font=font)
    y += rowh[part]
sheet.save(os.path.join(OUT, f"{NAME}_key.png"))
print("wrote", os.path.join(OUT, f"{NAME}.json"), "and the key")
