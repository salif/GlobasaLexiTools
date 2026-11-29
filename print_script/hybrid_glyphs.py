# Hybrid SDF + pixel glyphs (user: use the SDF and pixels together; the SDF offers the topology, the
# pixels try to have distinct shapes; the pixels may be lower resolution than the coupled SDF). Goal (user):
# fit a Globasa passage in the fewest pixels while it stays comfortable to read and words are quickly
# recognised.
#   SDF: each glyph a signed distance field at SDF_PX_PER_EM (finer than the screen), started from the
#        pixel font (out/pixel_glyphs.json), layout = the Hangul-like square block.
#   Pixels: the screen image at SCREEN_PX px/em, area-averaged from the field (lower resolution).
#   Objective (differentiable): identification error of the screen-pixel ideal observer (script_sizes.py:
#        eye blur, calibrated pixel noise; template distances upright and 180-degree rotated, misreading-
#        weighted) + frequency-weighted complexity.
#   Topology from the SDF: after every step, a glyph whose sign pattern changes its number of parts or
#        counters, needs more than 2 strokes, breaks the writing rules (pixel_lib: corners, near-retrace)
#        on its skeleton, exceeds the calibrated stroke thickness, or (onset) stops filling its zone,
#        reverts that step.
# Then the goal metric: our script's smallest comfortable size (smallest px/em at which every slot's
# frequency-weighted identification error is <= Latin lowercase's 1% at 16 px/em) and the pixels a Doxo
# passage needs at that size, against the same passage in Latin letters at Latin's comfortable size.
# Structure (user: the pixel and SDF approach commits to an underlying structure, of blocks or baselines):
# PRINT_SCRIPT_STRUCTURE=block|baseline (structures.py). Guide lines are snapped to whole pixels at every
# size first; zones, advances and pitch come from the snapped lines, so all glyphs share pixel rows/columns.
# Objective, revised after the first run (the misreading weights let the low-cost r/l/y/w mark lose its
# distinctness): the frequency-weighted identification error itself (the goal metric) averaged over
# OPT_SIZES, plus the misreading-weighted term and complexity.
# Writes out/hybrid_<structure>.json and out/hybrid_<structure>_key.png.
import json
import math
import os
import re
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
from problem import *       # settings, stats, meta (problem.py)

SDF_PX_PER_EM = 32
SCREEN_PX = 16                 # screen px/em while optimising
FINE = 4                       # sub-pixels per screen pixel for area-averaged coverage
EPS = .3                       # coverage softness in SDF pixels
STEPS = int(os.environ.get("HYBRID_STEPS", 300))
LR = .08
COMPLEXITY_W = .2              # weight of complexity against the identification-error term
PARTS = ("onset", "medial", "vowel", "final")
SIZES = range(6, 29)
OPT_SIZES = (12, 14, 16, 18)   # sizes whose identification error is optimised (around the comfortable size)
IDENT_W = 1.
STRUCTURE = os.environ.get("PRINT_SCRIPT_STRUCTURE", "block")
st = S.load(STRUCTURE)
FILL_TOL = SDF_PX_PER_EM // SCREEN_PX          # zone fill checked to one screen pixel
REJECT = {}

pix = json.load(open(os.path.join(OUT, "pixel_glyphs.json"), encoding="utf8"))
# the pixel font's own structure (its zones at 16 px/em): starts are taken from it directly only when the
# structure matches; otherwise resampled into the new zones (fallback, see start_field)
PIX_MATCH = {p: tuple(v) for p, v in pix["layout_zones"].items()} == st["zones_em"]
sizes = json.load(open(os.path.join(OUT, "script_sizes.json"), encoding="utf8"))
NOISE, EYE = sizes["noise_sd"], sizes["eye_sigma_px"]
cal = json.load(open(os.path.join(OUT, "sdf_calibration.json"), encoding="utf8"))["calibration"]
HALF_STROKE_PX = max(v[2] for v in cal["depth_px_by_script"].values())    # screen px at 16 px/em
torch.set_grad_enabled(True)


def zone_size(part, px_per_em):
    return S.snap(st, px_per_em)["size"][part]


def eye_kernel():
    r = 3
    ax = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * EYE ** 2))
    return (k / k.sum())[None, None]


KERNEL = eye_kernel()


def screen_images(phi, part, px):
    """(n, H, W) SDFs -> eye-blurred screen images at px px/em (area-averaged coverage, padded)."""
    h, w = zone_size(part, px)
    fine = F.interpolate(phi[:, None], size=(h * FINE, w * FINE), mode="bilinear", align_corners=False)
    cov = torch.sigmoid(-fine / EPS)
    scr = F.avg_pool2d(cov, FINE)                                   # (n, 1, h, w) screen pixels
    scr = F.pad(scr, (3, 3, 3, 3))
    return F.conv2d(scr, KERNEL, padding=3)[:, 0]


def errors(imgs, W, f):
    """(misreading-weighted ideal-observer error term, per-letter identification error)."""
    n = len(imgs)
    flat = imgs.reshape(n, -1)
    rot = torch.flip(imgs, (1, 2)).reshape(n, -1)
    D = torch.cdist(flat, flat) + 1e-6
    R = torch.cdist(rot, flat) + 1e-6
    P = torch.special.ndtr(-D / (2 * NOISE)) + torch.special.ndtr(-R / (2 * NOISE)) \
        + torch.special.ndtr(-R.T / (2 * NOISE))
    P = P * (1 - torch.eye(n))
    weighted = (torch.tensor(W) * P).sum() / 2
    per_letter = torch.clamp(torch.special.ndtr(-D / (2 * NOISE)) * (1 - torch.eye(n)), max=1).sum(1)
    return weighted, per_letter[:len(f)]


def complexity(imgs):
    gy = imgs[:, 1:, :-1] - imgs[:, :-1, :-1]
    gx = imgs[:, :-1, 1:] - imgs[:, :-1, :-1]
    tv = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6).sum((1, 2))
    return tv ** 2 / (imgs.sum((1, 2)) + 1e-3)


def zhang_suen(img):
    img = img.copy().astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            rm = []
            for y, x in zip(*np.nonzero(img)):
                n = [p[y, x + 1], p[y, x + 2], p[y + 1, x + 2], p[y + 2, x + 2], p[y + 2, x + 1], p[y + 2, x],
                     p[y + 1, x], p[y, x]]
                b = sum(n)
                a = sum(n[i] == 0 and n[(i + 1) % 8] == 1 for i in range(8))
                if 2 <= b <= 6 and a == 1:
                    if step == 0 and n[0] * n[2] * n[4] == 0 and n[2] * n[4] * n[6] == 0:
                        rm.append((y, x))
                    if step == 1 and n[0] * n[2] * n[6] == 0 and n[0] * n[4] * n[6] == 0:
                        rm.append((y, x))
            for y, x in rm:
                img[y, x] = 0
            changed |= bool(rm)
    return img


def topology(ink):
    _, parts = scipy.ndimage.label(ink, structure=np.ones((3, 3)))
    bg, nb = scipy.ndimage.label(~ink)
    edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
    return parts, sum(1 for i in range(1, nb + 1) if i not in edge)


def reject(why):
    REJECT[why] = REJECT.get(why, 0) + 1
    return False


def admissible(phi_i, part, start_topology):
    """Topology and writing rules on the SDF's sign pattern (the SDF offers the topology)."""
    ink = phi_i < 0
    if not ink.any() or topology(ink) != start_topology:
        return reject("topology")
    depth_screen = float(-phi_i.min()) * SCREEN_PX / SDF_PX_PER_EM          # SDF px -> screen px
    if depth_screen > HALF_STROKE_PX:
        return reject("thickness")
    sk = zhang_suen(ink)
    adj = PL.pixel_graph(sk)
    left, strokes = set(adj), 0
    while left:
        start = left.pop()
        comp, todo = {start}, [start]
        while todo:
            p = todo.pop()
            for q in adj[p] - comp:
                comp.add(q)
                todo.append(q)
        left -= comp
        strokes += max(1, sum(len(adj[p]) % 2 for p in comp) // 2)
    if strokes > 2:
        return reject("strokes")
    corners, sharpest, _ = PL.path_geometry(sk)
    if corners > PL.MAX_CORNERS + 2 or sharpest < PL.MIN_TURN_DEG:   # +2: the finer grid traces more turns
        return reject("writing")
    if part == "onset":
        ys, xs = np.nonzero(ink)
        h, w = ink.shape
        if ys.min() > FILL_TOL or ys.max() < h - 1 - FILL_TOL or xs.min() > FILL_TOL or xs.max() < w - 1 - FILL_TOL:
            return reject("fill")
    return True


def slot_setup(part):
    syms = SYMBOLS[part]
    rates = stats["rates_per_block"][part]
    f = np.array([max(rates.get(s, 0.), RATE_FLOOR) for s in syms], dtype=np.float32)
    f /= f.sum()
    names = syms + [EMPTY]
    n = len(names)
    W = np.full((n, n), FLOOR, dtype=np.float32)
    for k, v in stats["misreading_pct"][part].items():
        a, b = k.split(" ")
        if a in names and b in names:
            W[names.index(a), names.index(b)] = W[names.index(b), names.index(a)] = FLOOR + v
    np.fill_diagonal(W, 0)
    return names, f, W


def start_field(grid, part):
    """Pixel-font glyph (16 px/em) -> SDF at SDF_PX_PER_EM (upsampled sign pattern, distance transform)."""
    h, w = zone_size(part, SDF_PX_PER_EM)
    if not PIX_MATCH:
        # (fallback: no pixel font was run for this structure) the block pixel font's glyph, turned 90
        # degrees when the zone's orientation differs, resampled, thinned to its skeleton and redrawn one
        # screen pixel wide, so strokes keep their topology and weight instead of stretching
        if (grid.shape[0] > grid.shape[1]) != (h > w) and grid.shape[0] != grid.shape[1]:
            grid = np.rot90(grid)
        up = np.array(Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 127
        up = scipy.ndimage.binary_dilation(zhang_suen(up).astype(bool), np.ones((FILL_TOL, FILL_TOL)))
    else:
        up = np.array(Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 127
    return (scipy.ndimage.distance_transform_edt(~up) - scipy.ndimage.distance_transform_edt(up)).astype(np.float32)


result, fields = {"sdf_px_per_em": SDF_PX_PER_EM, "screen_px_per_em": SCREEN_PX, "steps": STEPS, "slots": {}}, {}
t0 = time.time()
for part in PARTS:
    names, f, W = slot_setup(part)
    grids = [np.array(pix["slots"][part]["glyphs"][x], dtype=np.uint8) for x in names[:-1]]
    phi = torch.tensor(np.stack([start_field(g, part) for g in grids]))
    starts = [topology(phi[i].numpy() < 0) for i in range(len(grids))]
    empty = torch.full((1,) + phi.shape[1:], 5.)                     # the empty symbol: no ink
    phi.requires_grad_(True)
    opt = torch.optim.Adam([phi], lr=LR)
    with torch.no_grad():
        c_ref = float(complexity(screen_images(torch.cat([phi, empty]), part, SCREEN_PX))[:len(f)].mean())
    hist, reverted = [], 0
    for step in range(STEPS):
        opt.zero_grad()
        imgs = screen_images(torch.cat([phi, empty]), part, SCREEN_PX)
        err, _ = errors(imgs, W, f)
        comp = (torch.tensor(f) * complexity(imgs)[:len(f)]).sum() / c_ref
        ident = sum((torch.tensor(f) * errors(screen_images(torch.cat([phi, empty]), part, px), W, f)[1]).sum()
                    for px in OPT_SIZES) / len(OPT_SIZES)
        loss = IDENT_W * ident + CONFUSION * err + COMPLEXITY_W * comp
        loss.backward()
        before = phi.detach().clone()
        opt.step()
        with torch.no_grad():                                         # project back to admissible topology
            for i in range(len(grids)):
                if not admissible(phi[i].numpy(), part, starts[i]):
                    phi[i] = before[i]
                    reverted += 1
        hist.append(float(loss.detach()))
    fields[part] = (names, f, W, phi.detach())
    print(f"  rejected steps by reason: {REJECT}", flush=True)
    REJECT.clear()
    with torch.no_grad():
        imgs = screen_images(torch.cat([phi.detach(), empty]), part, SCREEN_PX)
        _, per_letter = errors(imgs, W, f)
    result["slots"][part] = {"loss_start": hist[0], "loss_end": hist[-1], "reverted_glyph_steps": reverted,
                             "reverted_by_reason": dict(REJECT), "start": "pixel font" if PIX_MATCH else
                             "(fallback: block pixel font resampled into this structure's zones)",
                             "error_at_16px": float((torch.tensor(f) * per_letter).sum())}
    print(f"{part:6} loss {hist[0]:.3f} -> {hist[-1]:.3f}  error at {SCREEN_PX} px/em "
          f"{result['slots'][part]['error_at_16px']:.4f}  reverted steps {reverted}  {time.time() - t0:.0f}s", flush=True)

# ---- the goal metric: smallest comfortable size and pixels per passage ----
with torch.no_grad():
    curve = {}
    for px in SIZES:
        errs = {}
        for part, (names, f, W, phi) in fields.items():
            empty = torch.full((1,) + phi.shape[1:], 5.)
            _, per_letter = errors(screen_images(torch.cat([phi, empty]), part, px), W, f)
            errs[part] = float((torch.tensor(f) * per_letter).sum())
        curve[px] = errs
# smallest comfortable size, and the passage's pixels in the snapped structure (a size meeting the
# target with the fewest passage pixels; snapping makes pixels per size step uneven)
ok = [px for px in SIZES if max(curve[px].values()) <= .01]
passage, parses = S.passage_text(), B.load_parses()
px2 = {px: S.passage_pixels(st, px, passage, parses)[0] for px in SIZES}
comfortable = min(ok, key=lambda px: px2[px]) if ok else None
result["structure"] = {"kind": STRUCTURE, "zones_em": st["zones_em"], "pitch": st["pitch"],
                       "zones_px_at_comfortable": S.snap(st, comfortable)["size"] if comfortable else None}
result["error_by_size"] = {str(k): {p: round(v, 4) for p, v in e.items()} for k, e in curve.items()}
result["comfortable_px_per_em"] = comfortable
result["passage_px2_by_size"] = {str(k): v for k, v in px2.items()}
latin_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16 * 8)
latin_width_px = latin_font.getlength(passage) / 8                    # at 16 px/em
result["passage"] = {"chars": len(passage), "latin_px2_at_16": latin_width_px * round(1.35 * 16),
                     "ours_px2_at_comfortable": px2[comfortable] if comfortable else None}
with open(os.path.join(OUT, f"hybrid_{STRUCTURE}.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1, default=float)
print("error by size (worst slot):", {px: round(max(e.values()), 4) for px, e in curve.items()})
print(f"comfortable size: {comfortable} px/em; passage pixels: ours {result['passage']['ours_px2_at_comfortable']}, "
      f"Latin at 16 px/em {result['passage']['latin_px2_at_16']:.0f}")

# ---- key: screen pixels at the comfortable size (magnified) and the SDF rendered large ----
from sdf_lib import render_sdf
show = comfortable or SCREEN_PX
P = 8
font = ImageFont.load_default(size=14)
rows = list(fields.items())
cols = max(len(n) - 1 for n, *_ in fields.values())
sheet = Image.new("RGB", (100 + cols * 14 * P, len(rows) * 30 * P // 2 + 20), (252, 250, 245))
d = ImageDraw.Draw(sheet)
y = 10
for part, (names, f, W, phi) in rows:
    d.text((8, y + 3 * P), part, fill=(20, 20, 20), font=font)
    with torch.no_grad():
        h, w = zone_size(part, show)
        fine = F.interpolate(phi[:, None], size=(h * FINE, w * FINE), mode="bilinear", align_corners=False)
        scr = F.avg_pool2d(torch.sigmoid(-fine / EPS), FINE)[:, 0].numpy()
    for c, x in enumerate(names[:-1]):
        X = 100 + c * 14 * P
        for py in range(h):
            for px_ in range(w):
                v = int(252 - 232 * scr[c, py, px_])
                d.rectangle([X + px_ * P, y + py * P, X + px_ * P + P - 1, y + py * P + P - 1], fill=(v, v, v))
        big = render_sdf(phi[c].numpy(), 3)
        tile = Image.fromarray((np.array([252, 250, 245]) * (1 - big[..., None]) + 20 * big[..., None]).astype(np.uint8), "RGB")
        sheet.paste(tile, (X, y + (h + 1) * P))
        d.text((X, y + (h + 1) * P + tile.height + 2), x, fill=(150, 40, 40), font=font)
    y += max(30 * P // 2, (h + 1) * P + tile.height + 22)
sheet.save(os.path.join(OUT, f"hybrid_{STRUCTURE}_key.png"))
print("wrote", os.path.join(OUT, f"hybrid_{STRUCTURE}.json"), "and the key")
