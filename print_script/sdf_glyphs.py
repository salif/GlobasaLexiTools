# SDF glyphs with dual contouring (plan M6 2b; user: SDFs with dual contouring as an option; float
# pixels allow gradient methods like Muon). Continues from the binary pixel font (out/pixel_glyphs.json).
# Each glyph is a signed distance field phi on its zone's pixel grid (16 px/em; negative = ink),
# initialised from the pixel glyph's distance transform. The observer sees coverage sigmoid(-phi/EPS),
# phi upsampled bilinearly into the 48 px em canvas, so the whole objective is differentiable:
#   sum f x smooth perimetric complexity (total variation^2 / ink) / C0 + CONFUSION x sum W x Q
#   + EIKONAL x mean (|grad phi| - 1)^2 + STRICT_W x hinge^2 on strict pairs closer than STRICT_TAU x tau
#   + THICK x mean relu(-phi - HALF_STROKE)^2 (strokes stay strokes; without it they became blobs).
# Optimisers compared from the same start and iteration budget: Adam, L-BFGS, and Muon (momentum +
# Newton-Schulz orthogonalised update per glyph grid; Jordan et al. 2024; motivated by weight matrices,
# so its benefit here is an open question, the reason it is tested).
# Constraints on the final sign pattern (phi < 0): connected, counters >= 2 px, onset fills its zone,
# at most 2 strokes (Zhang-Suen thinning, then odd-degree pixels / 2).
# Print form: 2-D dual contouring (Ju et al. 2002): Hermite data (edge crossings of phi and normals from
# its gradient), one QEF vertex per cell (keeps sharp corners), the shape as the union of dual quads;
# scored by the same observer.
# Writes out/sdf_glyphs.json and out/sdf_key.png.
import json
import math
import os
import sys
import time

import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyph_lib as GL
from problem import *       # settings, stats, meta (problem.py)

PX_PER_EM = 16
EPS = .35                     # coverage softness, in glyph pixels
EIKONAL = .5
STRICT_W = 5.
# strokes, not blobs (first run 2026-11-29: perimeter^2 / ink is lowest for filled blobs, so the
# glyphs inflated into ink blobs): inside the ink phi may not go deeper than half a stroke
# calibrated on real scripts (calibrate_sdf.py; user: SDF fonts of Latin, Kana... must obey the
# constraints): the largest per-script 95th percentile of half the thickest stroke (DejaVu Latin 1.62 px
# in the 7x11 onset zone); a filled blob there is ~3.5 px deep, so blobs stay excluded
_cal = json.load(open(os.path.join(OUT, "sdf_calibration.json"), encoding="utf8"))["calibration"]
HALF_STROKE = max(v[2] for v in _cal["depth_px_by_script"].values())
MAX_PARTS = _cal["MAX_PARTS"]
THICK = 20.
ITERS = int(os.environ.get("SDF_ITERS", 300))
OPTIMISERS = ("adam", "lbfgs", "muon")
PARTS = ("onset", "medial", "vowel", "final")
CANVAS = GL.PARAMS["px"]
UP = CANVAS // PX_PER_EM      # canvas pixels per glyph pixel (3)

pix = json.load(open(os.path.join(OUT, "pixel_glyphs.json"), encoding="utf8"))
layout = pix["layout_zones"]
gutter = json.load(open(os.path.join(OUT, "layouts.json"), encoding="utf8"))["settings"]["GUTTER"]
bank = GL.gabor_bank()
SCALE = torch.tensor(meta["band_scale"]["onset"])[None, :, None]
TAU = TAU_FACTOR * meta["tau10"]["onset"]
C0 = float(np.mean(meta["complexity"]["onset"][1:]))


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
    return names, f, W, W >= STRICT_PCT


def sdf_from_pixels(g):
    ink = g.astype(bool)
    return (scipy.ndimage.distance_transform_edt(~ink) - scipy.ndimage.distance_transform_edt(ink)).astype(np.float32)


def coverage(phi):
    """(n, h, w) SDFs -> (n, 48, 48) coverage images, zone centred in the em canvas."""
    n, h, w = phi.shape
    up = F.interpolate(phi[:, None], scale_factor=UP, mode="bilinear", align_corners=False)[:, 0]
    cov = torch.sigmoid(-up / (EPS * UP))
    out = torch.zeros((n, CANVAS, CANVAS))
    y0, x0 = (CANVAS - h * UP) // 2, (CANVAS - w * UP) // 2
    out[:, y0:y0 + h * UP, x0:x0 + w * UP] = cov
    return out


def features(imgs):
    bands = len(GL.PARAMS["cycles_per_block"])
    up = (GL.features(imgs, bank).reshape(len(imgs), bands, -1) / SCALE).reshape(len(imgs), -1)
    rot = (GL.features(torch.flip(imgs, (1, 2)), bank).reshape(len(imgs), bands, -1) / SCALE).reshape(len(imgs), -1)
    return up, rot


def loss_terms(phi, f, W, strict, empty_index):
    """Differentiable objective; the empty symbol's field is fixed outside (all positive)."""
    imgs = coverage(phi)
    imgs = torch.cat([imgs[:empty_index], torch.zeros_like(imgs[:1]), imgs[empty_index + 1:]])
    up, rot = features(imgs)
    D = torch.cdist(up, up) + 1e-6
    R = torch.cdist(rot, up) + 1e-6
    Q = torch.exp(-D ** 2 / (2 * TAU ** 2)) + torch.exp(-R ** 2 / (2 * TAU ** 2)) + torch.exp(-R.T ** 2 / (2 * TAU ** 2))
    Q = Q * (1 - torch.eye(len(Q)))
    Wt = torch.tensor(W)
    conf = (Wt * Q).sum() / 2
    gy = imgs[:, 1:, :-1] - imgs[:, :-1, :-1]
    gx = imgs[:, :-1, 1:] - imgs[:, :-1, :-1]
    tv = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6).sum((1, 2))
    ink = imgs.sum((1, 2)) + 1e-3
    comp = (torch.tensor(f) * (tv[:len(f)] ** 2 / ink[:len(f)]) / C0).sum()
    py, px = phi[:, 1:, :] - phi[:, :-1, :], phi[:, :, 1:] - phi[:, :, :-1]
    eik = ((torch.sqrt(py[:, :, :-1] ** 2 + px[:, :-1, :] ** 2 + 1e-6) - 1) ** 2).mean()
    Rmin = torch.minimum(R, R.T)
    close = torch.minimum(D, Rmin)
    hinge = torch.relu(STRICT_TAU * TAU - close) * torch.tensor(strict, dtype=torch.float32)
    thick = (torch.relu(-phi - HALF_STROKE) ** 2).mean()
    return comp + CONFUSION * conf + EIKONAL * eik + STRICT_W * (hinge ** 2).sum() / 2 + THICK * thick, \
        (comp, conf, eik)


def newton_schulz(G, steps=5):
    """Approximate orthogonalisation of a matrix update (Muon's quintic iteration, Jordan et al. 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    transpose = X.shape[0] > X.shape[1]
    if transpose:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transpose else X


def optimise(phi0, f, W, strict, empty_index, method):
    phi = phi0.clone().requires_grad_(True)
    history = []
    with torch.enable_grad():
        if method == "adam":
            opt = torch.optim.Adam([phi], lr=.05)
            for _ in range(ITERS):
                opt.zero_grad()
                loss, _ = loss_terms(phi, f, W, strict, empty_index)
                loss.backward()
                opt.step()
                history.append(float(loss.detach()))
        elif method == "lbfgs":
            opt = torch.optim.LBFGS([phi], lr=.5, max_iter=1, history_size=10, line_search_fn="strong_wolfe")
            def closure():
                opt.zero_grad()
                loss, _ = loss_terms(phi, f, W, strict, empty_index)
                loss.backward()
                return loss
            for _ in range(ITERS):
                history.append(float(opt.step(closure)))
        else:                                                    # muon
            buf = torch.zeros_like(phi)
            lr, beta = .05, .9
            for _ in range(ITERS):
                if phi.grad is not None:
                    phi.grad = None
                loss, _ = loss_terms(phi, f, W, strict, empty_index)
                loss.backward()
                with torch.no_grad():
                    buf.mul_(beta).add_(phi.grad)
                    for i in range(len(phi)):
                        if i == empty_index:
                            continue
                        h, w = phi[i].shape
                        upd = newton_schulz(phi.grad[i] + beta * buf[i])
                        phi[i] -= lr * max(1, h / w) ** .5 * upd * math.sqrt(h * w) / 4
                history.append(float(loss.detach()))
    return phi.detach(), history


# ---- constraint checks on the sign pattern ----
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
                     p[y + 1, x], p[y, x]]                       # P2..P9 clockwise from north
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


def checks(ink, part):
    out = {}
    lab, n = scipy.ndimage.label(ink, structure=np.ones((3, 3)))
    out["connected"] = 1 <= n <= MAX_PARTS                # up to 2 parts (Latin i j, Kana ハ ニ)
    bg, nb = scipy.ndimage.label(~ink)
    edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
    out["counters_open"] = all((bg == i).sum() >= 2 for i in range(1, nb + 1) if i not in edge)
    sk = zhang_suen(ink)
    ys, xs = np.nonzero(sk)
    S = set(zip(ys, xs))
    # degrees on the triangle-free pixel graph, as pixel_glyphs.py: a diagonal neighbour counts only
    # when no two-step orthogonal path joins the two pixels (otherwise corners inflate the count)
    deg = []
    for y, x in S:
        d = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in S:
                    if dy and dx and ((y + dy, x) in S or (y, x + dx) in S):
                        continue
                    d += 1
        deg.append(d)
    out["strokes"] = max(1, sum(d % 2 for d in deg) // 2) if S else 0
    if part == "onset" and ink.any():
        ys, xs = np.nonzero(ink)
        out["fills"] = ys.min() == 0 and ys.max() == ink.shape[0] - 1 and xs.min() == 0 and xs.max() == ink.shape[1] - 1
    out["ok"] = out["connected"] and out["counters_open"] and out["strokes"] <= 2 and out.get("fills", True)
    return out


# ---- dual contouring: sdf_lib.py ----
from sdf_lib import dual_quads, render_sdf


def outline_images(quads_list, shapes_hw):
    """Dual-contoured shapes (union of dual quads, sdf_lib.dual_quads) rendered into the observer canvas,
    4x supersampled."""
    S = 4
    imgs = []
    for quads, (h, w) in zip(quads_list, shapes_hw):
        big = Image.new("L", (CANVAS * S, CANVAS * S), 0)
        d = ImageDraw.Draw(big)
        y0, x0 = (CANVAS - h * UP) / 2, (CANVAS - w * UP) / 2
        for quad in quads:
            d.polygon([((x0 + (x + .5) * UP) * S, (y0 + (y + .5) * UP) * S) for x, y in quad], fill=255)
        imgs.append(np.asarray(big.resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.float32) / 255)
    return torch.from_numpy(np.stack(imgs))


def evaluate(imgs, f, W, strict):
    up, rot = features(imgs)
    D = torch.cdist(up, up).numpy()
    R = torch.cdist(rot, up).numpy()
    Q = np.exp(-D ** 2 / (2 * TAU * TAU)) + np.exp(-R ** 2 / (2 * TAU * TAU)) + np.exp(-R.T ** 2 / (2 * TAU * TAU))
    np.fill_diagonal(Q, 0)
    c = GL.complexity(imgs).numpy()
    comp = float(sum(f[i] * c[i] / C0 for i in range(len(f))))
    Rmin = np.minimum(R, R.T)
    broken = int(sum(1 for i in range(len(W)) for j in range(i + 1, len(W))
                     if (strict[i, j] and min(D[i, j], Rmin[i, j]) < STRICT_TAU * TAU)
                     or min(D[i, j], Rmin[i, j]) < HARD_TAU * TAU))
    return comp + CONFUSION * float((W * Q).sum() / 2), broken


result, rows = {"iters": ITERS, "slots": {}}, []
t0 = time.time()
for part in PARTS:
    names, f, W, strict = slot_setup(part)
    grids = [np.array(pix["slots"][part]["glyphs"][x], dtype=np.uint8) for x in names[:-1]]
    h, w = grids[0].shape
    phi0 = torch.tensor(np.stack([sdf_from_pixels(g) for g in grids] + [np.full((h, w), 3., np.float32)]))
    empty_index = len(names) - 1
    slot = {"pixel_start": float(loss_terms(phi0, f, W, strict, empty_index)[0]),
            "start_constraints_ok": int(sum(checks(g.astype(bool), part)["ok"] for g in grids))}
    best = None
    for method in OPTIMISERS:
        phi, hist = optimise(phi0, f, W, strict, empty_index, method)
        final = float(loss_terms(phi, f, W, strict, empty_index)[0])
        inks = [(phi[i] < 0).numpy() for i in range(len(names) - 1)]
        chk = [checks(ink, part) for ink in inks]
        loops = [dual_quads(phi[i].numpy()) for i in range(len(names) - 1)]
        dc = outline_images(loops + [[]], [(h, w)] * len(names))
        dc_cost, dc_broken = evaluate(dc, f, W, strict)
        slot[method] = {"final_loss": final, "loss_at": [round(hist[k], 4) for k in (0, len(hist) // 4, len(hist) // 2, -1)],
                        "constraints_ok": int(sum(c["ok"] for c in chk)), "glyphs": len(chk),
                        "outline_cost": dc_cost, "outline_broken": dc_broken}
        print(f"{part:6} {method:5} (start ok {slot['start_constraints_ok']}/{len(grids)}) loss {hist[0]:.3f} -> {final:.3f}  sign pattern ok {slot[method]['constraints_ok']}/"
              f"{len(chk)}  outline {dc_cost:.3f} (broken {dc_broken})  {time.time() - t0:.0f}s", flush=True)
        if best is None or final < best[0]:
            best = (final, method, phi, loops)
    slot["best_optimiser"] = best[1]
    result["slots"][part] = slot
    rows.append((part, names[:-1], best[2], best[3], h, w))
with open(os.path.join(OUT, "sdf_glyphs.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1, default=float)

# ---- key: the best optimiser's fields per slot, displayed as an SDF font (sdf_lib.render_sdf) ----
P = 7
font = ImageFont.load_default(size=14)
cols = max(len(n) for _, n, _, _, _, _ in rows)
sheet = Image.new("RGB", (90 + cols * (14 * P), len(rows) * (16 * P + 30)), (252, 250, 245))
d = ImageDraw.Draw(sheet)
for r, (part, names, phi, loops, h, w) in enumerate(rows):
    y = 10 + r * (16 * P + 30)
    d.text((8, y + 5 * P), part, fill=(20, 20, 20), font=font)
    for c, (x, lp) in enumerate(zip(names, loops)):
        X = 90 + c * 14 * P
        img = render_sdf(phi[c].numpy(), P)                  # displayed as an SDF font (Green 2007)
        bg, ink_rgb = np.array([252, 250, 245], dtype=float), np.array([20, 20, 20], dtype=float)
        sheet.paste(Image.fromarray((bg * (1 - img[..., None]) + ink_rgb * img[..., None]).astype(np.uint8), "RGB"),
                    (X, y))
        d.text((X, y + 13 * P), x, fill=(150, 40, 40), font=font)
sheet.save(os.path.join(OUT, "sdf_key.png"))
print("wrote", os.path.join(OUT, "sdf_glyphs.json"), "and sdf_key.png")
