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
OPT_SIZES = (14, 16, 18, 20)   # sizes whose identification error is optimised (around the comfortable size)
# mean LOG error over those sizes: relative gains count equally at every size, so the large errors at
# small sizes do not dominate and trade away the size where comfort is decided
IDENT_W = .03
STRUCTURE = os.environ.get("PRINT_SCRIPT_STRUCTURE", "block")
# optimiser (default lbfgs): L-BFGS (strong-Wolfe line search) on an augmented Lagrangian of the smooth
# rules (stroke thickness, zone fill, Eikonal), topology kept exactly by the simple-point projection
# after every outer iteration, the non-smooth rules (<= 2 strokes, corners, near-retrace) checked
# exactly per outer iteration (a glyph that breaks one returns to its last admissible field).
# adam: the first version (Adam steps, every step checked, failing glyph steps reverted).
OPTIMISER = os.environ.get("HYBRID_OPTIMISER", "lbfgs")
OUTER, INNER = int(os.environ.get("HYBRID_OUTER", 15)), 10
MU0, MU_GROWTH, EIKONAL_W = 10., 2., 1.
# cleaner shapes (user): Euler's elastica energy of each outline, integral of (1 + ELASTICA_B * kappa^2) ds
# on the SDF (Chan, Kang & Shen 2002 use it for shape regularity): its length part removes ragged edges,
# smudges and tangles, its curvature part favours straight strokes and smooth curves; ELASTICA_B in SDF px^2
# (4 = a bend of radius 2 SDF px, one screen pixel, costs as much as its length)
CLEAN_W = float(os.environ.get("HYBRID_CLEAN_W", .25))
ELASTICA_B = 4.
BACKTRACK = 4                  # step halvings tried before a glyph keeps its last admissible field
torch.set_num_threads(int(os.environ.get("PRINT_SCRIPT_THREADS", 2)))   # thermal limit (user)
st = S.load(STRUCTURE)
FILL_TOL = SDF_PX_PER_EM // SCREEN_PX          # zone fill checked to one screen pixel
REJECT = {}

pix = json.load(open(os.path.join(OUT, "pixel_glyphs.json"), encoding="utf8"))
# the pixel font's own structure (its zones at 16 px/em): starts are taken from it directly only when the
# structure matches; otherwise resampled into the new zones (fallback, see start_field)
PIX_MATCH = {p: tuple(v) for p, v in pix["layout_zones"].items()} == st["zones_em"]
sizes = json.load(open(os.path.join(OUT, "script_sizes.json"), encoding="utf8"))
NOISE, EYE = sizes["noise_sd"], sizes["eye_sigma_px"]
GLANCE_EM, GLANCE_NOISE = sizes["glance_sigma_em"], sizes["glance_noise_sd"]   # at a glance (script_sizes.py)
GLANCE_W = float(os.environ.get("HYBRID_GLANCE_W", .03))      # user: letters should differ at a glance
cal = json.load(open(os.path.join(OUT, "sdf_calibration.json"), encoding="utf8"))["calibration"]
HALF_STROKE_PX = max(v[2] for v in cal["depth_px_by_script"].values())    # screen px at 16 px/em
torch.set_grad_enabled(True)


def zone_size(part, px_per_em):
    return S.snap(st, px_per_em)["size"][part]


def eye_kernel(sigma=None):
    sigma = sigma or EYE
    r = max(3, int(math.ceil(3 * sigma)))
    ax = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return (k / k.sum())[None, None]


GLANCE_KERNELS = {}


def glance_kernel(px):
    if px not in GLANCE_KERNELS:
        GLANCE_KERNELS[px] = eye_kernel(math.hypot(EYE, GLANCE_EM * px))
    return GLANCE_KERNELS[px]


KERNEL = eye_kernel()


def screen_images(phi, part, px, kernel=None):
    """(n, H, W) SDFs -> eye-blurred screen images at px px/em (area-averaged coverage, padded); kernel:
    the eye (default) or the glance low-pass."""
    kernel = KERNEL if kernel is None else kernel
    r = kernel.shape[-1] // 2
    h, w = zone_size(part, px)
    fine = F.interpolate(phi[:, None], size=(h * FINE, w * FINE), mode="bilinear", align_corners=False)
    cov = torch.sigmoid(-fine / EPS)
    scr = F.avg_pool2d(cov, FINE)                                   # (n, 1, h, w) screen pixels
    scr = F.pad(scr, (r, r, r, r))
    return F.conv2d(scr, kernel, padding=r)[:, 0]


def errors(imgs, W, f, noise=None):
    """(misreading-weighted ideal-observer error term, per-letter identification error)."""
    NOISE_ = NOISE if noise is None else noise
    n = len(imgs)
    flat = imgs.reshape(n, -1)
    rot = torch.flip(imgs, (1, 2)).reshape(n, -1)
    D = torch.cdist(flat, flat) + 1e-6
    R = torch.cdist(rot, flat) + 1e-6
    P = torch.special.ndtr(-D / (2 * NOISE_)) + torch.special.ndtr(-R / (2 * NOISE_)) \
        + torch.special.ndtr(-R.T / (2 * NOISE_))
    P = P * (1 - torch.eye(n))
    weighted = (torch.tensor(W) * P).sum() / 2
    per_letter = torch.clamp(torch.special.ndtr(-D / (2 * NOISE_)) * (1 - torch.eye(n)), max=1).sum(1)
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


def _simple_table():
    """SIMPLE[code] for the 8-neighbourhood code (bit k = neighbour k ink, clockwise from north): flipping
    the centre keeps the topology iff T8(ink) == 1 and T4(background) == 1 (Bertrand's topological numbers;
    ink 8-connected, background 4-connected, as topology() counts)."""
    off = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    table = np.zeros(256, dtype=bool)
    for code in range(256):
        nb = {off[k]: bool(code >> k & 1) for k in range(8)}

        def comps(cells, adj4):
            cells, n = set(cells), 0
            while cells:
                todo = [cells.pop()]
                n += 1
                while todo:
                    y, x = todo.pop()
                    for q in list(cells):
                        if (abs(q[0] - y) + abs(q[1] - x) == 1) if adj4 else max(abs(q[0] - y), abs(q[1] - x)) == 1:
                            cells.discard(q)
                            todo.append(q)
            return n
        ink = [p for p, v in nb.items() if v]
        bg = [p for p, v in nb.items() if not v]
        # background components of N8 that touch a 4-neighbour of the centre
        bgset, t4 = set(bg), 0
        seen = set()
        for start in [p for p in bg if abs(p[0]) + abs(p[1]) == 1]:
            if start in seen:
                continue
            t4 += 1
            todo = [start]
            seen.add(start)
            while todo:
                y, x = todo.pop()
                for q in bgset - seen:
                    if abs(q[0] - y) + abs(q[1] - x) == 1:
                        seen.add(q)
                        todo.append(q)
        table[code] = comps(ink, False) == 1 and t4 == 1
    return table


SIMPLE = _simple_table()
NB_OFF = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def preserve_topology(phi_i, old_ink, delta=.05):
    """Topology-preserving level set (Han, Xu & Prince 2003): the sign of a pixel may change only where it
    is a simple point of the current pattern; flips are applied one at a time until none is left, and the
    pixels that may not flip keep their old sign (phi set just to that side of zero). In place."""
    want = phi_i < 0
    cur = old_ink.copy()
    todo = list(zip(*np.nonzero(want != cur)))
    h, w = cur.shape
    changed = True
    while todo and changed:
        changed, rest = False, []
        for y, x in todo:
            code = 0
            for k, (dy, dx) in enumerate(NB_OFF):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and cur[yy, xx]:
                    code |= 1 << k
            if SIMPLE[code]:
                cur[y, x] = want[y, x]
                changed = True
            else:
                rest.append((y, x))
        todo = rest
    for y, x in todo:
        phi_i[y, x] = -delta if cur[y, x] else delta
    return cur, len(todo)


def redistance(phi_i):
    """Back to a distance field away from the outline (|phi| >= 1: signed Euclidean distance of the sign
    pattern), keeping the sub-pixel values near it, so the thickness penalty measures real stroke width."""
    ink = phi_i < 0
    d = scipy.ndimage.distance_transform_edt(~ink) - scipy.ndimage.distance_transform_edt(ink)
    d = np.where(ink, d + .5, d - .5)
    return np.where(np.abs(phi_i) < 1, phi_i, d).astype(np.float32)


def reject(why):
    REJECT[why] = REJECT.get(why, 0) + 1
    return False


def admissible(phi_i, part, start_topology):
    """Topology and writing rules on the SDF's sign pattern (the SDF offers the topology)."""
    ink = phi_i < 0
    if not ink.any() or topology(ink) != start_topology:
        return reject("topology")
    depth_screen = float(scipy.ndimage.distance_transform_edt(ink).max()) * SCREEN_PX / SDF_PX_PER_EM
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
    grid = PL.open_counters(grid).astype(np.uint8)          # genus <= 2 (user); kept by the topology projection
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


result, fields = {"sdf_px_per_em": SDF_PX_PER_EM, "screen_px_per_em": SCREEN_PX, "optimiser": OPTIMISER,
                  "steps": STEPS if OPTIMISER == "adam" else f"{OUTER} outer x {INNER} L-BFGS", "slots": {}}, {}
t0 = time.time()
for part in PARTS:
    names, f, W = slot_setup(part)
    grids = [np.array(pix["slots"][part]["glyphs"][x], dtype=np.uint8) for x in names[:-1]]
    phi = torch.tensor(np.stack([start_field(g, part) for g in grids]))
    starts = [topology(phi[i].numpy() < 0) for i in range(len(grids))]
    empty = torch.full((1,) + phi.shape[1:], 5.)                     # the empty symbol: no ink
    with torch.no_grad():
        c_ref = float(complexity(screen_images(torch.cat([phi, empty]), part, SCREEN_PX))[:len(f)].mean())
    ft = torch.tensor(f)

    def objective(phi):
        imgs = screen_images(torch.cat([phi, empty]), part, SCREEN_PX)
        err, _ = errors(imgs, W, f)
        comp = (ft * complexity(imgs)[:len(f)]).sum() / c_ref
        ident = sum(torch.log((ft * errors(screen_images(torch.cat([phi, empty]), part, px), W, f)[1]).sum() + 1e-4)
                    for px in OPT_SIZES) / len(OPT_SIZES)
        clean = (ft * elastica(phi)).sum() / e_ref
        glance = sum(torch.log(glance_error(phi, px) + 1e-4) for px in OPT_SIZES) / len(OPT_SIZES)
        return IDENT_W * ident + CONFUSION * err + COMPLEXITY_W * comp + CLEAN_W * clean + GLANCE_W * glance

    def glance_error(phi, px):
        imgs = screen_images(torch.cat([phi, empty]), part, px, glance_kernel(px))
        return (ft * errors(imgs, W, f, GLANCE_NOISE)[1]).sum()

    half_sdf = HALF_STROKE_PX * SDF_PX_PER_EM / SCREEN_PX

    def violations(phi):
        """Per glyph, >= 0, zero when the smooth rules hold: stroke thickness (phi no deeper than the
        calibrated half stroke) and, for first consonants, ink reaching each edge strip of the zone."""
        g = torch.relu(-phi - half_sdf).pow(2).mean((1, 2))
        if part == "onset":
            k = FILL_TOL + 1
            for strip in (phi[:, :k], phi[:, -k:], phi[:, :, :k], phi[:, :, -k:]):
                soft_min = -torch.logsumexp(-strip.reshape(len(phi), -1) / .5, 1) * .5
                g = g + torch.relu(soft_min).pow(2)
        return g

    def elastica(phi):
        """Per glyph: sum over the outline band of (1 + B kappa^2) |grad phi| delta(phi), kappa the level-set
        curvature div(grad phi / |grad phi|) by central differences, delta a smoothed Dirac (width 1 px)."""
        p = F.pad(phi[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        px_ = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / 2
        py_ = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) / 2
        pxx = p[:, 1:-1, 2:] - 2 * phi + p[:, 1:-1, :-2]
        pyy = p[:, 2:, 1:-1] - 2 * phi + p[:, :-2, 1:-1]
        pxy = (p[:, 2:, 2:] - p[:, 2:, :-2] - p[:, :-2, 2:] + p[:, :-2, :-2]) / 4
        grad = torch.sqrt(px_ ** 2 + py_ ** 2 + 1e-4)
        kappa = (pxx * py_ ** 2 - 2 * px_ * py_ * pxy + pyy * px_ ** 2) / grad ** 3
        delta = 1 / (math.pi * (1 + phi ** 2))
        return ((1 + ELASTICA_B * kappa.clamp(-2, 2) ** 2) * grad * delta).sum((1, 2))

    with torch.no_grad():
        e_ref = float(elastica(phi).mean())

    def eikonal(phi):
        gy, gx = phi[:, 1:, :-1] - phi[:, :-1, :-1], phi[:, :-1, 1:] - phi[:, :-1, :-1]
        band = (phi[:, :-1, :-1].abs() < 3).float()
        return ((torch.sqrt(gx ** 2 + gy ** 2 + 1e-6) - 1) ** 2 * band).sum() / band.sum()

    hist, reverted, held, evals = [], 0, 0, 0
    if OPTIMISER == "adam":
        phi.requires_grad_(True)
        opt = torch.optim.Adam([phi], lr=LR)
        for step in range(STEPS):
            opt.zero_grad()
            loss = objective(phi)
            loss.backward()
            evals += 1
            before = phi.detach().clone()
            opt.step()
            with torch.no_grad():                                     # failing glyph steps are reverted
                for i in range(len(grids)):
                    if not admissible(phi[i].numpy(), part, starts[i]):
                        phi[i] = before[i]
                        reverted += 1
            hist.append(float(loss.detach()))
    else:
        lam, mu = torch.zeros(len(grids)), MU0
        good = phi.clone()
        inks = [phi[i].numpy() < 0 for i in range(len(grids))]
        phi.requires_grad_(True)
        with torch.no_grad():
            hist.append(float(objective(phi)))
        for outer in range(OUTER):
            opt = torch.optim.LBFGS([phi], lr=1, max_iter=INNER, history_size=10, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                g = violations(phi)
                loss = objective(phi) + (lam * g).sum() + mu / 2 * (g * g).sum() + EIKONAL_W * eikonal(phi)
                loss.backward()
                closure.n += 1
                return loss
            closure.n = 0
            opt.step(closure)
            evals += closure.n
            with torch.no_grad():
                arr = phi.detach().numpy()                            # shares memory with phi
                for i in range(len(grids)):
                    step_i = arr[i] - good[i].numpy()
                    for t in [1 / 2 ** k for k in range(BACKTRACK + 1)]:   # admissibility line search
                        trial = good[i].numpy() + t * step_i
                        inks_i, n_held = preserve_topology(trial, inks[i])
                        if admissible(trial, part, starts[i]):
                            break
                    else:                                             # a rule still broken: keep the last field
                        trial, inks_i, n_held = good[i].numpy().copy(), inks[i], 0
                        reverted += 1
                    held += n_held
                    arr[i] = redistance(trial)
                    good[i], inks[i] = phi[i].detach().clone(), inks_i
                g = violations(phi)
                lam = lam + mu * g
                mu *= MU_GROWTH
                hist.append(float(objective(phi)))
    reasons = dict(REJECT)
    fields[part] = (names, f, W, phi.detach())
    with torch.no_grad():
        glance16 = float(glance_error(phi.detach(), SCREEN_PX))
    print(f"  rejected steps by reason: {REJECT}", flush=True)
    REJECT.clear()
    with torch.no_grad():
        imgs = screen_images(torch.cat([phi.detach(), empty]), part, SCREEN_PX)
        _, per_letter = errors(imgs, W, f)
    result["slots"][part] = {"loss_start": hist[0], "loss_end": hist[-1], "reverted_glyph_steps": reverted,
                             "reverted_by_reason": reasons, "optimiser": OPTIMISER,
                             "objective_evaluations": evals, "topology_held_pixels": held, "start": "pixel font" if PIX_MATCH else
                             "(fallback: block pixel font resampled into this structure's zones)",
                             "error_at_16px": float((torch.tensor(f) * per_letter).sum()),
                             "glance_error_at_16px": glance16}
    print(f"{part:6} loss {hist[0]:.3f} -> {hist[-1]:.3f}  error at {SCREEN_PX} px/em "
          f"{result['slots'][part]['error_at_16px']:.4f}  glance {glance16:.4f}  reverted {reverted}  evaluations {evals}  "
          f"{time.time() - t0:.0f}s", flush=True)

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
row_h = [max(30 * P // 2, (zone_size(p, show)[0] + 1) * P + 3 * phi.shape[1] + 22) for p, (_, _, _, phi) in rows]
sheet = Image.new("RGB", (100 + cols * 14 * P, sum(row_h) + 20), (252, 250, 245))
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
