# Quick previews of featural script grammars (user: back to the drawing board; letters must look like a
# script, from shared underlying principles as Latin and Kana have; quick previews to check the path).
# A grammar = a stroke inventory + joining rules + orientation and terminal habits (like Latin's stems,
# bowls and arches on shared lines, or the Eight Principles of Yong behind Kana and Han). Every letter is
# 1-2 strokes of its grammar on a 3 x 3 node frame; vowels and marks come from a tiny mark sub-grammar in
# the same style. A FAST greedy pass (no optimisation): consonants and vowels in order of frequency each
# take the simplest shape whose confusion with every more frequent letter (pixel reader of script_sizes.py,
# upright and turned 180 degrees) stays under EPS_PAIR. Rendered as a binary pixel font with a 2 px pen
# (early system fonts) and a sample line: vowel sign above the consonant, medial subjoined below, final as
# a half-width form beside it (the Brahmic structure). Four hand-made grammars, for judging the direction.
# Writes out/grammar_preview.png.
import json
import math
import os
import sys

import numpy as np
import scipy.ndimage
import scipy.stats
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
import structures as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
stats = json.load(open(os.path.join(OUT, "block_stats.json"), encoding="utf8"))
sizes = json.load(open(os.path.join(OUT, "script_sizes.json"), encoding="utf8"))
NOISE, EYE = sizes["noise_sd"], sizes["eye_sigma_px"]
GLANCE_EM, GLANCE_NOISE = sizes["glance_sigma_em"], sizes["glance_noise_sd"]
# legibility at small sizes (user: stronger constraints): a letter must ALSO be distinct (a) at SMALL x the
# design size with a 1 px pen (early system fonts at small point sizes), (b) at a glance (coarse low-pass
# observer calibrated on Latin, script_sizes.py), and (c) keep its topology at the small size (same parts and
# counters as at the design size: no counter fills in, no strokes merge)
SMALL = .75
DESIGN_PX_PER_EM = 16                 # the 12 px consonant cell is about .75 em at 16 px/em
EPS_PAIR = .0025
CW, CH = 9, 12                 # consonant cell in screen pixels (about 16 px/em)
MW, MH = 9, 5                  # vowel / medial mark cell
PEN = 2                        # pen in pixels (early system fonts)
SS = 8                         # supersampling for rasterisation
NODES = [(x, y) for y in (0, .5, 1) for x in (0, .5, 1)]


# ---------------- stroke primitives (unit box, y down) ----------------
def line(a, b, n=11):                 # odd: the midpoint is sampled (T junctions)
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


def arc(a, b, side, n=14):
    """Half circle on chord a-b, bulging to `side` (+1 / -1 of the chord's left normal)."""
    cx, cy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    r = math.dist(a, b) / 2
    a0 = math.atan2(a[1] - cy, a[0] - cx)
    pts = [(cx + r * math.cos(a0 + side * t), cy + r * math.sin(a0 + side * t)) for t in np.linspace(0, math.pi, n)]
    return pts


def curve(a, b, bow, n=12):
    """Quadratic curve a-b bowed sideways by `bow` (fraction of length): Kana sweeps."""
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx, dy = b[0] - a[0], b[1] - a[1]
    c = (mx - dy * bow, my + dx * bow)
    return [((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * c[0] + t ** 2 * b[0],
             (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * c[1] + t ** 2 * b[1]) for t in np.linspace(0, 1, n)]


def hook(a, b, side):
    """Line a-b ending in a short flick (Kana/Han hook)."""
    pts = line(a, b)
    ex, ey = b
    return pts + [(ex + side * .12, ey - .05), (ex + side * .2, ey - .16)]


def inside(pts):
    return all(-1e-6 <= x <= 1 + 1e-6 and -1e-6 <= y <= 1 + 1e-6 for x, y in pts)


def kind_of(a, b):
    if a[0] == b[0]:
        return "vertical"
    if a[1] == b[1]:
        return "horizontal"
    return "diagonal"


def strokes(grammar):
    """All single strokes of a grammar: (name, polyline, curved?)."""
    out = []
    nodes = grammar.get("nodes", NODES)
    pairs = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]
    for a, b in pairs:
        k = kind_of(a, b)
        if k in grammar["lines"]:
            out.append((f"{k}{a}{b}", line(a, b), False))
        if "bowl" in grammar["arcs"] and k in ("vertical", "horizontal") and math.dist(a, b) >= .3:
            for side in (1, -1):
                p = arc(a, b, side)
                if inside(p):
                    out.append((f"arc{a}{b}{side}", p, True))
        if "sweep" in grammar["arcs"] and k == "diagonal":
            for bow in (.18, -.18):
                p = curve(a, b, bow)
                if inside(p):
                    out.append((f"sweep{a}{b}{bow}", p, True))
        if grammar.get("hooks") and k == "vertical":
            top, bot = (a, b) if a[1] < b[1] else (b, a)
            for side in (1, -1):
                p = hook(top, bot, side)
                if inside(p):
                    out.append((f"hook{a}{b}{side}", p, True))
    if "circle" in grammar["arcs"]:                                       # closed loops (Hangul ieung, Brahmic loops)
        for cx in (.25, .5, .75):
            for cy in (.25, .5, .75):
                for r in (.25,):
                    p = [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)]
                    if inside(p):
                        out.append((f"circle({cx},{cy})", p, True))
    return out


def length(p):
    return sum(math.dist(p[i], p[i + 1]) for i in range(len(p) - 1))


def touch(p, q, tol=.04, cross=True):
    """Strokes meet (and do not run along each other); with cross=False only at an end of one of them
    (L and T junctions, no X)."""
    P, Q = np.array(p), np.array(q)
    d = np.sqrt(((P[:, None] - Q[None]) ** 2).sum(-1))
    if d.min() > tol:
        return False
    if (d.min(1) < .03).mean() >= .3:                                     # running along each other
        return False
    if not cross:
        i, j = np.unravel_index(d.argmin(), d.shape)
        if 1 < i < len(P) - 2 and 1 < j < len(Q) - 2:
            return False
    return True


def letters(grammar):
    """Candidate consonants: 1-2 strokes of the grammar that touch, spanning the body height."""
    st = strokes(grammar)
    cands = []
    cc, c2 = grammar.get("curve_cost", .3), grammar.get("second_cost", .6)
    for name, p, cv in st:
        cands.append(([p], length(p) + cc * cv, [name]))
    for i in range(len(st)):
        for j in range(i + 1, len(st)):
            p, q = st[i][1], st[j][1]
            if grammar.get("no_mixing") and ({"diagonal" in st[i][0], "diagonal" in st[j][0]} == {True, False}):
                continue
            if touch(p, q, cross=grammar.get("cross", True)):
                cands.append(([p, q], length(p) + length(q) + c2 + cc * (st[i][2] + st[j][2]), [st[i][0], st[j][0]]))
    out = []
    head = line((0, 0), (1, 0))
    for lines, cost, names in cands:
        ys = [y for l in lines for _, y in l]
        xs = [x for l in lines for x, _ in l]
        if grammar.get("headline"):
            # Brahmic: the letter hangs from the headline (touches it), reaches the line below; the headline
            # itself is shared by all letters and not counted as a stroke
            if any(n.startswith("horizontal(0, 0)") or n.startswith("horizontal(0.5, 0)") for n in names):
                continue
            if not any(touch(l, head) for l in lines) or max(ys) < .9:
                continue
            out.append(([head] + lines, cost, names))
            continue
        if max(ys) - min(ys) >= .9 and max(xs) - min(xs) >= .4:            # stand on the line, body height
            out.append((lines, cost, names))
    return out


def marks(grammar):
    """Mark sub-grammar in the grammar's style: tiny shapes for vowels (and medials)."""
    base = [([[(.5, .5)]], .05, "dot"), ([line((.2, .5), (.8, .5))], .6, "bar")]
    if "vertical" in grammar["lines"]:
        base.append(([line((.5, .1), (.5, .9))], .5, "tick"))
    if "bowl" in grammar["arcs"]:
        base += [([arc((.2, .3), (.8, .3), 1)], .9, "cup"), ([arc((.2, .7), (.8, .7), -1)], .9, "cap")]
    if "sweep" in grammar["arcs"]:
        base += [([curve((.8, .1), (.2, .9), .2)], .8, "falling"), ([curve((.2, .1), (.8, .9), -.2)], .8, "rising")]
    if "diagonal" in grammar["lines"]:
        base += [([line((.3, .1), (.7, .9))], .7, "slash"), ([line((.7, .1), (.3, .9))], .7, "backslash"),
                 ([line((.2, .9), (.5, .1)), line((.5, .1), (.8, .9))], 1.4, "caret")]
    if grammar.get("hooks"):
        base.append(([hook((.5, .1), (.5, .8), -1)], .8, "hooklet"))
    if grammar["lines"] >= {"vertical", "horizontal"}:
        base.append(([line((.2, .1), (.2, .9)), line((.2, .9), (.8, .9))], 1.2, "corner"))
        base += [([line((.1, .8), (.9, .8)), line((.5, .8), (.5, .2))], 1.1, "bar+tick up"),
                 ([line((.1, .2), (.9, .2)), line((.5, .2), (.5, .8))], 1.1, "bar+tick down")]
    base.append(([[(.3, .5)], [(.7, .5)]], .3, "two dots"))
    return base


# ---------------- pixel font ----------------
def raster(lines, w, h, pen=PEN):
    """Binary pixels (early system font): strokes with a round pen of `pen` px, supersampled, thresholded."""
    img = Image.new("L", (w * SS, h * SS), 0)
    d = ImageDraw.Draw(img)
    r = pen * SS / 2
    for l in lines:
        pts = [(r + x * (w * SS - 2 * r), r + y * (h * SS - 2 * r)) for x, y in l]
        if len(pts) == 1:
            x, y = pts[0]
            d.ellipse([x - r * 1.1, y - r * 1.1, x + r * 1.1, y + r * 1.1], fill=255)
            continue
        d.line(pts, fill=255, width=int(2 * r), joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    a = np.asarray(img, dtype=np.float32).reshape(h, SS, w, SS).mean((1, 3)) / 255
    return (a > .5).astype(np.float32)


def blurred(img, sigma=None):
    sigma = sigma or EYE
    return scipy.ndimage.gaussian_filter(np.pad(img, int(3 * sigma) + 1), sigma)


SHIFT = 1                        # position tolerance in pixels (human letter recognition is position-tolerant)


def shift_dist(A, Bb, shift=SHIFT):
    """Smallest Euclidean distance over small shifts of B (arrays padded, so rolling is safe)."""
    return min(np.linalg.norm(A - np.roll(np.roll(Bb, dy, 0), dx, 1))
               for dy in range(-shift, shift + 1) for dx in range(-shift, shift + 1))


def confusion(a, b, sigma=None, noise=None, rotated=True):
    """Reader confusion of two glyphs (position-tolerant), upright and, for boustrophedon, with either turned
    180 degrees."""
    noise = noise or NOISE
    A, Bb = blurred(a, sigma), blurred(b, sigma)
    d = [shift_dist(A, Bb)]
    if rotated:
        d += [shift_dist(A[::-1, ::-1], Bb), shift_dist(A, Bb[::-1, ::-1])]
    return sum(scipy.stats.norm.cdf(-x / (2 * noise)) for x in d)


def coarse(img):
    """Half resolution, area-averaged (a coarse look at the letter)."""
    h, w = img.shape
    p = np.pad(img, ((0, h % 2), (0, w % 2)))
    return p.reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2).mean((1, 3))


def topo(img):
    _, parts = scipy.ndimage.label(img > .5, structure=np.ones((3, 3)))
    bg, nb = scipy.ndimage.label(img <= .5)
    edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
    return parts, sum(1 for i in range(1, nb + 1) if i not in edge)


GLANCE_SIGMA = math.hypot(EYE, GLANCE_EM * DESIGN_PX_PER_EM)


def views(lines, w, h):
    """The images a letter is judged on: design size (2 px pen), small size (1 px pen), glance."""
    big = raster(lines, w, h)
    small = raster(lines, max(3, round(w * SMALL)), max(3, round(h * SMALL)), pen=1)
    # writable (user): strokes must not merge as if the letter were thicker in a spot: no solid 3 x 3 ink
    # block with the 2 px pen, no solid 2 x 2 block with the 1 px pen
    thick = bool(scipy.ndimage.minimum_filter(big, 3, mode="constant").any()
                 or scipy.ndimage.minimum_filter(small, 2, mode="constant").any())
    return {"design": big, "small": small, "coarse": coarse(big), "topology_ok": topo(small) == topo(big) and not thick}


def distinct(va, vb):
    """Worst confusion over the three position-tolerant readers: design size, small size, coarse."""
    return max(confusion(va["design"], vb["design"], noise=NOISE_R["design"]),
               confusion(va["small"], vb["small"], noise=NOISE_R["small"]),
               confusion(va["coarse"], vb["coarse"], noise=NOISE_R["coarse"]))


def latin_views(px=16):
    """Latin lowercase (DejaVu Sans) as the same kind of binary pixel letters, in one common cell."""
    fpath = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    out = {}
    for name, size, pen_px in (("design", px, None), ("small", round(px * SMALL), None)):
        f = ImageFont.truetype(fpath, size * SS)
        asc, desc = f.getmetrics()
        imgs = []
        for ch in "abcdefghijklmnopqrstuvwxyz":
            wd = int(math.ceil(f.getlength(ch) / SS)) + 1
            im = Image.new("L", (wd * SS, (asc + desc + SS - 1) // SS * SS), 0)
            ImageDraw.Draw(im).text((0, 0), ch, fill=255, font=f)
            a = np.asarray(im, dtype=np.float32)
            a = a.reshape(a.shape[0] // SS, SS, a.shape[1] // SS, SS).mean((1, 3)) / 255
            imgs.append((a > .5).astype(np.float32))
        H = max(i.shape[0] for i in imgs)
        W = max(i.shape[1] for i in imgs)
        out[name] = [np.pad(i, ((0, H - i.shape[0]), (0, W - i.shape[1]))) for i in imgs]
    out["coarse"] = [coarse(i) for i in out["design"]]
    return out


def calibrate_reader(imgs):
    """Noise at which Latin lowercase has 1% mean identification error (union bound, upright only: Latin is
    not read turned) under this position-tolerant reader."""
    n = len(imgs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = shift_dist(blurred(imgs[i]), blurred(imgs[j]))
    np.fill_diagonal(D, np.inf)
    lo, hi = 1e-4, 1e3
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        err = np.mean(np.minimum(1, scipy.stats.norm.cdf(-D / (2 * mid)).sum(1)))
        lo, hi = (mid, hi) if err < .01 else (lo, mid)
    return lo


_lat = latin_views()
NOISE_R = {k: calibrate_reader(v) for k, v in _lat.items()}
print("readers calibrated on Latin lowercase (1% error, position-tolerant):",
      {k: round(v, 4) for k, v in NOISE_R.items()}, flush=True)


CHARACTERISTIC = ("arc", "sweep", "hook", "circle")


def tier(names):
    """0: only the spirit's plain strokes; 1: uses a characteristic stroke (bowl, sweep, hook, circle)."""
    return int(any(n.startswith(CHARACTERISTIC) for n in names))


# mirror images (user: somewhat of a penalty): a letter's left-right (b/d) and top-bottom (b/p) mirrors count
# toward pair confusion at MIRROR_W of the weight of an exact or rotated match
MIRROR_W = float(os.environ.get("PREVIEW_MIRROR_W", .5))
SHIFTS = [(dy, dx) for dy in range(-SHIFT, SHIFT + 1) for dx in range(-SHIFT, SHIFT + 1)]
READERS = ("design", "small", "coarse")


def _min_dist(Xf, Ys):
    """(n,) smallest distance of each row of Xf (n, D) to any row of Ys (m, D): |x|^2 + |y|^2 - 2 x.y."""
    d2 = (Xf ** 2).sum(1)[:, None] + (Ys ** 2).sum(1)[None] - 2 * Xf @ Ys.T
    return np.sqrt(np.maximum(d2.min(1), 0))


def quarter_turns(b):
    """b turned 90 and 270 degrees, resampled to b's cell proportions (a shape turned sideways)."""
    out = []
    for k in (1, 3):
        r = np.rot90(b, k)
        out.append(scipy.ndimage.zoom(r, (b.shape[0] / r.shape[0], b.shape[1] / r.shape[1]), order=1)[:b.shape[0], :b.shape[1]])
    return out


def conf_against(A, Ar, b, br, noise):
    """(C,) confusion of every candidate (blurred stack A, turned stack Ar) with one glyph (b, turned br),
    position-tolerant (b shifted by up to SHIFT): upright, with either turned 180 degrees (boustrophedon),
    and with b turned a quarter either way (user: distinct under rotations)."""
    def shifted(x):
        return np.stack([np.roll(np.roll(x, dy, 0), dx, 1) for dy, dx in SHIFTS]).reshape(len(SHIFTS), -1)
    Bs, Brs = shifted(b), shifted(br)
    Af, Arf = A.reshape(len(A), -1), Ar.reshape(len(A), -1)
    dists = [_min_dist(Af, Bs), _min_dist(Arf, Bs), _min_dist(Af, Brs)]
    mirrored = []
    if b.any():
        dists += [_min_dist(Af, shifted(q)) for q in quarter_turns(b)]
        mirrored = [_min_dist(Af, shifted(np.ascontiguousarray(b[:, ::-1]))),
                    _min_dist(Af, shifted(np.ascontiguousarray(b[::-1, :])))]
    return sum(scipy.stats.norm.cdf(-d / (2 * noise)) for d in dists) \
        + MIRROR_W * sum(scipy.stats.norm.cdf(-d / (2 * noise)) for d in mirrored)


def greedy(cands, order, w, h):
    """Letters in order of frequency take the simplest candidate distinct from those already placed.
    The spirit's characteristic strokes are a FALLBACK (user): plain shapes first; a characteristic stroke
    only when no plain shape keeps the letter distinct from the more common letters, preferring a more
    common one-stroke letter plus one characteristic stroke (the featural pattern of Hangul ㄱ -> ㅋ).
    Vectorised: every candidate is blurred once per reader; when a letter is placed, the confusion of ALL
    candidates with it is computed in one matrix product and kept as a running worst, so each choice is a
    masked look-up."""
    vs = [views(c[0], w, h) for c in cands]
    imgs = [v["design"] for v in vs]
    C = len(cands)
    stacks = {}
    for r in READERS:
        A = np.stack([blurred(v[r]) for v in vs]).astype(np.float32)
        stacks[r] = (A, np.ascontiguousarray(A[:, ::-1, ::-1]))

    def conf_with(k=None):
        out = np.zeros(C)
        for r in READERS:
            A, Ar = stacks[r]
            b, br = (A[k], Ar[k]) if k is not None else (np.zeros_like(A[0]), np.zeros_like(A[0]))
            out = np.maximum(out, conf_against(A, Ar, b, br, NOISE_R[r]))
        return out
    admissible = np.array([im.any() and v["topology_ok"] for im, v in zip(imgs, vs)])
    admissible &= conf_with(None) <= EPS_PAIR                             # distinct from the blank
    worst = np.zeros(C)
    used = np.zeros(C, dtype=bool)
    names_of = [c[2] if isinstance(c[2], list) else [c[2]] for c in cands]
    T = np.array([tier(n) for n in names_of])
    cost = np.array([c[1] for c in cands])
    chosen = {}
    # shared strokes (user): if two letters share a stroke, the other stroke of each must be distinct
    # enough on its own; a one-stroke letter inside a two-stroke one leaves the added stroke to be distinct
    # from nothing. Single-stroke images, blurred once per reader, compared like whole letters.
    poly = {}
    for c, nm in zip(cands, names_of):
        for n, l in zip(nm, c[0][-len(nm):]):
            poly.setdefault(n, l)
    singles = list(poly)
    s_index = {n: i for i, n in enumerate(singles)}
    s_views = [views([poly[n]], w, h) for n in singles]
    s_stacks = {}
    for r in READERS:
        A = np.stack([blurred(v[r]) for v in s_views]).astype(np.float32)
        s_stacks[r] = (A, np.ascontiguousarray(A[:, ::-1, ::-1]))

    def single_conf(j=None):
        """(S,) confusion of every single stroke with stroke j (None = the blank)."""
        out = np.zeros(len(singles))
        for r in READERS:
            A, Ar = s_stacks[r]
            b, br = (A[j], Ar[j]) if j is not None else (np.zeros_like(A[0]), np.zeros_like(A[0]))
            out = np.maximum(out, conf_against(A, Ar, b, br, NOISE_R[r]))
        return out
    blank_single = single_conf(None)
    sets = [set(n) for n in names_of]

    def shared_stroke_conf(k):
        """(C,) residual confusion with the newly placed letter k for candidates sharing a stroke with it."""
        out = np.zeros(C)
        Nk = sets[k]
        cache = {}
        for c in range(C):
            sh = sets[c] & Nk
            if not sh or c == k:
                continue
            oc, ok_ = sets[c] - sh, Nk - sh
            if len(oc) != 1:
                continue                                                  # identical stroke sets: whole-letter test
            jc = s_index[next(iter(oc))]
            if not ok_:
                out[c] = blank_single[jc]
            elif len(ok_) == 1:
                jk = s_index[next(iter(ok_))]
                if jk not in cache:
                    cache[jk] = single_conf(jk)
                out[c] = cache[jk][jc]
        return out
    for x in order:
        placed_single = {names_of[k][0] for k in chosen.values() if len(names_of[k]) == 1}
        share = np.array([0 if T[k] and len(names_of[k]) == 2 and placed_single & set(names_of[k]) else 1
                          for k in range(C)])
        rank = np.lexsort((cost, share, T))
        ok = admissible & ~used & (worst <= EPS_PAIR)
        hits = rank[ok[rank]]
        if len(hits):
            pick = int(hits[0])
        elif used.all():                                                  # grammar exhausted
            print(f"    {x}: (fallback: the grammar has fewer shapes than letters; left blank)", flush=True)
            continue
        else:                                                             # closest, labelled
            pool = np.nonzero(~used & admissible)[0]
            pool = pool if len(pool) else np.nonzero(~used)[0]
            pick = int(pool[np.argmin(worst[pool])])
            print(f"    {x}: (fallback: no candidate distinct enough; closest)", flush=True)
        chosen[x] = pick
        used[pick] = True
        worst = np.maximum(worst, np.maximum(conf_with(pick), shared_stroke_conf(pick)))
    return {x: (cands[k], imgs[k]) for x, k in chosen.items()}, [x for x in order if x not in chosen]


GRAMMARS = {
    "Latin-like: stems, bowls, arches": {"lines": {"vertical", "horizontal"}, "arcs": {"bowl"}},
    "Kana-like: Yong strokes, sweeps, hooks": {"lines": {"horizontal", "vertical"}, "arcs": {"sweep"}, "hooks": True},
    "Square: cardinal lines only": {"lines": {"vertical", "horizontal"}, "arcs": set()},
    "Runic: stems and diagonals": {"lines": {"vertical", "diagonal"}, "arcs": set(), "no_mixing": False},
    "Hangul-like: jamo strokes, circle": {"lines": {"vertical", "horizontal", "diagonal"}, "arcs": {"circle"},
                                          "cross": False},
    "Brahmic-like: headline, stems, bowls, loops": {"lines": {"vertical", "horizontal"}, "arcs": {"bowl", "circle"},
                                                    "headline": True},
}


def ranked(part):
    r = stats["rates_per_block"][part]
    return [s for s, _ in sorted(r.items(), key=lambda kv: -kv[1]) if s not in ("∅", "q")]


consonants = ranked("onset")
# the absence of a vowel after a consonant counts as a vowel (user): a dummy vowel sign (virama), used for
# the half blocks (clusters outside native phonotactics), ranked by its frequency among the vowel signs
VIRAMA = "∅"
_vr = dict(stats["rates_per_block"]["vowel"])
_vr[VIRAMA] = sum(v for k, v in stats["rates_per_block"]["half"].items())
vowels = [k for k, _ in sorted(_vr.items(), key=lambda kv: -kv[1])]
VIRAMA_RATE = _vr[VIRAMA]

# reduced signs (user): codas (and medials) frequent in COMMON words get a reduced sign, by frequency: the
# most frequent ones covering REDUCED_COVERAGE of coda (medial) uses in the COMMON_N most frequent Doxo words
# (token-weighted); the rarer ones keep the full forms (coda allomorph; subjoined consonant)
import collections
import re as _re
COMMON_N, REDUCED_COVERAGE = 500, .9
_tmx = open(os.path.join(B.ROOT, "Doxo_passages.tmx"), encoding="utf8").read()
_words = collections.Counter(w for seg in _re.findall(r'xml:lang="glb">\s*<seg>(.*?)</seg>', _tmx, _re.S)
                             for w in B.WORD_RE.findall(_re.sub(r"<[^>]+>", " ", seg).lower()))
_parses = B.load_parses()
_coda, _medial = collections.Counter(), collections.Counter()
for w, n in _words.most_common(COMMON_N):
    for e in B.word_elements(w, _parses)[0]:
        if e[0] == "B":
            if e[4]:
                _coda[e[4]] += n
            if e[2]:
                _medial[e[2]] += n


def reduced_set(counts):
    total, acc, out = sum(counts.values()), 0, []
    for k, v in counts.most_common():
        if acc >= REDUCED_COVERAGE * total:
            break
        out.append(k)
        acc += v
    return out


REDUCED_CODAS, REDUCED_MEDIALS = reduced_set(_coda), reduced_set(_medial)
CODAS = ranked("final")
print("reduced codas", REDUCED_CODAS, dict(_coda), "| reduced medials", REDUCED_MEDIALS, dict(_medial), flush=True)
passage = S.passage_text()
parses = B.load_parses()
sample_words = passage.split()[:14]

# ---------------- sampling the design space of letter spirits (user) ----------------
# A spirit = stroke inventory x node frame x joining rule x mixing rule x style costs x cell proportions.
# PREVIEW_SAMPLES spirits are drawn at random (seeded); each builds its alphabet greedily and is scored:
#   misses      letters left without a distinct shape (fallbacks), the dominant term
#   simplicity  frequency-weighted stroke cost of consonants and vowel signs
#   coherence   description length of the alphabet in stroke types (sum over letters of log2 of the number
#               of stroke types the alphabet uses): fewer shared parts = more spirit (Letter Spirit)
#   width       cell width (passage area)
# The best PREVIEW_SHOW go on the sheet with their parameters; the four hand-made grammars are included.
SAMPLES = int(os.environ.get("PREVIEW_SAMPLES", 24))
SHOW = int(os.environ.get("PREVIEW_SHOW", 5))
rng = np.random.default_rng(int(os.environ.get("PREVIEW_SEED", 7)))
INVENTORY = ["vertical", "horizontal", "diagonal", "bowl", "sweep", "hook", "circle"]
FRAMES = {"3x3": [(x, y) for y in (0, .5, 1) for x in (0, .5, 1)],
          "2x3": [(x, y) for y in (0, .5, 1) for x in (0, 1)],
          "3x4": [(x, y) for y in (0, 1 / 3, 2 / 3, 1) for x in (0, .5, 1)]}


def sample_spirit():
    while True:
        inv = {k for k in INVENTORY if rng.random() < .5}
        if inv & {"vertical", "diagonal", "sweep", "bowl", "hook", "circle"} and len(inv) >= 2:
            break
    frame = str(rng.choice(list(FRAMES)))
    return {"lines": inv & {"vertical", "horizontal", "diagonal"}, "arcs": inv & {"bowl", "sweep", "circle"},
            "headline": bool(rng.random() < .3),
            "hooks": "hook" in inv, "frame": frame, "nodes": FRAMES[frame],
            "cross": bool(rng.random() < .5), "no_mixing": bool(rng.random() < .5),
            "curve_cost": float(rng.choice([0., .3, .8])), "second_cost": float(rng.choice([.3, .6, 1.2])),
            "cw": int(rng.choice([7, 9, 11])), "mh": int(rng.choice([4, 5, 6]))}


def describe(g):
    inv = sorted(g["lines"] | g["arcs"] | ({"hook"} if g.get("hooks") else set()))
    return (f"{'+'.join(inv)}{' | headline' if g.get('headline') else ''} | frame {g.get('frame', '3x3')} | {'crossings' if g.get('cross', True) else 'no crossings'}"
            f" | {'no mixing' if g.get('no_mixing') else 'mixing'} | curve {g.get('curve_cost', .3)} second "
            f"{g.get('second_cost', .6)} | cell {g.get('cw', CW)}x{CH}, marks {g.get('mh', MH)} px")


def ink_crop(img):
    """Columns that carry ink (signs and coda forms take only their own width)."""
    cols = np.nonzero(img.any(0))[0]
    return img[:, cols[0]:cols[-1] + 1] if len(cols) else img[:, :1]


def sample_line(cons, vow, g=None):
    """Sample text as a pixel image (Brahmic structure): vowel sign above the consonant; a frequent medial as
    its reduced sign below, a rare one as the subjoined consonant; a frequent coda as its reduced sign beside
    the consonant, a rare one as its coda allomorph; a cluster consonant with the virama (dummy vowel)."""
    global CW, MH
    if g:
        CW, MH = g.get("cw", 9), g.get("mh", 5)
    top, body, low = MH + 1, CH, MH + 1
    H = top + body + low
    cols = []
    for word in sample_words:
        cols += word_cols(word, cons, vow, g, H, top, body) + [np.zeros((H, 5))]
    return np.concatenate(cols, 1)


def word_cols(word, cons, vow, g, H, top, body):
    """Pixel columns of one word in the Brahmic structure (see sample_line)."""
    cols = []
    if True:
        for e in B.word_elements(word.lower().strip('.,;:!?"'), parses)[0]:
            if e[0] == "|":
                cols.append(np.zeros((H, 1)))
                continue
            if e[0] == "H":
                onset, med, vw, fin = e[1], "", VIRAMA, ""
            else:
                _, onset, med, vw, fin = e
            # sign layout (user: no white space; least eye movement): the spirit's searched layout g["_layout"]
            # puts a reduced coda sign beside the consonant or in the subjoined band (next to the medial sign
            # when both fit), and a full coda allomorph beside (half width) or stacked below (the consonant
            # squashed into the band, a conjunct); signs and forms take only their ink width
            L = g.get("_layout", {"coda_sign": "below", "coda_form": "beside"})
            red_c = fin in g["_red_coda"]
            med_img = None
            if med and med in g["_red_med"]:
                med_img = ink_crop(g["_red_med"][med][1])
            elif med and med in cons:
                med_img = raster(cons[med][0][0], CW, MH)
            med_w = med_img.shape[1] if med_img is not None else 0
            coda_img, place = None, None
            vow_img = ink_crop(vow[vw][1]) if vw in vow else None
            vow_w = vow_img.shape[1] if vow_img is not None else 0
            if fin and red_c:
                coda_img = ink_crop(g["_red_coda"][fin][1])
                if L["coda_sign"] == "below":
                    place = "below" if med_w == 0 or med_w + 1 + coda_img.shape[1] <= CW else "beside"
                elif L["coda_sign"] == "above":                           # anusvara-like, right of the vowel sign
                    place = "above" if vow_w + 1 + coda_img.shape[1] <= CW else "beside"
                else:
                    place = "beside"
            elif fin and fin in cons:
                if L["coda_form"] == "below" and med_w == 0:
                    coda_img, place = ink_crop(raster(cons[fin][0][0], CW, MH)), "below"
                elif fin in g["_coda_forms"]:
                    coda_img, place = ink_crop(g["_coda_forms"][fin]), "beside"
            w = CW + (coda_img.shape[1] + 1 if place == "beside" else 0)
            cell = np.zeros((H, w))
            if onset in cons:
                cell[top:top + body, :CW] = cons[onset][1]
            elif not onset and vw:
                cell[top + body // 2 - 1: top + body // 2 + 1, CW // 2 - 1: CW // 2 + 1] = 1   # lone-vowel carrier
            if vw in vow:
                mk = vow_img if place == "above" else vow[vw][1]                 # left-aligned when sharing the band
                cell[:mk.shape[0], :mk.shape[1]] = np.maximum(cell[:mk.shape[0], :mk.shape[1]], mk)
            band = top + body + 1
            if med_img is not None:
                cell[band:band + med_img.shape[0], :med_w] = med_img[:H - band]
            if coda_img is not None:
                ch_, cw_ = coda_img.shape
                if place == "below":
                    cell[band:band + ch_, CW - cw_:CW] = np.maximum(cell[band:band + ch_, CW - cw_:CW], coda_img[:H - band])
                elif place == "above":
                    cell[:ch_, CW - cw_:CW] = np.maximum(cell[:ch_, CW - cw_:CW], coda_img)
                elif red_c:
                    y0 = top + (body - ch_) // 2
                    cell[y0:y0 + ch_, CW + 1:CW + 1 + cw_] = coda_img
                else:
                    cell[top:top + ch_, CW + 1:CW + 1 + cw_] = coda_img
            cols += [cell, np.zeros((H, 1))]
    return cols[:-1] if cols else [np.zeros((H, 1))]


CODA_W = 5                      # half-width coda forms and reduced coda signs
EYE_W = 5.                      # weight of the eye-movement ratio in the spirit ranking
VERT_W = float(os.environ.get("PREVIEW_VERT_W", 4.))   # px of width per px of height beyond a Latin line
COMMON_WORDS = _words.most_common(COMMON_N)
_latin_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16 * 8)
_asc, _desc = _latin_font.getmetrics()
LATIN_LINE_PX = (_asc + _desc) / 8                       # Latin ascender-to-descender at 16 px/em
LATIN_WORD_PX = sum(n * _latin_font.getlength(w_) / 8 for w_, n in COMMON_WORDS) / sum(n for _, n in COMMON_WORDS)


def coda_allomorphs(cons):
    """Coda allomorphs of the native codas, derived from each consonant by ONE rule (user: a set of coda
    allomorphs): squash the whole letter to half width, or keep its first stroke; the rule leaving the codas
    most distinct (fewest confusable pairs, then simplest) is chosen."""
    best = None
    for rule in ("squash", "first stroke"):
        forms = {}
        for x in CODAS:
            if x not in cons:
                continue
            lines = cons[x][0][0]
            if rule == "first stroke":
                body = [l for l in lines if l[0][1] > 0 or l[-1][1] > 0] or lines   # not the headline
                lines = body[-1:] if len(body) > 1 else body
            forms[x] = views(lines, CODA_W, CH)
        clash = sum(distinct(forms[a], forms[b]) > EPS_PAIR for i, a in enumerate(forms) for b in list(forms)[i + 1:])
        ink = sum(v["design"].sum() for v in forms.values())
        if best is None or (clash, ink) < best[0]:
            best = ((clash, ink), {k: v["design"] for k, v in forms.items()}, rule)
    return best[1], f"{best[2]} ({best[0][0]} confusable pairs)"


def build(g):
    global CW, MH
    CW, MH = g.get("cw", 9), g.get("mh", 5)
    cands = letters(g)
    if len(cands) < 5:
        return None
    cons, miss_c = greedy(cands, consonants, CW, CH)
    vow, miss_v = greedy(marks(g), vowels, CW, MH)
    g["_coda_forms"], g["_coda_rule"] = coda_allomorphs(cons)
    g["_red_coda"], _ = greedy(marks(g), REDUCED_CODAS, CODA_W, MH)
    g["_red_med"], _ = greedy(marks(g), REDUCED_MEDIALS, CW, MH)
    rc, rv = stats["rates_per_block"]["onset"], _vr
    simp = sum(rc[x] * cons[x][0][1] for x in cons) / sum(rc[x] for x in cons) \
        + sum(rv[x] * vow[x][0][1] for x in vow) / sum(rv[x] for x in vow)
    types = {n.split("(")[0] for x in cons for n in cons[x][0][2]}
    coherence = len(cons) * math.log2(max(2, len(types)))
    fallbacks = sum(1 for x in consonants if x not in cons) + len(miss_c) + len(miss_v)
    # least eye movement to scan a word (user): the fixations a word needs grow with its extent at reading
    # size. The perceptual span is wide along the line (about 3-4 letters left, 14-15 right: McConkie &
    # Rayner) but takes in little beyond the line vertically (Pollatsek et al. 1993), so stacking helps only
    # while the word stays within a line's height (user: too much stacking means up-and-down movement).
    # Cost of a word = ink width + VERT_W x ink height beyond the Latin line (ascender to descender at
    # 16 px/em); token-weighted over the COMMON_N most frequent words, over the same words in Latin letters.
    # the sign layout is searched too (user): every combination of reduced-coda-sign and coda-form
    # placement (reduced coda sign below, beside, or above right of the vowel sign like an anusvara) is laid
    # out over the common words and the one with the least eye movement is kept
    top, body = MH + 1, CH
    H = top + body + MH + 1
    tot = sum(n for _, n in COMMON_WORDS)
    best = None
    for cs in ("below", "beside", "above"):
        for cf in ("beside", "below"):
            g["_layout"] = {"coda_sign": cs, "coda_form": cf}
            cost = 0.
            for w_, n in COMMON_WORDS:
                img = np.concatenate(word_cols(w_, cons, vow, g, H, top, body), 1)
                rows_, cols_ = np.nonzero(img.any(1))[0], np.nonzero(img.any(0))[0]
                if len(rows_):
                    ink_h, ink_w = rows_[-1] - rows_[0] + 1, cols_[-1] - cols_[0] + 1
                    cost += n * (ink_w + VERT_W * max(0, ink_h - LATIN_LINE_PX))
            if best is None or cost < best[0]:
                best = (cost, dict(g["_layout"]))
    g["_layout"] = best[1]
    width = best[0] / tot
    score = {"misses": fallbacks + FALLBACKS.pop(id(g), 0), "simplicity": round(simp, 2),
             "coherence_bits": round(coherence, 1), "eye_movement_vs_latin": round(width / LATIN_WORD_PX, 3),
             "word_px": round(width, 1), "layout": g["_layout"]}
    return cons, vow, score


FALLBACKS = {}
_greedy = greedy


def greedy(cands, order, w, h, _g=None):                                   # count closest-fallbacks per spirit
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = _greedy(cands, order, w, h)
    n = buf.getvalue().count("fallback")
    FALLBACKS[CURRENT[0]] = FALLBACKS.get(CURRENT[0], 0) + n
    return res


CURRENT = [None]
spirits = [(name, dict(g, cw=9, mh=5)) for name, g in GRAMMARS.items()] + \
          [(f"sampled spirit {k + 1}", sample_spirit()) for k in range(SAMPLES)]
results = []
for name, g in spirits:
    CURRENT[0] = id(g)
    out = build(g)
    if out is None:
        continue
    cons, vow, score = out
    total = 10 * score["misses"] + score["simplicity"] + .02 * score["coherence_bits"] + EYE_W * score["eye_movement_vs_latin"]
    results.append((total, name, g, cons, vow, score))
    print(f"{name:34} {score}  -> {total:.2f}   {describe(g)}", flush=True)
results.sort(key=lambda r: r[0])
with open(os.path.join(OUT, "grammar_preview.json"), "w", encoding="utf8") as fh:
    json.dump([{"name": n, "total": t, "score": sc, "spirit": describe(g)} for t, n, g, _, _, sc in results],
              fh, ensure_ascii=False, indent=1)
Z = 4                                                                      # magnification of the key rows
font = ImageFont.load_default(size=14)
rows = []
ALWAYS = ("Hangul-like", "Brahmic-like")                    # always shown next to the best sampled spirits
shown = results[:SHOW - len(ALWAYS)]
shown += [r for r in results if r[1].startswith(ALWAYS) and r not in shown]
for total, name, g, cons, vow, score in shown:
    rows.append((f"{name}: {describe(g)}  | misses {score['misses']}, simplicity {score['simplicity']}, "
                 f"coherence {score['coherence_bits']} bits, eye movement {score['eye_movement_vs_latin']}x Latin "
                 f"(coda sign {g['_layout']['coda_sign']}, coda form {g['_layout']['coda_form']})",
                 g, cons, vow))


def glyph_pixels(lines, w, h):
    return raster(lines, w, h)


samples = [sample_line(c, v, g) for _, g, c, v in rows]
width = max(120 + len(consonants) * (11 + 3) * Z, 120 + max(s.shape[1] for s in samples) * 2, 1400) + 20
row_h = (CH + 22) * Z * 2 + (6 + 20) * Z * 3 + 3 * (6 * 2 + CH + 2) + 120
sheet = Image.new("RGB", (width, row_h * len(rows) + 20), (252, 250, 245))
d = ImageDraw.Draw(sheet)


def paste_pixels(img, x0, y0, z):
    for yy, xx in zip(*np.nonzero(img)):
        d.rectangle([x0 + xx * z, y0 + yy * z, x0 + xx * z + z - 1, y0 + yy * z + z - 1], fill=(20, 20, 20))


y = 10
for (gname, g, cons, vow), sample in zip(rows, samples):
    CW, MH = g.get("cw", 9), g.get("mh", 5)
    d.text((10, y), gname, fill=(20, 20, 20), font=font)
    y += 22
    for i, x in enumerate(consonants):
        X = 120 + i * (CW + 3) * Z
        d.rectangle([X - 1, y - 1, X + CW * Z, y + CH * Z], outline=(225, 220, 210))
        if x in cons:
            paste_pixels(cons[x][1], X, y, Z)
        d.text((X + CW * Z // 2 - 4, y + CH * Z + 2), x, fill=(150, 40, 40), font=font)
    d.text((10, y + 10), "consonants\nby frequency", fill=(110, 110, 110), font=font)
    y += CH * Z + 22
    for i, x in enumerate(vowels):
        X = 120 + i * (CW + 3) * Z
        d.rectangle([X - 1, y - 1, X + MW * Z, y + MH * Z], outline=(225, 220, 210))
        if x in vow:
            paste_pixels(vow[x][1], X, y, Z)
        d.text((X + MW * Z // 2 - 4, y + MH * Z + 2), x, fill=(150, 40, 40), font=font)
    d.text((10, y), "vowel signs\n(∅ = virama)", fill=(110, 110, 110), font=font)
    y += MH * Z + 22
    X = 120
    d.text((10, y), "coda forms\n" + g["_coda_rule"].split(" (")[0], fill=(110, 110, 110), font=font)
    for x in CODAS:
        if x in g["_coda_forms"]:
            img = g["_coda_forms"][x]
            paste_pixels(img, X, y, Z)
            d.text((X + 4, y + CH * Z + 2), x, fill=(150, 40, 40), font=font)
            X += (CODA_W + 3) * Z
    X += 40
    d.text((X, y), "reduced coda signs", fill=(110, 110, 110), font=font)
    X += 150
    for x in REDUCED_CODAS:
        if x in g["_red_coda"]:
            paste_pixels(g["_red_coda"][x][1], X, y, Z)
            d.text((X + 4, y + MH * Z + 2), x, fill=(150, 40, 40), font=font)
            X += (CODA_W + 3) * Z
    X += 40
    d.text((X, y), "reduced medial signs", fill=(110, 110, 110), font=font)
    X += 160
    for x in REDUCED_MEDIALS:
        if x in g["_red_med"]:
            paste_pixels(g["_red_med"][x][1], X, y, Z)
            d.text((X + 4, y + MH * Z + 2), x, fill=(150, 40, 40), font=font)
            X += (CW + 3) * Z
    y += CH * Z + 26
    d.text((10, y), "sample x2", fill=(110, 110, 110), font=font)
    paste_pixels(sample, 120, y, 2)
    y += sample.shape[0] * 2 + 6
    d.text((10, y), "actual size", fill=(110, 110, 110), font=font)
    paste_pixels(sample, 120, y, 1)
    y += sample.shape[0] + 30
sheet = sheet.crop((0, 0, width, y))
sheet.save(os.path.join(OUT, "grammar_preview.png"))
print("wrote", os.path.join(OUT, "grammar_preview.png"), "| sample:", " ".join(sample_words))
