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


def blurred(img):
    return scipy.ndimage.gaussian_filter(np.pad(img, 3), EYE)


def confusion(a, b):
    """Pixel-reader confusion of two glyphs, upright and with either turned 180 degrees."""
    A, Bb = blurred(a), blurred(b)
    d = [np.linalg.norm(A - Bb), np.linalg.norm(A[::-1, ::-1] - Bb), np.linalg.norm(A - Bb[::-1, ::-1])]
    return sum(scipy.stats.norm.cdf(-x / (2 * NOISE)) for x in d)


CHARACTERISTIC = ("arc", "sweep", "hook", "circle")


def tier(names):
    """0: only the spirit's plain strokes; 1: uses a characteristic stroke (bowl, sweep, hook, circle)."""
    return int(any(n.startswith(CHARACTERISTIC) for n in names))


def greedy(cands, order, w, h):
    """Letters in order of frequency take the simplest candidate distinct from those already placed.
    The spirit's characteristic strokes are a FALLBACK (user): plain shapes first; a characteristic stroke
    only when no plain shape keeps the letter distinct from the more common letters, preferring a more
    common one-stroke letter plus one characteristic stroke (the featural pattern of Hangul ㄱ -> ㅋ)."""
    imgs = [raster(c[0], w, h) for c in cands]
    blank = np.zeros((h, w), dtype=np.float32)
    chosen, used = {}, set()
    names_of = [c[2] if isinstance(c[2], list) else [c[2]] for c in cands]
    for x in order:
        placed_single = {names_of[k][0] for k in chosen.values() if len(names_of[k]) == 1}
        by_cost = sorted(range(len(cands)), key=lambda k: (
            tier(names_of[k]),
            0 if tier(names_of[k]) and len(names_of[k]) == 2 and placed_single & set(names_of[k]) else 1,
            cands[k][1]))
        pick = None
        for k in by_cost:
            if k in used or not imgs[k].any():
                continue
            if confusion(imgs[k], blank) > EPS_PAIR:
                continue
            if all(confusion(imgs[k], imgs[j]) <= EPS_PAIR for j in chosen.values()):
                pick = k
                break
        if pick is None and len(used) == len(cands):                       # grammar exhausted
            print(f"    {x}: (fallback: the grammar has fewer shapes than letters; left blank)", flush=True)
            continue
        if pick is None:                                                   # closest, labelled
            pick = min((k for k in range(len(cands)) if k not in used),
                       key=lambda k: max([confusion(imgs[k], imgs[j]) for j in chosen.values()] or [0]))
            print(f"    {x}: (fallback: no candidate distinct enough; closest)", flush=True)
        chosen[x] = pick
        used.add(pick)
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
vowels = ranked("vowel")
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


def build(g):
    global CW, MH
    CW, MH = g.get("cw", 9), g.get("mh", 5)
    cands = letters(g)
    if len(cands) < 5:
        return None
    cons, miss_c = greedy(cands, consonants, CW, CH)
    vow, miss_v = greedy(marks(g), vowels, CW, MH)
    rc, rv = stats["rates_per_block"]["onset"], stats["rates_per_block"]["vowel"]
    simp = sum(rc[x] * cons[x][0][1] for x in cons) / sum(rc[x] for x in cons) \
        + sum(rv[x] * vow[x][0][1] for x in vow) / sum(rv[x] for x in vow)
    types = {n.split("(")[0] for x in cons for n in cons[x][0][2]}
    coherence = len(cons) * math.log2(max(2, len(types)))
    fallbacks = sum(1 for x in consonants if x not in cons) + len(miss_c) + len(miss_v)
    score = {"misses": fallbacks + FALLBACKS.pop(id(g), 0), "simplicity": round(simp, 2),
             "coherence_bits": round(coherence, 1), "width": CW}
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
    total = 10 * score["misses"] + score["simplicity"] + .02 * score["coherence_bits"] + .1 * score["width"]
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
shown = results[:SHOW - len(ALWAYS)] + [r for r in results if r[1].startswith(ALWAYS)]
for total, name, g, cons, vow, score in shown:
    rows.append((f"{name}: {describe(g)}  | misses {score['misses']}, simplicity {score['simplicity']}, "
                 f"coherence {score['coherence_bits']} bits", g, cons, vow))


def glyph_pixels(lines, w, h):
    return raster(lines, w, h)


def sample_line(cons, vow, g=None):
    """Sample text as a pixel image: vowel above the consonant, medial subjoined, final as a half form."""
    global CW, MH
    if g:
        CW, MH = g.get("cw", 9), g.get("mh", 5)
    top, body, low = MH + 1, CH, MH + 1
    H = top + body + low
    cols = []
    for word in sample_words:
        for e in B.word_elements(word.lower().strip('.,;:!?"'), parses)[0]:
            if e[0] == "|":
                cols.append(np.zeros((H, 1)))
                continue
            if e[0] == "H":
                onset, med, vw, fin = e[1], "", "", ""
            else:
                _, onset, med, vw, fin = e
            w = CW + (5 if fin else 0)
            cell = np.zeros((H, w))
            if onset in cons:
                cell[top:top + body, :CW] = cons[onset][1]
            elif not onset and vw:
                cell[top + body // 2 - 1: top + body // 2 + 1, CW // 2 - 1: CW // 2 + 1] = 1   # lone-vowel carrier
            if vw in vow:
                mk = vow[vw][1]
                cell[:mk.shape[0], :mk.shape[1]] = np.maximum(cell[:mk.shape[0], :mk.shape[1]], mk)
            if med and med in cons:
                cell[top + body + 1:, :CW] = raster(cons[med][0][0], CW, MH)
            if fin and fin in cons:
                cell[top:top + body, CW + 1:CW + 5] = raster(cons[fin][0][0], 4, CH)
            cols += [cell, np.zeros((H, 1))]
        cols.append(np.zeros((H, 5)))
    return np.concatenate(cols, 1)


samples = [sample_line(c, v, g) for _, g, c, v in rows]
width = max(120 + len(consonants) * (11 + 3) * Z, 120 + max(s.shape[1] for s in samples) * 2, 1400) + 20
row_h = (CH + 22) * Z + (6 + 20) * Z + 3 * (6 * 2 + CH + 2) + 70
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
    d.text((10, y), "vowel signs", fill=(110, 110, 110), font=font)
    y += MH * Z + 22
    d.text((10, y), "sample x2", fill=(110, 110, 110), font=font)
    paste_pixels(sample, 120, y, 2)
    y += sample.shape[0] * 2 + 6
    d.text((10, y), "actual size", fill=(110, 110, 110), font=font)
    paste_pixels(sample, 120, y, 1)
    y += sample.shape[0] + 30
sheet = sheet.crop((0, 0, width, y))
sheet.save(os.path.join(OUT, "grammar_preview.png"))
print("wrote", os.path.join(OUT, "grammar_preview.png"), "| sample:", " ".join(sample_words))
