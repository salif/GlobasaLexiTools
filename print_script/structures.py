# The underlying structure the pixel and SDF glyphs commit to (user: whether of blocks or baselines).
# A structure is a set of guide lines in em shared by every glyph, plus how text advances:
#   block:    a cell with vertical and horizontal guide lines (Hangul / Hanzi frame); every part's zone
#             lies between guide lines; one cell per syllable, a half cell for a half block.
#   baseline: horizontal guide lines only (top of the body band and the baseline; a Latin line); every
#             part is a letter on the body band with its own advance; absent parts take no width, and a
#             lone consonant (half block) is its first-consonant letter.
# At s px/em the guide lines are snapped to whole pixels FIRST (as hinted fonts snap baseline and
# x-height), then every zone, advance and the line pitch are read off the snapped lines, so all glyphs
# share the same pixel rows and columns at every size. Gutters and gaps are at least 1 px.
# block and baseline are the layout DP's finalists (out/finalists.json): the best square block and the
# smallest linear layout within the legibility budget.
#   brahmic:  a baseline family with Brahmic principles (user): the consonant body sits on the line; low-
#             choice parts do not take thin slots of their own in the row: the vowel sign sits above the
#             consonant (like Devanagari e/ai matras), the r/l/y/w medial is subjoined below it (like rakar
#             and subjoined ya/va), and the final is a half-width form at full body height beside it (like
#             a half or virama form of a consonant). Only the consonant (or the carrier of a lone vowel) and
#             the final take width in the line; bands above and below are line height, not width.
import json
import os
import re

import blockgram as B

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
PARTS = ("onset", "medial", "vowel", "final")
# spacing in em, as render_sample.py: gap between blocks or letters, word space, hairline at affix and
# root boundaries, the compound mark, punctuation (mean width of render_sample.MARKS)
SPACING = {"block_gap": .06, "letter_gap": .04, "word_space": .55, "hairline": .10, "hyphen": .30, "punct": .29}
PITCH = {"block": 1.6, "baseline": 1.35,       # line pitch per tradition (layout_search.py BLOCK/LINEAR_PITCH)
         "brahmic": 1.6}                          # 1.3125 em of bands + leading (Brahmic body text runs wide)
BRAHMIC_ZONES = {"vowel": (0., 0., .625, .3125),        # sign above the consonant
                 "onset": (0., .3125, .625, 1.),        # consonant body on the line
                 "final": (.625, .3125, 1., 1.),        # half-width final form at body height
                 "medial": (0., 1., .625, 1.3125)}      # subjoined below
WHY = {"block": "best square block (Hangul-like reference)", "baseline": "smallest area within the legibility budget"}


def load(kind):
    if kind == "brahmic":
        zones = dict(BRAHMIC_ZONES)
        xs = sorted({v for z in zones.values() for v in (z[0], z[2])})
        ys = sorted({v for z in zones.values() for v in (z[1], z[3])})
        return {"kind": kind, "zones_em": zones, "xlines": xs, "ylines": ys, "gutter": .0625,
                "cell_width": 1., "pitch": PITCH[kind], "style": "full"}
    fin = json.load(open(os.path.join(OUT, "finalists.json"), encoding="utf8"))
    lay = next(f["layout"] for f in fin if f["why"] == WHY[kind])
    zones = {p: tuple(lay["zones"][p]) for p in PARTS}
    xs = sorted({v for z in zones.values() for v in (z[0], z[2])})
    ys = sorted({v for z in zones.values() for v in (z[1], z[3])})
    return {"kind": kind, "zones_em": zones, "xlines": xs, "ylines": ys, "gutter": lay["gutter"],
            "cell_width": lay["cell_width"], "pitch": PITCH[kind], "style": lay["style"]}


def snap(st, px):
    """Pixel geometry at px px/em: guide lines rounded to whole pixels, zones between them less the
    gutter (>= 1 px), advances and pitch from the snapped lines."""
    X = {v: round(v * px) for v in st["xlines"]}
    Y = {v: round(v * px) for v in st["ylines"]}
    g = max(1, round(st["gutter"] * px))
    zones = {}
    for p, (x0, y0, x1, y1) in st["zones_em"].items():
        zones[p] = (X[x0], Y[y0], X[x1] - g, Y[y1] - g)            # ink box; the gutter sits right/below
    size = {p: (max(2, z[3] - z[1]), max(2, z[2] - z[0])) for p, z in zones.items()}
    adv = {p: X[st["zones_em"][p][2]] - X[st["zones_em"][p][0]] for p in PARTS}
    sp = {k: max(1, round(v * px)) for k, v in SPACING.items()}
    cell = X[st["xlines"][-1]] - X[st["xlines"][0]]
    return {"px": px, "zones": zones, "size": size, "advance": adv, "cell": cell, "half": max(2, round(cell / 2)),
            "pitch": round(st["pitch"] * px), "space": sp}


def element_width(st, geo, e):
    sp = geo["space"]
    if e[0] == "|":
        return sp["hyphen"] + sp["block_gap"] if e[1] == "hyphen" else sp["hairline"]
    if st["kind"] == "block":
        return (geo["cell"] if e[0] == "B" else geo["half"]) + sp["block_gap"]
    if e[0] == "H":
        return geo["advance"]["onset"] + sp["letter_gap"]
    if st["kind"] == "brahmic":                    # consonant (or lone-vowel carrier) + final; marks no width
        return geo["advance"]["onset"] + (geo["advance"]["final"] if e[4] else 0) + sp["letter_gap"]
    return sum(geo["advance"][p] + sp["letter_gap"] for p, sym in zip(PARTS, e[1:]) if sym)


def passage_text(source="Fabula fal Esopo", sentences=6):
    text = []
    tmx = open(os.path.join(B.ROOT, "Doxo_passages.tmx"), encoding="utf8").read()
    for tu in re.findall(r"<tu\b.*?</tu>", tmx, re.S):
        ctx = re.search(r'x-context">(.*?)<', tu)
        seg = re.search(r'xml:lang="glb">\s*<seg>(.*?)</seg>', tu, re.S)
        if seg and ctx and ctx[1].startswith(source):
            text.append(re.sub(r"<[^>]+>", " ", seg[1]).strip())
        if len(text) == sentences:
            break
    return " ".join(text)


def passage_pixels(st, px, passage, parses):
    """Screen pixels (width x line pitch) of the passage set in one long line at px px/em."""
    geo = snap(st, px)
    width = 0
    for tok in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*|[^\sA-Za-z]", passage):
        if not tok[0].isalpha():
            width += geo["space"]["punct"]
            continue
        width += sum(element_width(st, geo, e) for e in B.word_elements(tok.lower(), parses)[0])
        width += geo["space"]["word_space"]
    return width * geo["pitch"], width, geo["pitch"]
