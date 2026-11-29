# Coverage sheet: Katakana, Hiragana and Hangul letters spelled out in the print script's stroke
# vocabulary (glyph_lib.prim_points: lines, arcs, sweeps, hooks, ticks on the 3x3 node grid) and drawn by
# the same renderer, to show which strokes the generator can produce (user: be able to produce the
# strokes of Katakana, Hiragana and Hangul). Letters here are not limited to the search pool (more
# strokes, separate parts). A stroke the vocabulary lacks is listed as missing, never approximated
# silently. Nodes: 0 1 2 / 3 4 5 / 6 7 8 (top-left to bottom-right).
# Writes print_script/out/stroke_coverage.png and prints the missing strokes.
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyph_lib as GL

OUT = os.path.join(GL.B.ROOT, "print_script", "out")
INDEX = {p: i for i, p in enumerate(GL.PRIMS)}
FLIP = {"sA+": "sB-", "sA-": "sB+", "sB+": "sA-", "sB-": "sA+"}   # the same curve drawn the other way


def stroke(a, b, kind=0):
    """Polyline of one primitive; (a, b, kind) or its reverse; None when the vocabulary lacks it."""
    for p in ((a, b, kind), (b, a, FLIP.get(kind, kind) if isinstance(kind, str) else -kind if kind else 0)):
        if p in INDEX:
            return GL.POLY[INDEX[p]]
    return None


def path(*nodes):
    """Straight segments through grid nodes (two-step lines as two segments)."""
    out = []
    for a, b in zip(nodes, nodes[1:]):
        (ax, ay), (bx, by) = GL.NODES[a], GL.NODES[b]
        if max(abs(ax - bx), abs(ay - by)) > .5:            # two steps: through the middle node
            m = GL.NODES.index([(ax + bx) / 2, (ay + by) / 2]) if isinstance(GL.NODES[0], list) else \
                GL.NODES.index(((ax + bx) / 2, (ay + by) / 2))
            out += [(a, m, 0), (m, b, 0)]
        else:
            out.append((a, b, 0))
    return out


CIRCLE = [(1, 7, 180), (1, 7, -180)]
LETTERS = {
    "Katakana": {
        "ノ": [(2, 6, "sA+")],
        "ハ": [(1, 6, "sB-"), (5, 8, 0)],
        "シ": [(0, 0, "tk1"), (3, 3, "tk1"), (2, 6, "sB-")],
        "ツ": [(0, 0, "tk2"), (1, 1, "tk2"), (2, 6, "sA+")],
        "フ": path(0, 2) + [(2, 6, "sA+")],
        "ヒ": path(3, 5) + path(0, 6, 8),
        "カ": path(3, 5) + [(2, 8, "hk+"), (1, 6, "sB-")],
        "サ": path(3, 5) + path(1, 7) + [(2, 7, "sA+")],
        "ア": path(0, 2) + [(2, 4, "sA+"), (4, 6, "sB+")],
        "ル": [(0, 6, "sB-"), (2, 8, "hk-")],
    },
    "Hiragana": {
        "し": [(1, 8, "sB+")],
        "く": [(1, 3, 0), (3, 7, 0)],
        "い": [(0, 6, "hk-"), (2, 2, "tk2")],
        "こ": path(0, 2) + [(6, 8, "sB-")],
        "つ": [(3, 7, "sA+")],
        "り": [(0, 3, 0), (2, 6, "sA+")],
        "の": None,           # a spiral: not in the vocabulary
        "あ": None,           # loop through a crossing stroke: not in the vocabulary
    },
    "Hangul": {
        "ㄱ": path(0, 2, 8), "ㄴ": path(0, 6, 8), "ㄷ": path(2, 0, 6, 8),
        "ㄹ": path(0, 2, 5, 3, 6, 8), "ㅁ": path(0, 2, 8, 6, 0), "ㅂ": path(0, 6, 8, 2) + path(3, 5),
        "ㅅ": [(1, 6, "sB-"), (4, 8, 0)], "ㅇ": CIRCLE, "ㅈ": path(0, 2) + [(1, 6, "sB-"), (4, 8, 0)],
        "ㅊ": [(1, 1, "tk2")] + path(3, 5) + [(4, 6, 0), (4, 8, 0)], "ㅋ": path(0, 2, 8) + path(3, 5),
        "ㅌ": path(2, 0, 6, 8) + path(3, 5), "ㅍ": path(0, 2) + path(6, 8) + path(1, 7),
        "ㅎ": [(1, 1, "tk2")] + path(3, 5) + [(4, 7, 180), (4, 7, -180)],
    },
}

px = GL.PARAMS["px"] * 2
LABEL_FONTS = {"Katakana": "/usr/share/fonts/truetype/mplus/mplus-2c-medium.ttf",
               "Hiragana": "/usr/share/fonts/truetype/mplus/mplus-2c-medium.ttf",
               "Hangul": "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"}


def label_font(script):
    try:
        return ImageFont.truetype(LABEL_FONTS[script], 18)
    except OSError:                       # (fallback: no CJK font installed, labels show as boxes)
        return ImageFont.load_default(size=18)


font = ImageFont.load_default(size=16)
rows, missing = [], []
for script, letters in LETTERS.items():
    row = []
    for ch, spec in letters.items():
        lines = None
        if spec is not None:
            lines = [stroke(*p) for p in spec]
            if any(l is None for l in lines):
                missing += [f"{ch}: {p}" for p, l in zip(spec, lines) if l is None]
                lines = None
        row.append((ch, lines))
    rows.append((script, row))
cols = max(len(r) for _, r in rows)
sheet = Image.new("L", (110 + cols * (px + 14), len(rows) * (px + 34) + 10), 252)
d = ImageDraw.Draw(sheet)
box = (.12, .12, .88, .88)
for r, (script, row) in enumerate(rows):
    y = 5 + r * (px + 34)
    d.text((6, y + px // 2 - 8), script, fill=0, font=font)
    for c, (ch, lines) in enumerate(row):
        x = 110 + c * (px + 14)
        if lines:
            GL.PARAMS["px"], keep = px, GL.PARAMS["px"]
            img = GL.render([GL.segments_from_lines(lines, box, False)]).numpy()[0]
            GL.PARAMS["px"] = keep
            sheet.paste(Image.fromarray((255 - 255 * img).clip(0, 255).astype(np.uint8)), (x, y))
        else:
            d.rectangle([x, y, x + px, y + px], outline=180)
            d.text((x + 8, y + px // 2 - 8), "missing", fill=120, font=font)
        d.text((x + px // 2 - 9, y + px + 4), ch, fill=60, font=label_font(script))
os.makedirs(OUT, exist_ok=True)
sheet.save(os.path.join(OUT, "stroke_coverage.png"))
print("wrote", os.path.join(OUT, "stroke_coverage.png"))
print("letters drawn:", sum(1 for _, row in rows for _, l in row if l), "of", sum(len(row) for _, row in rows))
print("missing strokes:", missing or "none", "| not in the vocabulary: の あ (spirals, loops through strokes)")
