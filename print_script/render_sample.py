# Render a Doxo passage in the optimised Globasa block script (print_script/out/assignment.json).
# Rongorongo boustrophedon: every second line is the same layout turned 180 degrees as a whole.
# Separation levels: word space; hyphenated compounds get the separator mark; affix and root boundaries
# (and the two roots of a solid compound) an extra hairline gap; proper nouns a name line underneath.
# Punctuation and the separator are a separate visual language (user): solid filled shapes, where
# letters are thin strokes; centred on the line's middle and no mark a 180-degree turn of another.
# Writes print_script/out/sample.png (with the Latin text) and print_script/out/key.png (glyph table).
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B

OUT = os.path.join(B.ROOT, "print_script", "out")
CACHE = os.path.join(B.ROOT, "print_script", "cache")
SOURCE = "Fabula fal Esopo"          # x-context of the TMX passage
SENTENCES = 6
BLOCK_PX = 40                        # one block
SUPERSAMPLE = 3
LINE_BLOCKS = 18                     # line width in blocks
BLOCK_GAP = .06                      # between blocks, in blocks
HAIRLINE = .10                       # extra gap at affix and root boundaries
WORD_SPACE = .55
HALF_WIDTH = .5
LINE_GAP = .25
MARGIN = .12                         # above and below the blocks of each line (name line sits in it)
NAME_LINE = .04                      # thickness of the proper-name line, in blocks
INK, PAPER = (20, 20, 20), (252, 250, 245)
TOKEN_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|[.,;:!?«»\"“”()—–]")
# filled marks (first draft): name -> (width in blocks, [(kind, x0, y0, x1, y1 or points)]) in a box
# of that width x 1 block, y down; kinds: poly (points), disc and rect (bounding box)
MARKS = {
    "hyphen": (.30, [("poly", [(.15, .38), (.27, .5), (.15, .62), (.03, .5)])]),      # diamond
    ".":      (.30, [("rect", .07, .41, .23, .59)]),                                   # square
    ",":      (.26, [("disc", .06, .43, .20, .57)]),                                   # small disc
    ":":      (.26, [("disc", .06, .28, .20, .42), ("disc", .06, .58, .20, .72)]),
    ";":      (.26, [("disc", .06, .28, .20, .42), ("rect", .07, .59, .19, .71)]),
    "?":      (.34, [("poly", [(.17, .36), (.31, .62), (.03, .62)])]),                 # triangle
    "!":      (.24, [("rect", .07, .28, .17, .72)]),                                   # tall bar
    "dash":   (.70, [("rect", .06, .45, .64, .55)]),                                   # long bar
    "open":   (.30, [("poly", [(.04, .5), (.26, .36), (.26, .64)])]),                  # ◀ wedge
    "close":  (.30, [("poly", [(.26, .5), (.04, .36), (.04, .64)])]),                  # ▶ wedge
    "(":      (.28, [("pie", .04, .32, .40, .68, 90, 270)]),                           # ◖ half disc
    ")":      (.28, [("pie", -.12, .32, .24, .68, 270, 90)]),                          # ◗ half disc
}
MARK_OF = {"—": "dash", "–": "dash", "«": "open", "“": "open", "»": "close", "”": "close"}


def draw_mark(draw, name, x0, y0, s):
    """Filled mark `name` with its box's top-left at (x0, y0), block size s px."""
    for kind, *g in MARKS[name][1]:
        if kind == "poly":
            draw.polygon([(x0 + x * s, y0 + y * s) for x, y in g[0]], fill=INK)
        elif kind == "pie":
            draw.pieslice([x0 + g[0] * s, y0 + g[1] * s, x0 + g[2] * s, y0 + g[3] * s], g[4], g[5], fill=INK)
        else:
            box = [x0 + g[0] * s, y0 + g[1] * s, x0 + g[2] * s, y0 + g[3] * s]
            (draw.ellipse if kind == "disc" else draw.rectangle)(box, fill=INK)

assign = json.load(open(os.path.join(OUT, "assignment.json"), encoding="utf8"))["slots"]
meta = json.load(open(os.path.join(CACHE, "pool.json"), encoding="utf8"))
boxes, pen = meta["params"]["boxes"], meta["params"]["pen"]
# with a searched layout (glyph_lib PRINT_SCRIPT_LAYOUT), glyphs sit at the layout's real zone positions
# (less half the gutter on each side) and a block advances by the layout's cell width
LAYOUT = meta["params"].get("layout")
CELL = LAYOUT["cell_width"] if LAYOUT else 1.
LINEAR = bool(LAYOUT) and LAYOUT.get("family") == "linear"   # parts as letters in a row
LETTER_GAP = .04                     # extra gap between the letters of a linear layout, in em
SLOT_ORDER = ("onset", "medial", "vowel", "final")
if LAYOUT:
    _g = LAYOUT["gutter"] / 2
    boxes = dict(boxes, **{p: (x0 + _g, y0 + _g, x1 - _g, y1 - _g) for p, (x0, y0, x1, y1) in LAYOUT["zones"].items()})
parses = B.load_parses()
with open(os.path.join(B.ROOT, "word-list.csv"), encoding="utf-8") as fh:
    import csv
    proper_lexicon = {r["Word"].lower() for r in csv.DictReader(fh) if r["Word"][:1].isupper()}

tmx = open(os.path.join(B.ROOT, "Doxo_passages.tmx"), encoding="utf8").read()
text = []
for tu in re.findall(r"<tu\b.*?</tu>", tmx, re.S):
    ctx = re.search(r'x-context">(.*?)<', tu)
    seg = re.search(r'xml:lang="glb">\s*<seg>(.*?)</seg>', tu, re.S)
    if seg and ctx and ctx[1].startswith(SOURCE):
        text.append(re.sub(r"<[^>]+>", " ", seg[1]).strip())
    if len(text) == SENTENCES:
        break
del tmx
latin = " ".join(text)


def glyph_lines(draw, slot, sym, x0, y0, s, w_block=1.):
    """Draw the glyph of sym in its slot box; block origin (x0, y0), block size s px."""
    lines = meta["polylines"][assign[slot]["glyphs"][sym]["shape"]]
    bx0, by0, bx1, by1 = boxes[slot]
    k = w_block if slot == "half" else 1
    def pt(p):
        return x0 + (bx0 * k + p[0] * (bx1 - bx0) * k) * s, y0 + (by0 + p[1] * (by1 - by0)) * s
    r = pen * s / 2
    for line in lines:
        pts = [pt(p) for p in line]
        if len(pts) == 1:
            x, y = pts[0]
            draw.ellipse([x - r * 1.3, y - r * 1.3, x + r * 1.3, y + r * 1.3], fill=INK)
            continue
        draw.line(pts, fill=INK, width=max(1, round(2 * r)), joint="curve")
        for x, y in (pts[0], pts[-1]):
            draw.ellipse([x - r, y - r, x + r, y + r], fill=INK)


def block_width(e):
    """Advance of one syllable: the cell, or in a linear layout the present parts in a row."""
    if not LINEAR:
        return CELL
    return sum(boxes[p][2] - boxes[p][0] + LETTER_GAP for p, sym in zip(SLOT_ORDER, e[1:]) if sym)


def layout(tokens):
    """[(width_blocks, kind, payload)] per token, kinds: word, punct."""
    items, sentence_start, quote_open = [], True, False
    for t in tokens:
        if not t[0].isalpha():
            if t == '"':                    # straight quotes alternate opening and closing
                name, quote_open = ("close" if quote_open else "open"), not quote_open
            else:
                name = MARK_OF.get(t, t)
            items.append((MARKS[name][0], "punct", name))
            sentence_start = t in ".!?"
            continue
        low = t.lower()
        proper = low in proper_lexicon or (t[0].isupper() and not sentence_start)
        els, _ = B.word_elements(low, parses)
        width = 0.
        for e in els:
            width += block_width(e) + BLOCK_GAP if e[0] == "B" else HALF_WIDTH + BLOCK_GAP if e[0] == "H" else \
                (MARKS["hyphen"][0] + BLOCK_GAP if e[1] == "hyphen" else HAIRLINE)
        items.append((width, "word", (els, proper)))
        sentence_start = False
    return items


def draw_line(items, s):
    width = sum(w for w, _, _ in items) + WORD_SPACE * len(items)
    # equal margins above and below, so a line turned 180 degrees keeps the same spacing
    img = Image.new("RGB", (int((width + 1) * s), int((1 + 2 * MARGIN) * s)), PAPER)
    d = ImageDraw.Draw(img)
    x = .5 * s
    top = MARGIN * s
    for w, kind, payload in items:
        if kind == "punct":
            x -= WORD_SPACE * .6 * s        # marks sit close to the word before them
            draw_mark(d, payload, x, top, s)
            x += (w + WORD_SPACE) * s
            continue
        els, proper = payload
        start = x
        for e in els:
            if e[0] == "B" and LINEAR:
                cx = x
                for slot, sym in zip(SLOT_ORDER, e[1:]):
                    if sym:                              # box's left edge at the current position
                        glyph_lines(d, slot, sym, cx - boxes[slot][0] * s, top, s)
                        cx += (boxes[slot][2] - boxes[slot][0] + LETTER_GAP) * s
                x += (block_width(e) + BLOCK_GAP) * s
            elif e[0] == "B":
                for slot, sym in zip(SLOT_ORDER, e[1:]):
                    if sym:
                        glyph_lines(d, slot, sym, x, top, s)
                x += (CELL + BLOCK_GAP) * s
            elif e[0] == "H":
                glyph_lines(d, "half", e[1], x, top, s, HALF_WIDTH)
                x += (HALF_WIDTH + BLOCK_GAP) * s
            elif e[1] == "hyphen":
                draw_mark(d, "hyphen", x, top, s)
                x += (MARKS["hyphen"][0] + BLOCK_GAP) * s
            else:
                x += HAIRLINE * s
        if proper:
            y = top + 1.04 * s
            d.rectangle([start, y, x - BLOCK_GAP * s, y + NAME_LINE * s], fill=INK)
        x += WORD_SPACE * s
    return img


s = BLOCK_PX * SUPERSAMPLE
items = layout(TOKEN_RE.findall(latin))
lines, cur, cur_w = [], [], 0.
for it in items:
    if cur and cur_w + it[0] + WORD_SPACE > LINE_BLOCKS:
        lines.append(cur)
        cur, cur_w = [], 0.
    cur.append(it)
    cur_w += it[0] + WORD_SPACE
lines.append(cur)
rendered = [draw_line(l, s) for l in lines]
rendered = [im.rotate(180) if i % 2 else im for i, im in enumerate(rendered)]   # rongorongo order
W = max(im.width for im in rendered)
page = Image.new("RGB", (W, int(sum(im.height for im in rendered) + LINE_GAP * s * len(rendered))), PAPER)
y = 0
for i, im in enumerate(rendered):
    page.paste(im, (W - im.width if i % 2 else 0, y))      # rotated lines start at the right edge
    y += im.height + int(LINE_GAP * s)
page = page.resize((page.width // SUPERSAMPLE, page.height // SUPERSAMPLE), Image.LANCZOS)
cap_font = ImageFont.load_default(size=13)
words = latin.split()
cap_lines, cur = [], ""
for w in words:
    if len(cur) + len(w) > 110:
        cap_lines.append(cur)
        cur = ""
    cur += w + " "
cap_lines.append(cur)
final = Image.new("RGB", (max(page.width, 820), page.height + 30 + 17 * len(cap_lines)), PAPER)
final.paste(page, (0, 0))
dd = ImageDraw.Draw(final)
for i, l in enumerate(cap_lines):
    dd.text((10, page.height + 20 + 17 * i), l, fill=(90, 90, 90), font=cap_font)
os.makedirs(OUT, exist_ok=True)
final.save(os.path.join(OUT, "sample.png"))

# ---- key: every symbol per slot ----
ks = 3 * BLOCK_PX
font = ImageFont.load_default(size=int(.28 * ks))
rows = list(assign)
cols = max(len(assign[r]["glyphs"]) for r in rows)
key = Image.new("RGB", (int((cols * 1.1 + 1.4) * ks), int((len(rows) + 1) * 1.5 * ks)), PAPER)
kd = ImageDraw.Draw(key)
for r, slot in enumerate(rows):
    y0 = r * 1.5 * ks
    kd.text((8, y0 + .35 * ks), slot, fill=INK, font=font)
    syms = sorted(assign[slot]["glyphs"], key=lambda k: -(assign[slot]["glyphs"][k]["rate"] or 0))
    for c, sym in enumerate(sym for sym in syms if sym != "∅"):
        x0 = (1.4 + c * 1.1) * ks
        kd.rectangle([x0, y0, x0 + ks * (HALF_WIDTH if slot == "half" else 1), y0 + ks], outline=(215, 210, 200))
        glyph_lines(kd, slot, sym, x0, y0, ks, HALF_WIDTH)
        kd.text((x0 + .05 * ks, y0 + 1.02 * ks), sym, fill=(150, 40, 40), font=font)
y0 = len(rows) * 1.5 * ks
kd.text((8, y0 + .35 * ks), "marks", fill=INK, font=font)
for c, name in enumerate(MARKS):
    x0 = (1.4 + c * 1.1) * ks
    kd.rectangle([x0, y0, x0 + ks * MARKS[name][0], y0 + ks], outline=(215, 210, 200))
    draw_mark(kd, name, x0, y0, ks)
    kd.text((x0 + .05 * ks, y0 + 1.02 * ks), name if len(name) > 1 else repr(name)[1:-1], fill=(150, 40, 40),
            font=font)
key = key.resize((key.width // 2, key.height // 2), Image.LANCZOS)
key.save(os.path.join(OUT, "key.png"))
print("wrote", os.path.join(OUT, "sample.png"), "and key.png;", len(lines), "lines")
