"""
Add Pepper & Carrot translations (episodes 1-12, ~35 languages) to the P&C units of the TMX
pair, read from the comic's own SVG pages. Purpose: many-language siblings for the Globasa
P&C text, so each Globasa word can be aligned with its translation in every language
(sense vetting from translation tables).

Source: the archived per-episode translation repos on GitHub, Deevad/peppercarrot_epNN_translation
(frozen November 2017, when the project moved to framagit, which this sandbox cannot reach).
Every language folder holds the same SVG pages with the text swapped, and the text elements
keep their ids, so a bubble is matched across languages by (page, element id):

  1. each TMX English unit is matched to one or more consecutive English text elements
     (normalised text, nearest unused match after the previous one: sound effects and
     signs the TMX leaves out are skipped);
  2. every other language contributes the elements with the same ids on the same page;
     a unit is skipped for a language when any id is missing or empty there, or when a
     sentence of 3+ words is left in English.

No positional or fuzzy fallback: a unit that can't be matched exactly is skipped and listed.
Languages already in a unit (from extend_tmx_pnc_multi.py's transcripts, 2018+) are kept,
with one exception: a text that is clearly not this unit's bubble (similarity < 0.6 to its
SVG text) but is another unit's (>= 0.8) was shifted by the old row-index matching, and is
replaced by this unit's SVG text. Rewordings and unexplained differences stay.
Constructed languages other than Esperanto (Ido, Lojban, Kotava) and Gallo (no ISO code)
are left out.

Like extend_tmx_christie.py, both TMX files are patched as text (TUs stay where they are,
only new <tuv> blocks are inserted before </tu>). Dry run by default; --write applies,
with backups. PNC_SVG_DIR (default /tmp/peppercarrot_svg) is cloned when missing.
"""
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from xml.sax.saxutils import escape, unescape

PNC_DIR = Path(os.environ.get("PNC_SVG_DIR", "/tmp/peppercarrot_svg"))
REPO = "https://github.com/Deevad/peppercarrot_ep{:02d}_translation.git"
EPISODES = range(1, 13)
TMX_FILES = ["Doxo_passages.tmx", "Doxo_passages_extended.tmx"]
BACKUP_DIR = "backups/pnc_svg_2026-11-29"
CONTEXT = "Pilpil ji Karote: Mon {}"

# P&C folder -> TMX language tag; None = left out
LANG_MAP = {"cn": "zh", "kr": "ko", "mx": "es-MX", "ph": "fil", "sz": "szl",
            "en": None, "go": None, "io": None, "jb": None, "kt": None}
NO_SPACE_LANGS = {"zh", "ja"}  # lines of a bubble join without a space

SVG = "{http://www.w3.org/2000/svg}"
SODIPODI_ROLE = "{http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd}role"
LINE_TAGS = {SVG + "flowPara", SVG + "tspan"}
TEXT_TAGS = {SVG + "text", SVG + "flowRoot"}
PAGE = re.compile(r"_E\d\d(P\d\d)?\.svg$")
NON_WORD = re.compile(r"[\W_]+")
IMAGE = re.compile(rb"<image\b[^>]*/>")
HYPHEN_BREAK = re.compile(r"\w-$")
TU_BLOCK = re.compile(r"<tu>.*?</tu>", re.S)
TU_CONTEXT = re.compile(r'<prop type="x-context">([^<]*)</prop>')
TUV = re.compile(r'<tuv xml:lang="([^"]+)">\s*<seg>(.*?)</seg>', re.S)


def fetch():
    PNC_DIR.mkdir(parents=True, exist_ok=True)
    for ep in EPISODES:
        dest = PNC_DIR / f"ep{ep:02d}"
        if not dest.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", REPO.format(ep), str(dest)],
                           check=True)


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return NON_WORD.sub(" ", text).strip()


def element_lines(el):
    children = [c for c in el if c.tag in LINE_TAGS]
    if el.tag == SVG + "text" and not any(c.get(SODIPODI_ROLE) == "line" for c in children):
        return ["".join(el.itertext())]
    return ["".join(c.itertext()) for c in children] or ["".join(el.itertext())]


def join_lines(lines, sep):
    """Bubble lines -> one text; a word hyphenated across a line break keeps its hyphen
    but no space (toverdrank-|wedstrijd -> toverdrank-wedstrijd)."""
    text = ""
    for line in lines:
        glue = "" if not text or HYPHEN_BREAK.search(text) and line[:1].isalpha() else sep
        text += glue + line
    return text


def page_texts(path, sep):
    """[(id, text)] of the page's text elements in document order."""
    out = []
    try:
        # some fa pages repeat attributes on <image>; images hold no text, so drop them
        root = ET.fromstring(IMAGE.sub(b"", path.read_bytes()))
    except ET.ParseError as e:
        broken.append(f"{path.parent.parent.name}/{path.parent.name}/{path.name}: {e}")
        return out
    for el in root.iter():
        if el.tag in TEXT_TAGS:
            lines = [" ".join(l.split()) for l in element_lines(el)]
            out.append((el.get("id"), join_lines([l for l in lines if l], sep)))
    return out


def page_order(name):
    m = PAGE.search(name)
    return (m.group(1) or "") if m else None


def episode_texts(ep):
    """{tmx_lang: {page: {id: text}}}, plus English as [(page, id, text)] in order."""
    by_lang, english = {}, []
    for folder in sorted(p for p in (PNC_DIR / f"ep{ep:02d}").iterdir() if p.is_dir()):
        code = folder.name
        if code.startswith(".") or code == "src":
            continue
        lang = LANG_MAP.get(code, code)
        if lang is None and code != "en":
            continue
        sep = "" if lang in NO_SPACE_LANGS else " "
        pages = {}
        for svg in sorted(folder.glob("*.svg"), key=lambda p: page_order(p.name) or ""):
            page = page_order(svg.name)
            if page is None:
                continue
            texts = page_texts(svg, sep)
            pages[page] = dict(texts)
            if code == "en":
                english += [(page, i, t) for i, t in texts if norm(t)]
        if code != "en":
            by_lang[lang] = pages
    return by_lang, english


def match_units(units, english, max_span=4):
    """TMX English texts -> [(page, [ids])] or None, nearest unused match after the cursor."""
    candidates = defaultdict(list)  # norm text -> [(start index, page, ids)]
    for i in range(len(english)):
        page = english[i][0]
        for k in range(1, max_span + 1):
            span = english[i:i + k]
            if len(span) < k or span[-1][0] != page:
                break
            candidates[norm(" ".join(t for _, _, t in span))].append((i, k, page, [x for _, x, _ in span]))
    used, cursor, out = set(), 0, []
    for en in units:
        options = [c for c in candidates.get(norm(en), [])
                   if not used.intersection(range(c[0], c[0] + c[1]))]
        if not options:
            out.append(None)
            continue
        best = min(options, key=lambda c: (c[0] < cursor, abs(c[0] - cursor)))
        used.update(range(best[0], best[0] + best[1]))
        cursor = best[0] + best[1]
        out.append((best[2], best[3]))
    return out


def translation(pages, page, ids, english_norm, sep):
    texts = [pages.get(page, {}).get(i) for i in ids]
    if any(not t or not norm(t) for t in texts):
        return None
    text = sep.join(texts)
    if norm(text) == english_norm and len(english_norm.split()) >= 3:
        return None  # left in English
    return text


def tu_units(text):
    """[(match object, context, {lang: seg})] for the P&C TUs of a TMX file."""
    out = []
    for m in TU_BLOCK.finditer(text):
        ctx = TU_CONTEXT.search(m.group(0))
        if ctx and ctx.group(1).startswith("Pilpil ji Karote: Mon "):
            segs = {l: unescape(s, {"&quot;": '"'}) for l, s in TUV.findall(m.group(0))}
            out.append((m, ctx.group(1), segs))
    return out


fetch()
broken = []  # SVG pages that don't parse (skipped for that language)
replacements = []  # (context, lang, en, old TMX text, SVG text), for the report
contents = {}
for path in TMX_FILES:
    with open(path, encoding="utf-8", newline="") as f:
        contents[path] = f.read()

# Translations per (context, English text, occurrence), shared by both files
new = {}
skipped, check = [], defaultdict(Counter)
for ep in EPISODES:
    context = CONTEXT.format(ep)
    by_lang, english = episode_texts(ep)
    units = [segs.get("en", "") for _, c, segs in tu_units(contents[TMX_FILES[0]]) if c == context]
    for n, (en, hit) in enumerate(zip(units, match_units(units, english))):
        if hit is None:
            skipped.append((ep, en))
            continue
        page, ids = hit
        for lang, pages in by_lang.items():
            sep = "" if lang in NO_SPACE_LANGS else " "
            text = translation(pages, page, ids, norm(en), sep)
            if text:
                new[(context, n, lang)] = text

svg_norms = defaultdict(dict)  # (context, lang) -> {unit index: normalised SVG text}
for (context, n, lang), t in new.items():
    svg_norms[(context, lang)][n] = norm(t)


def shifted(context, n, lang, old):
    """The TMX text differs from this unit's SVG text (<0.6) and is another unit's (>=0.8)."""
    old = norm(old)
    if SequenceMatcher(None, old, svg_norms[(context, lang)][n]).ratio() >= 0.6:
        return False  # same bubble, reworded since 2017: keep the newer TMX text
    return any(SequenceMatcher(None, old, t).ratio() >= 0.8
               for k, t in svg_norms[(context, lang)].items() if k != n)


added, replaced = defaultdict(Counter), defaultdict(Counter)
patched = {}
for path, text in contents.items():
    entities = {'"': "&quot;"} if "&quot;" in text else {}
    pieces, last, index = [], 0, Counter()
    for m, context, segs in tu_units(text):
        n = index[context]
        index[context] += 1
        block = m.group(0)
        langs = sorted({k[2] for k in new if k[:2] == (context, n)})
        insert = []
        for lang in langs:
            svg_text = new[(context, n, lang)]
            if lang in segs:
                same = norm(segs[lang]) == norm(svg_text)
                if path == TMX_FILES[0]:
                    check[lang]["same" if same else "differs"] += 1
                if not same and shifted(context, n, lang, segs[lang]):
                    seg = re.compile(rf'(<tuv xml:lang="{re.escape(lang)}">\s*<seg>).*?(</seg>)', re.S)
                    block = seg.sub(lambda s: s.group(1) + escape(svg_text, entities) + s.group(2),
                                    block, count=1)
                    replaced[path][lang] += 1
                    if path == TMX_FILES[0]:
                        replacements.append((context, lang, segs.get("en"), segs[lang], svg_text))
                continue
            insert += [f'      <tuv xml:lang="{lang}">',
                       f"        <seg>{escape(svg_text, entities)}</seg>",
                       "      </tuv>"]
            added[path][lang] += 1
        if insert:
            # pure insertion before the </tu> line: every existing byte stays as it was
            cut = block.rindex("\n", 0, block.rindex("</tu>")) + 1
            block = block[:cut] + "\n".join(insert) + "\n" + block[cut:]
        pieces += [text[last:m.start()], block]
        last = m.end()
    pieces.append(text[last:])
    patched[path] = "".join(pieces)

total_units = sum(1 for _, c, _ in tu_units(contents[TMX_FILES[0]]))
print(f"P&C units: {total_units}, matched to SVG text: {total_units - len(skipped)}")
for ep, en in skipped:
    print(f"  unmatched ep{ep:02d}: {en}")
for b in broken:
    print(f"  unparseable, skipped: {b}")
print("\nExisting TMX text vs SVG text (same after normalising / differs):")
print("  " + "  ".join(f"{l} {c['same']}/{c['differs']}" for l, c in sorted(check.items())))
print("\nShifted TMX texts replaced by the unit's own SVG text:")
for context, lang, en, old, svg_text in replacements:
    print(f"  {context[-6:].strip()} {lang} EN: {en}\n      was: {old}\n      now: {svg_text}")
for path in TMX_FILES:
    print(f"\n{path}: +{sum(added[path].values())} TUVs, {sum(replaced[path].values())} replaced")
    print("  added: " + "  ".join(f"{l}:{c}" for l, c in sorted(added[path].items())))
    print("  replaced: " + "  ".join(f"{l}:{c}" for l, c in sorted(replaced[path].items())))

if "--write" not in sys.argv:
    print("\nDry run: nothing written. Pass --write to apply.")
    sys.exit()
os.makedirs(BACKUP_DIR, exist_ok=True)
for path, content in patched.items():
    shutil.copy2(path, BACKUP_DIR)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(content)
print(f"\nWrote {', '.join(patched)}. Backups in {BACKUP_DIR}/")
