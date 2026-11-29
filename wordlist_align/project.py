"""
Step 4: Globasa <-> every other TMX language through the three pivots. For each unit that
align.py aligned to English, Spanish and/or Esperanto (final links), every other language
in the unit is aligned to each available pivot with SimAlign (mBERT, itermax) and the links
are chained: Globasa word -> pivot token -> X token. A link keeps the number of pivots that
agree on it ("votes"); consumers keep votes >= 2 (a unit with one pivot only gives votes 1,
labelled as such).

PROJECT_CONTEXTS (default: Pepper & Carrot and the UDHR, the multi-language texts) limits
the units. Chinese and Japanese are split into characters (mBERT reads them that way).
Output: wordlist_align_cache/glb_multi.jsonl, one (unit, language) per line. Run after
align.py for en, es and eo, with venv/bin/python from the repo root.
"""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_common import CACHE, TMX, tokenize_lang

PIVOT_LANGS = ["en", "es", "eo"]
SKIP = {"glb", "glb-x-fokus", *PIVOT_LANGS}
CONTEXTS = tuple(os.environ.get(
    "PROJECT_CONTEXTS", "Pilpil ji Karote|Globatotal Deklaradoku tem Insanli Haki").split("|"))
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


pivots = {}  # (unit key, pivot) -> (tokens, {glb word: {pivot token}})
for lang in PIVOT_LANGS:
    path = CACHE / f"glb_{lang}.jsonl"
    if not path.exists():
        print(f"missing {path}: run ALIGN_LANG={lang} align.py first")
        continue
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["key"].startswith("tmx:") and r["ctx"].startswith(CONTEXTS):
                links = {}
                for i, j in r["final"]:
                    links.setdefault(i, set()).add(j)
                pivots[(r["key"], lang)] = (r["tgt"], links, r["glb"])

units = []  # (key, ctx, {lang: tokens})
n = 0
for _, el in ET.iterparse(TMX):
    if el.tag != "tu":
        continue
    key = f"tmx:{n}"
    n += 1
    prop = el.find("prop")
    ctx = prop.text if prop is not None else ""
    if ctx.startswith(CONTEXTS) and any((key, p) in pivots for p in PIVOT_LANGS):
        others = {t.get(XML_LANG): t.findtext("seg") or "" for t in el.findall("tuv")}
        units.append((key, ctx, {l: tokenize_lang(s, l) for l, s in others.items()
                                 if l not in SKIP and s.strip()}))
    el.clear()
pairs = sum(len(o) for _, _, o in units)
print(f"{len(units)} units, {pairs} (unit, language) pairs", flush=True)

from simalign import SentenceAligner
aligner = SentenceAligner(model="bert", token_type="bpe", matching_methods="i",
                          device=os.environ.get("PROJECT_DEVICE", "cpu"))

CACHE.mkdir(exist_ok=True)
done = 0
with open(CACHE / "glb_multi.jsonl", "w", encoding="utf-8") as out:
    for key, ctx, others in units:
        available = [p for p in PIVOT_LANGS if (key, p) in pivots]
        glb = pivots[(key, available[0])][2]
        for lang, toks in sorted(others.items()):
            votes = Counter()
            for p in available:
                ptoks, links, _ = pivots[(key, p)]
                if not ptoks or not toks:
                    continue
                pk = {}
                for j, k in aligner.get_word_aligns(ptoks, toks)["itermax"]:
                    pk.setdefault(j, set()).add(k)
                votes.update({(i, k) for i, js in links.items() for j in js for k in pk.get(j, ())})
            out.write(json.dumps({"key": key, "ctx": ctx, "lang": lang, "pivots": available,
                                  "glb": glb, "tgt": toks,
                                  "links": sorted([i, k, v] for (i, k), v in votes.items())},
                                 ensure_ascii=False) + "\n")
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{pairs}", flush=True)
print(f"wrote {CACHE / 'glb_multi.jsonl'}")
