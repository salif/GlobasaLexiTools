"""
Independent check of step 4 (project.py) for the languages the word list also glosses
(fr, de, ru, zh), whose columns project.py never uses. A test item is a Globasa word
whose gloss occurs exactly once in the unit's translation (French/German/Russian: the
gloss word is a prefix of the token, at least 4 letters, so inflection still matches;
Chinese: the exact characters). For each vote threshold:

  recall    = items whose Globasa word is linked to that token
  precision = items linked only inside the gloss span, among items linked at all
              (a link elsewhere is probably wrong: the gloss is right there)
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_common import CACHE, WORDLIST, gloss_phrases, lookup_keys

COLUMNS = {"fr": "TranslationFra", "de": "TranslationDeu", "ru": "TranslationRus",
           "zh": "TranslationZho"}

wl = pd.read_csv(WORDLIST, usecols=["Word", *COLUMNS.values()], dtype=str)
glosses = {lang: {} for lang in COLUMNS}
for row in wl.itertuples(index=False):
    if not isinstance(row.Word, str):
        continue
    for lang, col in COLUMNS.items():
        g = gloss_phrases(getattr(row, col))
        if g:
            for w in row.Word.split(","):
                glosses[lang].setdefault(w.strip().lower(), set()).update(g)


def gloss_spans(phrases, toks, lang):
    low = [t.lower() for t in toks]
    found = set()
    for ph in phrases:
        if lang == "zh":
            chars = "".join(ph)
            for j in range(len(low) - len(chars) + 1):
                if "".join(low[j:j + len(chars)]) == chars:
                    found.add(tuple(range(j, j + len(chars))))
        else:
            for j in range(len(low) - len(ph) + 1):
                if all(len(w) >= 4 and low[j + m].startswith(w[:max(4, len(w) - 2)])
                       for m, w in enumerate(ph)):
                    found.add(tuple(range(j, j + len(ph))))
    return found


stats = {lang: {v: [0, 0, 0, 0] for v in (1, 2, 3)} for lang in COLUMNS}  # items, hit, linked, linked-in
with open(CACHE / "glb_multi.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        lang = r["lang"]
        if lang not in COLUMNS:
            continue
        for i, word in enumerate(r["glb"]):
            phrases = next((glosses[lang][k] for k in lookup_keys(word) if k in glosses[lang]), None)
            if not phrases:
                continue
            s = gloss_spans(phrases, r["tgt"], lang)
            if len(s) != 1:
                continue
            span = set(next(iter(s)))
            for v in (1, 2, 3):
                links = {k for gi, k, votes in r["links"] if gi == i and votes >= v}
                st = stats[lang][v]
                st[0] += 1
                st[1] += bool(links & span)
                st[2] += bool(links)
                st[3] += bool(links) and links <= span

for lang, by_v in stats.items():
    for v, (items, hit, linked, inside) in by_v.items():
        if items:
            print(f"{lang} votes>={v}: {items} items, recall {hit / items:5.1%}, "
                  f"precision {inside / linked if linked else 0:5.1%}")
