"""
Score every tier of wordlist_align_cache/glb_en.jsonl against the English gold
(gold_alignments/en.tsv, last save per sentence), word level, beside the current eflomal
baseline (giza_output_improved/glb_en, line = gold sentence id; its Globasa pieces merged
into words as for the gold).

"outside glosses" = gold links whose English token matches none of the Globasa word's
word-list glosses: the recall there shows whether a tier can find senses the word list
doesn't already list.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_common import (CACHE, ROOT, analyse, load_glosses, load_gold, lookup_keys,
                          merge_pieces, pharaoh, score)

BASE = ROOT / "giza_output_improved" / "glb_en"
TIERS = [("1 anchors", ["anchors"]),
         ("2a bridge, lemma", ["bridge_lemma"]),
         ("2b bridge, SimAlign", ["bridge_sim"]),
         ("1+2", ["anchors", "bridge_lemma", "bridge_sim"]),
         ("eflomal, no priors", ["eflomal_plain"]),
         ("eflomal + priors", ["eflomal_prior"]),
         ("3 final", ["final"])]

gold = load_gold()
rows = {}
with open(CACHE / "glb_en.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["key"].startswith("gold:"):
            rows[r["key"][5:]] = r
gold_links = {sid: g[2] for sid, g in gold.items() if sid in rows}

# baseline: piece-level gdfa lines -> word level
with open(BASE / "glb.txt", encoding="utf-8") as f:
    base_glb = f.read().split("\n")
with open(BASE / "glb_en.gdfa", encoding="utf-8") as f:
    base_links = f.read().split("\n")
baseline, base_skipped = {}, 0
for sid, (words, en, _) in gold.items():
    pieces = [p.split("|")[0] for p in base_glb[int(sid)].split()]
    bw, owner = merge_pieces(pieces)
    if [w.lower() for w in bw] != [w.lower() for w in words]:
        base_skipped += 1
        continue
    baseline[sid] = {(owner[s], t) for s, t in pharaoh(base_links[int(sid)])
                     if s < len(owner) and t < len(en)}

# gold links outside the word list's glosses
glosses = load_glosses("en")
lemmas = analyse([t for g in gold.values() for t in g[1]], "en")
outside = {}
for sid, (words, en, links) in gold.items():
    out = set()
    for i, j in links:
        phrases = next((glosses[k] for k in lookup_keys(words[i]) if k in glosses), set())
        if not any(w in lemmas.get(en[j].lower(), {en[j].lower()}) for ph in phrases for w in ph):
            out.add((i, j))
    outside[sid] = out


def report(name, pred, sids):
    g = {s: gold_links[s] for s in sids}
    o = {s: outside[s] for s in sids}
    p, r, f = score(pred, g)
    _, ro, _ = score(pred, o)
    n = sum(len(pred.get(s, ())) for s in sids)
    print(f"{name:24s} P {p:5.1%}  R {r:5.1%}  F1 {f:5.1%}  links {n:4d}  outside-gloss R {ro:5.1%}")


sids = sorted(gold_links, key=int)
print(f"gold: {len(sids)} sentences, {sum(len(gold_links[s]) for s in sids)} links, "
      f"{sum(len(outside[s]) for s in sids)} outside the glosses\n")
for name, keys in TIERS:
    report(name, {s: set().union(*(map(tuple, rows[s][k]) for k in keys)) for s in sids}, sids)
bs = [s for s in sids if s in baseline]
print(f"\nOn the {len(bs)} sentences whose baseline tokens match the gold ({base_skipped} don't):")
report("baseline eflomal (old)", baseline, bs)
report("3 final", {s: set(map(tuple, rows[s]["final"])) for s in bs}, bs)
