# Same syllable, two scripts (user: a proper comparison is the same Globasa syllable in Latin script).
# Every block of the Doxo texts (blockgram elements: syllables and half blocks) is measured twice, in
# screen pixels, each script at ITS OWN smallest comfortable size:
#   ours:  the element's advance in the committed structure (structures.py, guide lines snapped to pixels)
#          x line pitch, at the comfortable size found by hybrid_glyphs.py for that structure;
#   Latin: the same letters in DejaVu Sans (advance widths, kerning as the font sets it) x Latin line
#          pitch (1.35 em), at the comfortable size of the GLOBASA Latin alphabet (25 letters, no q):
#          script_sizes.py's observer, same calibrated noise and 1% target, only Globasa's letters as
#          competitors, letters weighted by Globasa frequency (as our slots are).
# Spacing is left out (word spaces, hairlines, punctuation), so only the writing of syllables is compared;
# the ratio is token-weighted over the Doxo texts, with the most frequent syllables listed.
# Writes print_script/out/latin_compare.json.
import collections
import json
import os
import re
import sys

import numpy as np
import scipy.stats
import torch

torch.set_num_threads(2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
import script_sizes as SS         # observer + calibrated noise (reruns the quick size scan)
import structures as S
from PIL import ImageFont

OUT = SS.OUT
GLOBASA_LATIN = "abcdefghijklmnoprstuvwxyz"
LATIN_PITCH = 1.35
GLYPHS = os.environ.get("PRINT_SCRIPT_GLYPHS", "hybrid")     # hybrid (hybrid_glyphs.py) | stroke (stroke_glyphs.py)
font_path = SS.SETS["Latin"][0]

# letters weighted by their Globasa frequency (Doxo tokens), as the script's slots are weighted by theirs
_tmx = open(os.path.join(B.ROOT, "Doxo_passages.tmx"), encoding="utf8").read()
_lf = collections.Counter(c for seg in re.findall(r'xml:lang="glb">\s*<seg>(.*?)</seg>', _tmx, re.S)
                          for c in re.sub(r"<[^>]+>", " ", seg).lower() if c in GLOBASA_LATIN)
FREQ = np.array([_lf[c] for c in GLOBASA_LATIN], dtype=float)
FREQ /= FREQ.sum()


def weighted_distinctness(px):
    D = SS.letter_distances(font_path, GLOBASA_LATIN, px)
    per = np.minimum(1, scipy.stats.norm.cdf(-D / (2 * SS.NOISE)).sum(1))
    return 1 - float(FREQ @ per)


curve = {px: weighted_distinctness(px) for px in SS.SIZES}
ok = [px for px, v in curve.items() if v >= SS.target]
latin_px = min(ok) if ok else 16
print(f"Globasa Latin alphabet ({len(GLOBASA_LATIN)} letters): comfortable at {latin_px} px/em "
      f"(26-letter Latin: {SS.LATIN_PX})", flush=True)
latin_font = ImageFont.truetype(font_path, latin_px * 8)
latin_pitch = round(LATIN_PITCH * latin_px)

parses = B.load_parses()
tmx = open(os.path.join(B.ROOT, "Doxo_passages.tmx"), encoding="utf8").read()
counts = collections.Counter()
for seg in re.findall(r'xml:lang="glb">\s*<seg>(.*?)</seg>', tmx, re.S):
    for tok in B.WORD_RE.findall(re.sub(r"<[^>]+>", " ", seg).lower()):
        for e in B.word_elements(tok, parses)[0]:
            if e[0] in "BH":
                counts[e] += 1
total = sum(counts.values())


def latin_px2(e):
    return latin_font.getlength("".join(e[1:])) / 8 * latin_pitch


result = {"latin": {"alphabet": GLOBASA_LATIN, "px_per_em": latin_px, "pitch_px": latin_pitch,
                    "distinctness_by_size": {str(k): round(v, 4) for k, v in curve.items()}},
          "elements": total, "structures": {}}
for kind in ("block", "baseline"):
    path = os.path.join(OUT, f"{GLYPHS}_{kind}.json")
    if not os.path.exists(path):
        continue
    hy = json.load(open(path, encoding="utf8"))
    px = hy["comfortable_px_per_em"]
    st = S.load(kind)
    geo = S.snap(st, px)
    ours = {e: (S.element_width(st, geo, e) - (geo["space"]["block_gap"] if kind == "block" else 0)
                - (geo["space"]["letter_gap"] * sum(1 for s in e[1:] if s) if kind == "baseline" else 0))
            * geo["pitch"] for e in counts}
    o = sum(counts[e] * ours[e] for e in counts) / total
    l = sum(counts[e] * latin_px2(e) for e in counts) / total
    top = [{"syllable": "".join(e[1:]), "kind": e[0], "share": round(counts[e] / total, 4),
            "ours_px2": ours[e], "latin_px2": round(latin_px2(e), 1)} for e, _ in counts.most_common(15)]
    result["structures"][kind] = {"comfortable_px_per_em": px, "steps_optimised": hy["steps"],
                                  "mean_px2_per_element": {"ours": o, "latin": l, "ratio": o / l},
                                  "most_frequent": top}
    print(f"{kind:8} at {px} px/em: {o:.0f} px^2 per syllable vs Latin {l:.0f} at {latin_px} px/em "
          f"-> {o / l:.2f}x  (glyphs optimised {hy['steps']} steps)", flush=True)
    for t in top[:8]:
        print(f"    {t['syllable']:5} {t['share']:.3f}  ours {t['ours_px2']:5.0f}  Latin {t['latin_px2']:5.0f}")
with open(os.path.join(OUT, f"latin_compare{'' if GLYPHS == 'hybrid' else '_' + GLYPHS}.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
