# Full pipeline for the best layouts found by layout_search.py (plan M5). Finalists: the smallest-area
# layout within the legibility budget (linear or block), the best square block (cell 1 em, Hangul-like
# reference) and the most legible pleasing block (distinct zone sets only, at most MAX_FINALISTS). For each: a layout file
# out/layout_<n>.json (zones in em, gutter, cell width, stroke style), then glyph_pool.py, assign_rules.py,
# render_sample.py and snapshot.py with PRINT_SCRIPT_LAYOUT set, sequentially (each process checks its
# own memory budget). The best finalist runs last, so out/ ends on it; every run is on review.html.
# Linear layouts render with their parts as letters in a row (render_sample.py LINEAR).
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PY = os.path.join(os.path.dirname(HERE), "venv", "bin", "python")
MAX_FINALISTS = 3
PART = {"C": "onset", "m": "medial", "V": "vowel", "F": "final"}

res = json.load(open(os.path.join(OUT, "layouts.json"), encoding="utf8"))
gutter = res["settings"]["GUTTER"]
blocks = [dict(b, family="block") for b in res["block"]
          if b["pleasing"] and math.isfinite(b["legibility"]) and b["zones"]]
picks = []
if res.get("best_within_budget"):
    picks.append(("smallest area within the legibility budget", res["best_within_budget"]))
square = [b for b in blocks if b["width_em"] == 1.]
if square:
    picks.append(("best square block (Hangul-like reference)", min(square, key=lambda b: b["legibility"])))
if blocks:
    picks.append(("most legible block", min(blocks, key=lambda b: b["legibility"])))
seen, finalists = set(), []
for why, b in picks:
    key = (b["style"], tuple(map(tuple, b["zones"])))
    if key not in seen:
        seen.add(key)
        finalists.append((why, b))
finalists = finalists[:MAX_FINALISTS]


def describe(b):
    head = (f"linear, x-height {b['x_height_em']:.3f} em" if b.get("family") == "linear"
            else f"block, cell {b['width_em']:.3f} em")
    return f"{b['style']} {head}: " + ", ".join(
        f"{z[0]} [{z[1]:.2f},{z[2]:.2f}]-[{z[3]:.2f},{z[4]:.2f}]" for z in b["zones"])


report = []
for n, (why, b) in reversed(list(enumerate(finalists))):        # best (first) runs last
    family = b.get("family", "block")
    layout = {"zones": {PART[z[0]]: z[1:] for z in b["zones"]}, "gutter": gutter, "family": family,
              "cell_width": b["width_em"] if family == "block" else max(z[3] for z in b["zones"]),
              "style": b["style"], "why": why}
    path = os.path.join(OUT, f"layout_{n}.json")
    with open(path, "w", encoding="utf8") as fh:
        json.dump(layout, fh, indent=1)
    env = dict(os.environ, PRINT_SCRIPT_LAYOUT=path,
               NOTE=f"layout finalist {n} ({why}): {describe(b)}; legibility {b['legibility']:.3f}, "
                    f"area/syllable {b['area_per_syllable']:.3f}")
    ok = True
    for script in ("glyph_pool.py", "assign_rules.py", "render_sample.py", "snapshot.py"):
        r = subprocess.run([PY, os.path.join(HERE, script)], env=env, cwd=HERE)
        if r.returncode:
            print(f"finalist {n}: {script} failed ({r.returncode})", file=sys.stderr)
            ok = False
            break
    report.append({"finalist": n, "why": why, "layout": layout, "legibility": b["legibility"],
                   "area_per_syllable": b["area_per_syllable"], "ok": ok})
with open(os.path.join(OUT, "finalists.json"), "w", encoding="utf8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=1)
for r in report:
    print(r["finalist"], r["why"], r["ok"], r["layout"]["style"], r["layout"]["cell_width"], r["layout"]["zones"])
