# Keep a copy of the current print-script run and rebuild the comparison page.
# Copies out/{assignment.json, rule_combinations.json, key.png, sample.png} to out/history/<time>/
# with settings.json (search settings, pool PARAMS, render settings, the NOTE environment variable),
# then writes out/review.html: every run, newest first, with its rules, cost, constraint violations,
# note, key and sample. Run by `make -C print_script` after each render; open out/review.html in a
# browser. out/history/ and out/review.html are git-ignored.
import html
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B

OUT = os.path.join(B.ROOT, "print_script", "out")
HISTORY = os.path.join(OUT, "history")
FILES = ("assignment.json", "rule_combinations.json", "key.png", "sample.png")
RENDER_SETTINGS = re.compile(r"^([A-Z_]+) = (.+?)(?:\s+#.*)?$", re.M)

stamp = time.strftime("%Y-%m-%d_%H%M%S")
run = os.path.join(HISTORY, stamp)
os.makedirs(run, exist_ok=True)
for f in FILES:
    if os.path.exists(os.path.join(OUT, f)):
        shutil.copy2(os.path.join(OUT, f), run)
assignment = json.load(open(os.path.join(OUT, "assignment.json"), encoding="utf8"))
pool = json.load(open(os.path.join(B.ROOT, "print_script", "cache", "pool.json"), encoding="utf8"))
with open(os.path.join(B.ROOT, "print_script", "render_sample.py"), encoding="utf8") as fh:
    render = dict(RENDER_SETTINGS.findall(fh.read().split("TOKEN_RE")[0]))
settings = {"note": os.environ.get("NOTE", ""), "search": assignment.get("settings", {}),
            "rules": assignment.get("rules"), "cost": assignment.get("cost"),
            "violated_constraints": assignment.get("violated_constraints"),
            "pool_params": pool["params"], "render": render}
with open(os.path.join(run, "settings.json"), "w", encoding="utf8") as fh:
    json.dump(settings, fh, ensure_ascii=False, indent=1)

# ---- review page ----
rows = []
for name in sorted(os.listdir(HISTORY), reverse=True):
    path = os.path.join(HISTORY, name, "settings.json")
    if not os.path.exists(path):
        continue
    s = json.load(open(path, encoding="utf8"))
    rules = " / ".join(f"{k}: {v}" for k, v in (s.get("rules") or {}).items()) or "free reductions (assign.py)"
    cost = s.get("cost")
    search = s.get("search", {})
    knobs = ", ".join(f"{k} {v}" for k, v in search.items() if k not in ("pool_key", "RULES"))
    rows.append(f"""<section>
  <h2>{html.escape(name)}</h2>
  <p class="note">{html.escape(s.get("note") or "(no note: run with NOTE=&quot;...&quot; make)")}</p>
  <p><b>rules</b> {html.escape(rules)} &middot; <b>cost</b> {cost if cost is None else round(cost, 3)}
     &middot; <b>violated</b> {s.get("violated_constraints")}</p>
  <details><summary>settings</summary><p class="knobs">{html.escape(knobs)}</p>
    <p class="knobs">pool: {html.escape(json.dumps(s.get("pool_params", {}).get("boxes", {})))}</p></details>
  <div class="imgs"><a href="history/{name}/key.png"><img src="history/{name}/key.png" alt="key"></a>
  <a href="history/{name}/sample.png"><img src="history/{name}/sample.png" alt="sample"></a></div>
</section>""")
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Print script runs</title>
<style>
body {{ font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; max-width: 1400px; padding: 1rem 1.5rem;
        background: #fcfaf5; color: #222; }}
h1 {{ font-size: 1.4rem; }} h2 {{ font-size: 1.05rem; margin: 0 0 .3rem; }}
section {{ border-top: 1px solid #ddd6c8; padding: 1rem 0; }}
.note {{ font-style: italic; color: #555; margin: .2rem 0; }} .knobs {{ font-size: .85rem; color: #555; }}
.imgs {{ display: flex; gap: 1rem; flex-wrap: wrap; align-items: flex-start; }}
.imgs img {{ max-width: 100%; border: 1px solid #e4ddd0; background: #fff; }}
.imgs a:first-child img {{ max-width: 760px; }} .imgs a:last-child img {{ max-width: 520px; }}
</style></head><body>
<h1>Globasa print script: runs, newest first</h1>
<p>Built by print_script/snapshot.py after every <code>make -C print_script</code>. Click an image for full size.</p>
{"".join(rows)}
</body></html>
"""
with open(os.path.join(OUT, "review.html"), "w", encoding="utf8") as fh:
    fh.write(page)
print("saved run", stamp, "->", os.path.join(OUT, "review.html"))
