# Benchmark: Tejameskri (a human-made Globasa script, photo PXL_20261111_155033164.jpg) scored by the
# print-script optimiser's own measures, against the optimiser's current alphabet (out/assignment.json).
# Same renderer, pen, observer, band scales and distance scale tau (glyph_lib.py, pool.json), same cost
# (problem.py): sum f x complexity + CONFUSION x sum W x Q (upright and 180-degree rotated), same hard
# constraints (HARD_TAU close pairs, STRICT pairs), writing-time tie-breaker left out on both sides.
# Tejameskri is an abugida, not a block script: its consonants are scored in the onset box, its vowel
# marks (a inherent = no mark; i/e dot above/below, u/o bar above/below) in the vowel box. Glyph
# skeletons are read from the photo; UNCERTAIN ones are marked (fallback: reading of a handwritten page).
# Also runs the optimiser's vowel search with Tejameskri's inherent a (a fixed to the empty mark).
# Writes print_script/out/bench_tejameskri.json and bench_tejameskri.png (the encoded glyphs).
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyph_lib as GL
from problem import *       # settings, stats, meta, slot_problem (problem.py)
sys.path.insert(0, B.ROOT)
from fast_ext import fast
import search


def circle(cx, cy, r, n=20):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]


# unit box, y down; each glyph a list of polylines
CONSONANTS = {
    "b": [[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], [(0, 0), (1, 1)]],                    # box + diagonal
    "c": [[(.15, 0), (.85, 0)], [(.5, 0), (.5, 1)], [(.15, 1), (.85, 1)]],                  # I with bars
    "d": [[(.9, 0), (0, 0), (0, 1), (.6, 1)], [(.6, .45), (.6, 1)]],                       # frame + inner leg
    "f": [[(0, 0), (0, .5), (.8, .5)], [(.8, .2), (.8, 1)]],                               # ч-like
    "g": [[(0, .25), (0, 0), (.85, 0), (.5, 1)]],                                          # 7 with left tick
    "h": [[(.1, 0), (.1, .65), (.7, .65)], [(.45, .3)], [(.1, .9), (.7, .9)]],              # stem + base, dot, bar
    "j": [[(.85, 0), (.85, 1), (.1, 1), (.1, .4)], [(.1, .55), (.85, .55)]],                # H closed below
    "k": [[(0, .5), (0, 0), (.5, 0), (.5, 1)], [(.5, .5), (1, .5), (1, 1)]],                # interlocking corners
    "l": [[(0, 1), (0, 0), (1, 0), (1, 1)], [(.5, 0), (.5, 1)]],                            # three legs
    "m": [[(.85, 0), (.85, 1)], [(.1, .5), (.85, .5)], [(.1, .3), (.1, 1)]],                # H, left stem low
    "n": [[(.85, 0), (.85, 1)], [(.1, .5), (.85, .5)], [(.1, .1), (.1, .7)]],               # H, left stem high
    "p": [[(.85, .5), (0, .5), (0, 0), (.85, 0), (.85, 1)]],                               # 9-like
    "r": [[(.2, 0), (.8, 0), (.2, .5), (.8, 1)]],                                          # zigzag
    "s": [[(.85, 0), (.85, 1)], [(0, .5), (.85, .5)], [(.3, 0), (0, .5), (.3, 1)]],         # H with < side
    "t": [[(0, 1), (0, 0), (1, 0), (1, 1)], [(0, .5), (1, .5)]],                            # Π with crossbar
    "v": [circle(.5, .5, .48), [(.5, .02), (.5, .98)], [(.02, .5), (.98, .5)]],             # ⊕
    "w": [circle(.5, .5, .48)],                                                             # O
    "x": [[(.7, 0), (.7, .15), (.15, .55), (.8, 1)]],                                       # < with top hook
    "y": [[(.65, 0), (0, .65), (1, .65)], [(.7, .3), (.7, 1)]],                             # 4
    "z": [[(.1, 0), (.9, 0), (.9, 1), (.1, 1), (.1, 0)], [(.1, .5), (.9, .5)]],             # 日
}
UNCERTAIN = {"d", "h", "k", "m", "n", "r", "x"}
VOWEL_MARKS = {"a": [], "i": [[(.5, .12)]], "u": [[(.2, .12), (.8, .12)]],
               "e": [[(.5, .88)]], "o": [[(.2, .88), (.8, .88)]]}

bank = GL.gabor_bank()
assignment = json.load(open(os.path.join(OUT, "assignment.json"), encoding="utf8"))["slots"]


def observe(glyph_lines, slot):
    """Complexity (normalised by the pool mean), features upright and rotated, on the pool's scales."""
    box = GL.PARAMS["boxes"][slot]
    up = GL.render([GL.segments_from_lines(l, box, False) if l else [] for l in glyph_lines])
    rot = GL.render([GL.segments_from_lines(l, box, True) if l else [] for l in glyph_lines])
    c = GL.complexity(up).numpy()
    pool_c = np.array(meta["complexity"][slot], dtype=np.float32)
    bands = len(GL.PARAMS["cycles_per_block"])
    scale = torch.tensor(meta["band_scale"][slot])[None, :, None]
    fu = (GL.features(up, bank).reshape(len(up), bands, -1) / scale).reshape(len(up), -1)
    fr = (GL.features(rot, bank).reshape(len(up), bands, -1) / scale).reshape(len(up), -1)
    return c / pool_c[1:].mean(), torch.cdist(fu, fu).numpy(), torch.cdist(fr, fu).numpy(), up


def score(slot, names, f, W, strict, c_n, D, R, tau):
    """Cost terms and broken constraints of one glyph set in slot order (D, R over the same order)."""
    m = len(f)
    P = np.exp(-np.square(D) / (2 * tau * tau))
    Pr = np.exp(-np.square(R) / (2 * tau * tau))
    Q = P + Pr + Pr.T
    np.fill_diagonal(Q, 0)
    comp = float((f * c_n[:m]).sum())
    conf = float(sum(W[i, j] * Q[i, j] for i in range(len(names)) for j in range(i + 1, len(names))))
    Rmin = np.minimum(R, R.T)
    close = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))
             if min(D[i, j], Rmin[i, j]) < HARD_TAU * tau]
    strict_broken = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))
                     if strict[i, j] and min(D[i, j], Rmin[i, j]) < STRICT_TAU * tau]
    worst = sorted(((float(W[i, j] * Q[i, j]), names[i], names[j]) for i in range(len(names))
                    for j in range(i + 1, len(names))), reverse=True)[:6]
    return {"complexity": round(comp, 4), "confusion": round(CONFUSION * conf, 4),
            "cost": round(comp + CONFUSION * conf, 4), "close_pairs": close, "strict_broken": strict_broken,
            "worst_pairs": [[a, b, round(v, 4)] for v, a, b in worst]}


report = {"uncertain_readings": sorted(UNCERTAIN), "slots": {}}
images = {}
for slot, tj in (("onset", CONSONANTS), ("vowel", VOWEL_MARKS)):
    names, f, W, Q_pool, close_pool, unit, fixed, strict, close_strict = slot_problem(slot)
    if slot == "vowel":                 # every block has a vowel: the empty symbol never occurs there
        e = names.index(EMPTY)
        W = W.copy()
        W[e, :] = W[:, e] = 0
    tau = TAU_FACTOR * meta["tau10"][slot]
    # Tejameskri, in slot order; the empty symbol is the blank
    lines = [tj.get(x, []) for x in names]
    c_tj, D_tj, R_tj, imgs = observe(lines, slot)
    images[slot] = (names, imgs)
    # the optimiser's alphabet, through the same observe() (pool polylines), so both sides match exactly
    a = [assignment[slot]["glyphs"][x]["shape"] if x in assignment[slot]["glyphs"] else 0 for x in names]
    c_op, D_op, R_op, _ = observe([meta["polylines"][g] if g else [] for g in a], slot)
    report["slots"][slot] = {"tejameskri": score(slot, names, f, W, strict, c_tj, D_tj, R_tj, tau),
                             "optimiser": score(slot, names, f, W, strict, c_op, D_op, R_op, tau)}
    if slot == "vowel":
        # the optimiser's vowel search with Tejameskri's inherent a: a fixed to the empty mark
        ai = names.index("a")
        keep = [i for i, x in enumerate(names) if x not in ("a", EMPTY)]
        order = keep + [ai]
        W2 = W[np.ix_(order, order)]
        unit2 = unit[keep]
        S2 = strict[np.ix_(order, order)]
        runs = fast.anneal_slot(W2[None], Q_pool[None], close_pool, unit2, [[len(keep), 0]], SEED, RESTARTS,
                                STEPS, CONFUSION, T0, T1, S2[None], close_strict[None]) if fast is not None \
            else [search.anneal_chain(W2[None], Q_pool[None], close_pool, unit2, [(len(keep), 0)], SEED + r,
                                      STEPS, CONFUSION, T0, T1, S2[None], close_strict[None]) for r in range(4)]
        best = min(runs, key=lambda r: r[0])
        a2 = [int(g) for g in best[1]]
        sub = [names[i] for i in order]
        c2, D2, R2, _ = observe([meta["polylines"][g] if g else [] for g in a2], slot)
        f2 = np.array([f[i] for i in keep] + [f[ai]], dtype=np.float32)
        report["slots"][slot]["optimiser_inherent_a"] = score(slot, sub, f2, W2, S2, c2, D2, R2, tau)
        report["slots"][slot]["optimiser_inherent_a"]["glyphs"] = {x: meta["shapes"][g] for x, g in zip(sub, a2)}
    del Q_pool, close_pool, close_strict

with open(os.path.join(OUT, "bench_tejameskri.json"), "w", encoding="utf8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=1)

# ---- picture of the encoded glyphs (to check the readings against the photo) ----
px = GL.PARAMS["px"]
font = ImageFont.load_default(size=14)
cols = max(len(n) for n, _ in images.values())
sheet = Image.new("L", (cols * (px + 8) + 70, len(images) * (px + 30) + 10), 252)
d = ImageDraw.Draw(sheet)
for r, (slot, (names, imgs)) in enumerate(images.items()):
    y = 5 + r * (px + 30)
    d.text((5, y + px // 2 - 7), slot, fill=0, font=font)
    for c, (x, im) in enumerate(zip(names, imgs.numpy())):
        tile = Image.fromarray((255 - 255 * im).clip(0, 255).astype(np.uint8))
        sheet.paste(tile, (70 + c * (px + 8), y))
        d.text((70 + c * (px + 8) + 4, y + px + 2), x + ("?" if x in UNCERTAIN else ""), fill=90, font=font)
sheet = sheet.resize((sheet.width * 2, sheet.height * 2), Image.LANCZOS)
sheet.save(os.path.join(OUT, "bench_tejameskri.png"))

for slot, r in report["slots"].items():
    for side, v in r.items():
        print(f"{slot:6} {side:21} cost {v['cost']:.3f} (complexity {v['complexity']:.3f}, confusion "
              f"{v['confusion']:.3f})  close {len(v['close_pairs'])}  strict broken {len(v['strict_broken'])}")
        print(f"       worst: {v['worst_pairs'][:4]}  strict broken: {v['strict_broken'][:6]}")
