# Candidate glyph pool and V1-like observer for the Globasa print script.
# Pool: connected sets of 1-3 strokes on a 3x3 grid of nodes, plus a dot and the blank. A stroke is a
# straight line between neighbouring nodes or a circular arc (quarter or half turn, either side) between
# neighbouring nodes or nodes one full step apart; 3-stroke shapes hold at most MAX_CURVED_IN_3 arcs
# (the full set is 31k shapes, too many for pairwise tables).
# Each shape is placed in every slot box of the block (onset, medial, vowel, final; half = narrow
# standalone element), rendered as soft signed-distance strokes with one pen width for all slots.
# Observer: a Gabor bank (3 frequencies x 8 orientations, quadrature pairs) by FFT, pooled at stride 4.
# The stage is linear, so the distance between two blocks that differ in one slot equals the distance
# between the two slot glyphs: per-slot tables are exact for such pairs.
# Writes print_script/cache/: pool.json (shapes, complexity, pen lifts, writing time) and per slot
# D_<slot>.npy (upright pairs) and R_<slot>.npy (glyph i rotated 180 deg in its box vs glyph j).
# Rebuilt only when PARAMS or the code of glyph_pool.py / topo.py change (key stored in pool.json).
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glyph_lib import *     # PARAMS, shapes(), render(), features(), ... (glyph_lib.py)
import membudget

# the cache key covers PARAMS and the code that builds the tables, so editing either rebuilds them
_here = os.path.dirname(os.path.abspath(__file__))
_code = b"".join(open(os.path.join(_here, f), "rb").read() for f in ("glyph_pool.py", "glyph_lib.py", "topo.py"))
key = hashlib.sha1(json.dumps(PARAMS, sort_keys=True).encode() + _code).hexdigest()[:12]
meta_path = os.path.join(CACHE, "pool.json")
try:
    with open(meta_path, encoding="utf8") as fh:
        up_to_date = json.load(fh).get("key") == key
except (OSError, ValueError):            # missing or half-written: rebuild
    up_to_date = False
if up_to_date:
    print("pool cache up to date:", meta_path)
    sys.exit()

os.makedirs(CACHE, exist_ok=True)
pool = shapes()
membudget.backstop()
_K, _dims = len(pool), 2 * len(PARAMS["cycles_per_block"]) * PARAMS["orientations"] * \
    (PARAMS["px"] // PARAMS["pool_stride"]) ** 2
membudget.check(f"glyph_pool ({_K} shapes)",
                2 * _K * _dims * 4                                   # features upright + rotated
                + 2 * membudget.table_bytes(_K)                      # cdist result + working copy
                + 256 * len(PARAMS["cycles_per_block"]) * PARAMS["orientations"] * (2 * PARAMS["px"]) ** 2 * 8 * 3
                + 2 * _K * PARAMS["px"] ** 2 * 4)                    # renders upright + rotated
lifts_time = [pen_lifts_and_time(s) for s in pool]
loops = [loop_count(s) for s in pool]
bank = gabor_bank()
meta = {"key": key, "params": PARAMS, "device": DEVICE,
        "shapes": [list(s) for s in pool], "nodes": NODES, "prims": PRIMS,
        "polylines": [[[[round(x, 4), round(y, 4)] for x, y in line] for line in polylines(s)] for s in pool],
        "pen_lifts": [lt[0] for lt in lifts_time], "write_ms": [lt[1] for lt in lifts_time],
        "complexity": {}, "blob": {}, "small": [is_small(s) for s in pool], "band_scale": {}, "tau10": {}}
print(f"{len(pool)} shapes, device {DEVICE}")
for slot, box in PARAMS["boxes"].items():
    up = render([segments(s, box, False) if s else [] for s in pool])
    rot = render([segments(s, box, True) if s else [] for s in pool])
    meta["complexity"][slot] = complexity(up).tolist()
    meta["blob"][slot] = blobs(up, loops)
    fu, fr = features(up, bank), features(rot, bank)
    del up, rot
    # rescale: each frequency band to unit RMS over the pool, so no band dominates the distance
    bands = len(PARAMS["cycles_per_block"])
    fu, fr = fu.reshape(len(pool), bands, -1), fr.reshape(len(pool), bands, -1)
    scale = fu.pow(2).mean((0, 2)).sqrt().clamp_min(1e-9)[None, :, None]
    fu, fr = (fu / scale).reshape(len(pool), -1), (fr / scale).reshape(len(pool), -1)
    meta["band_scale"][slot] = scale.flatten().tolist()     # outside glyphs use the same scale
    D = torch.cdist(fu, fu)
    iu = torch.triu_indices(len(pool) - 1, len(pool) - 1, 1)
    meta["tau10"][slot] = float(torch.quantile(D[1:, 1:][iu[0], iu[1]][::7], .1))   # 10th pct (sampled)
    np.save(os.path.join(CACHE, f"D_{slot}.npy"), D.numpy().astype(np.float32))
    del D
    np.save(os.path.join(CACHE, f"R_{slot}.npy"), torch.cdist(fr, fu).numpy().astype(np.float32))
    print(f"  {slot}: features {fu.shape[1]} dims")
    del fu, fr
with open(meta_path + ".tmp", "w", encoding="utf8") as fh:     # atomic: no half-written cache key
    json.dump(meta, fh)
os.replace(meta_path + ".tmp", meta_path)
print("wrote", CACHE)
