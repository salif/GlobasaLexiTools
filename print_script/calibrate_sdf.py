# Calibrate the SDF validity constraints on real scripts (user: the SDF constraints should be tailored so
# that SDF fonts of existing scripts like Latin or Kana obey them). Reference letters from openly licensed
# fonts installed here (DejaVu Sans: Latin; M+ 2c: Kana; Nanum Gothic: Hangul) are rendered at 16 px/em
# (the scale of sdf_glyphs.py), each at its natural size and position (user: scaled by the scripts'
# typographic principles: baseline and x-height for Latin, em square for Kana/Hangul), their signed
# distance fields computed at fine resolution and expressed in glyph pixels, and measured:
#   max interior depth (half the thickest stroke), smallest counter area, number of separate parts,
#   Eikonal residual (|grad phi| - 1, should be ~0 for a true distance field).
# The validity thresholds become percentiles of these distributions, so (almost) every reference letter
# passes; the report lists the pass rate of each constraint. The script's own design rules (at most 2
# strokes, easy writing, slot filling) are NOT calibrated here: they are deliberate choices (user).
# Writes print_script/out/sdf_calibration.json.
import json
import math
import os

import numpy as np
import scipy.ndimage
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PX_PER_EM = 16
FINE = 8                       # fine pixels per glyph pixel for the distance fields
FONTS = {
    "Latin": ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "Kana": ("/usr/share/fonts/truetype/mplus/mplus-2c-medium.ttf",
             "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
             "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"),
    "Hangul": ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
               "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ가나다라마바사아자차카타파하"),
}
layout = json.load(open(os.path.join(OUT, "pixel_glyphs.json"), encoding="utf8"))
zone_h, zone_w = layout["slots"]["onset"]["zone_px"]


def letter_field(font, ch, px_per_em=PX_PER_EM):
    """The letter at its natural size and position (user: scaled by each script's typographic principles):
    16 px per em for every script, the font's own ascent/descent (shared baseline, x-height, ascenders,
    descenders for Latin; the em square with its margins for Kana and Hangul), the advance width as the
    cell width. Rendered at FINE x glyph-pixel resolution; returns (ink, phi in glyph pixels), both of
    shape (font ascent + descent, advance) in glyph pixels x FINE."""
    f = ImageFont.truetype(font, px_per_em * FINE)
    ascent, descent = f.getmetrics()
    W = int(math.ceil(f.getlength(ch))) or px_per_em * FINE
    W = (W + FINE - 1) // FINE * FINE
    H = (ascent + descent + FINE - 1) // FINE * FINE
    img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(img).text((0, 0), ch, fill=255, font=f)
    ink = np.asarray(img) > 127
    if not ink.any():
        return None, None
    phi = (scipy.ndimage.distance_transform_edt(~ink) - scipy.ndimage.distance_transform_edt(ink)) / FINE
    return ink, phi


rows = []
for script, (font, chars) in FONTS.items():
    for ch in chars:
        ink, phi = letter_field(font, ch)
        if ink is None:
            continue
        depth = float(-phi.min())
        _, parts = scipy.ndimage.label(ink, structure=np.ones((3, 3)))
        bg, nb = scipy.ndimage.label(~ink)
        edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
        holes = [float((bg == i).sum()) / FINE ** 2 for i in range(1, nb + 1) if i not in edge]
        gy, gx = np.gradient(phi * FINE)
        band = np.abs(phi) < 1.5
        eik = float(np.median(np.abs(np.hypot(gy, gx)[band] - 1)))
        rows.append({"script": script, "char": ch, "max_depth_px": depth, "parts": int(parts),
                     "smallest_counter_px2": min(holes) if holes else None, "eikonal_median": eik})

depths = np.array([r["max_depth_px"] for r in rows])
counters = np.array([r["smallest_counter_px2"] for r in rows if r["smallest_counter_px2"] is not None])
parts = np.array([r["parts"] for r in rows])
calib = {
    # the stroke-thickness ceiling: 95th percentile of half the thickest stroke (glyph pixels)
    "HALF_STROKE": float(np.percentile(depths, 95)),
    # the counter floor: 5th percentile of the smallest counter (glyph pixels^2)
    "MIN_HOLE_PX2": float(np.percentile(counters, 5)) if len(counters) else None,
    # separate parts: the script's 2-stroke rule allows at most 2; reference letters with more are
    # reported, not used to raise it (they also break the 2-stroke design rule)
    "MAX_PARTS": 2,
}
for key, test in (("thickness", lambda r: r["max_depth_px"] <= calib["HALF_STROKE"]),
                  ("counters", lambda r: r["smallest_counter_px2"] is None or calib["MIN_HOLE_PX2"] is None
                   or r["smallest_counter_px2"] >= calib["MIN_HOLE_PX2"]),
                  ("parts<=2", lambda r: r["parts"] <= 2)):
    calib[f"pass_{key}"] = {s: round(float(np.mean([test(r) for r in rows if r["script"] == s])), 3)
                            for s in FONTS}
calib["eikonal_median"] = {s: round(float(np.median([r["eikonal_median"] for r in rows if r["script"] == s])), 3)
                           for s in FONTS}
calib["depth_px_by_script"] = {s: [round(float(np.percentile([r["max_depth_px"] for r in rows if r["script"] == s], q)), 2)
                                   for q in (5, 50, 95)] for s in FONTS}
calib["zone_px"] = [zone_h, zone_w]
calib["references"] = {s: f"{os.path.basename(f)} ({len(c)} letters)" for s, (f, c) in FONTS.items()}
with open(os.path.join(OUT, "sdf_calibration.json"), "w", encoding="utf8") as fh:
    json.dump({"calibration": calib, "letters": rows}, fh, ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in calib.items()}, ensure_ascii=False, indent=1))
