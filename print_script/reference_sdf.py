# Low-resolution SDF fonts of existing scripts, for reference (user request). Letters from openly licensed
# fonts installed here (DejaVu Sans: Latin; M+ 2c: Kana; Nanum Gothic: Hangul) are set at 16 px/em (the
# scale of the optimised glyphs), each at its natural size and position (user: scaled by each script's
# typographic principles: shared baseline, x-height and proportional advances for Latin; em squares for
# Kana and Hangul). Their signed distance field is computed at fine resolution and sampled at the
# glyph-pixel centres, i.e. the field an SDF font stores at that resolution. Each letter is shown as
# (1) its pixel sign pattern (phi < 0), (2) the field rendered as SDF fonts are displayed (bilinear field,
# one-pixel smoothstep: Green 2007; sdf_lib.render_sdf), (3) the shape dual-contoured from the field
# (sdf_lib.dual_quads, the outline route of sdf_glyphs.py).
# Writes print_script/out/reference_sdf.png.
import os
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_sdf as C          # letter_field, zone size and fonts (reruns the quick calibration)
from sdf_lib import dual_quads, render_sdf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SETS = {
    "Latin": "abcdefghijklmnopqrstuvwxyz",
    "Latin caps": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "Hiragana": "あいうえおかきくけこさしすせそたちつてと",
    "Katakana": "アイウエオカキクケコサシスセソタチツテト",
    "Hangul": "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ",
}
FONT_OF = {"Latin": "Latin", "Latin caps": "Latin", "Hiragana": "Kana", "Katakana": "Kana", "Hangul": "Hangul"}
P = 7                                   # screen pixels per glyph pixel
LABEL_FONTS = {"Latin": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "Kana": "/usr/share/fonts/truetype/mplus/mplus-2c-medium.ttf",
               "Hangul": "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"}

# every letter at 16 px/em, its natural size and position (C.letter_field): Latin on a shared baseline
# with proportional advances, Kana and Hangul in their em squares
fields = {name: [(ch,) + C.letter_field(C.FONTS[FONT_OF[name]][0], ch) for ch in chars] for name, chars in SETS.items()}
GAP = 1                                                     # glyph pixels between letters, for legibility
heights = {name: max(phi.shape[0] for _, ink, phi in fs if phi is not None) // C.FINE for name, fs in fields.items()}
widths = {name: sum(phi.shape[1] // C.FINE + GAP for _, ink, phi in fs if phi is not None) for name, fs in fields.items()}
sheet = Image.new("RGB", (130 + max(widths.values()) * P, sum(3 * (hh + 1) * P + 34 for hh in heights.values()) + 10),
                  (252, 250, 245))
d = ImageDraw.Draw(sheet)
small = ImageFont.load_default(size=14)
bg, ink_rgb = np.array([252, 250, 245], dtype=float), np.array([20, 20, 20], dtype=float)
y = 10
for name, fs in fields.items():
    hh = heights[name]
    d.text((8, y + hh * P // 2), name, fill=(20, 20, 20), font=small)
    d.text((8, y + hh * P // 2 + 16), "16 px/em", fill=(120, 120, 120), font=small)
    label = ImageFont.truetype(LABEL_FONTS[FONT_OF[name]], 16)
    X = 130
    for ch, ink, phi in fs:
        if phi is None:
            continue
        low = phi[C.FINE // 2::C.FINE, C.FINE // 2::C.FINE]       # the field an SDF font stores per pixel
        lh, lw = low.shape
        for py, px in zip(*np.nonzero(low < 0)):                    # (1) sign pattern
            d.rectangle([X + px * P, y + py * P, X + px * P + P - 1, y + py * P + P - 1], fill=(20, 20, 20))
        img = render_sdf(low, P)                                    # (2) rendered as an SDF font
        sheet.paste(Image.fromarray((bg * (1 - img[..., None]) + ink_rgb * img[..., None]).astype(np.uint8), "RGB"),
                    (X, y + (hh + 1) * P))
        for quad in dual_quads(low):                                # (3) dual-contoured shape
            d.polygon([(X + (qx + .5) * P, y + 2 * (hh + 1) * P + (qy + .5) * P) for qx, qy in quad],
                      fill=(20, 20, 20))
        d.text((X + lw * P // 2 - 6, y + 3 * (hh + 1) * P + 2), ch, fill=(150, 40, 40), font=label)
        X += (lw + GAP) * P
    y += 3 * (hh + 1) * P + 34
sheet.save(os.path.join(OUT, "reference_sdf.png"))
print("wrote", os.path.join(OUT, "reference_sdf.png"))
