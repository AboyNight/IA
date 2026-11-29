"""Dynamic word-synced French subtitles."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FW, FH = 1080, 1920
FONT_PATH = "assets/fonts/Montserrat-ExtraBold.ttf"

WHITE = (255, 255, 255)
HILITE = (255, 82, 51)
CYAN = (140, 220, 255)

# (start, end, [(word, highlight 0=white 1=rust 2=cyan)])
GROUPS = [
    (0.00, 1.28,  [("Imaginez", 0), ("une", 0), ("cascade", 0)]),
    (1.28, 2.50,  [("rouge", 1), ("sang…", 1)]),
    (2.50, 4.32,  [("en", 0), ("plein", 0), ("milieu", 0), ("de", 0), ("l'Antarctique", 0)]),
    (4.72, 6.30,  [("Elle", 0), ("s'appelle", 0), ("BLOOD", 1), ("FALLS,", 1)]),
    (6.30, 7.46,  [("et", 0), ("pendant", 0), ("des", 0), ("années,", 0)]),
    (7.46, 9.70,  [("les", 0), ("scientifiques", 0), ("ont", 0), ("cherché", 0), ("à", 0), ("comprendre.", 0)]),
    (10.06, 11.88, [("Mais", 0), ("contrairement", 0), ("à", 0), ("ce", 0), ("qu'on", 0), ("pourrait", 0), ("croire…", 0)]),
    (12.10, 13.10, [("ce", 0), ("n'est", 0), ("PAS", 0), ("du", 0), ("SANG…", 1)]),
    (13.10, 14.16, [("ni", 0), ("même", 0), ("une", 0), ("algue", 2), ("rouge.", 2)]),
    (14.50, 15.76, [("Sous", 0), ("le", 0), ("glacier", 0), ("TAYLOR", 1)]),
    (15.76, 16.86, [("se", 0), ("cache", 0), ("une", 0), ("eau", 0)]),
    (16.86, 17.68, [("extrêmement", 0), ("salée,", 0)]),
    (17.68, 18.56, [("riche", 0), ("en", 0), ("FER,", 1)]),
    (18.56, 20.94, [("prisonnière", 0), ("de", 0), ("la", 0), ("glace", 0), ("depuis", 0), ("des", 0), ("millions", 1), ("d'années.", 1)]),
    (20.94, 22.02, [("Quand", 0), ("cette", 0), ("eau", 0), ("sort", 0)]),
    (22.02, 23.74, [("du", 0), ("glacier", 0), ("et", 0), ("rencontre", 0), ("l'air…", 0)]),
    (23.74, 24.98, [("le", 0), ("fer", 0), ("S'OXYDE", 1)]),
    (24.98, 26.16, [("et", 0), ("forme", 0), ("des", 0), ("particules", 0), ("rougeâtres.", 1)]),
    (26.16, 27.62, [("Et", 0), ("le", 0), ("plus", 0), ("incroyable,", 0)]),
    (27.62, 29.10, [("c'est", 0), ("que", 0), ("cette", 0), ("eau", 0), ("glaciale", 0)]),
    (29.10, 30.62, [("abrite", 0), ("encore", 0), ("des", 0), ("MICRO-ORGANISMES", 1)]),
    (30.62, 31.68, [("capables", 0), ("de", 0), ("survivre", 0)]),
    (31.68, 32.74, [("dans", 0), ("l'obscurité,", 2)]),
    (32.74, 33.86, [("sans", 0), ("oxygène.", 2)]),
    (33.86, 35.32, [("Une", 0), ("véritable", 0), ("rivière", 1), ("rouge…", 1)]),
    (35.32, 36.92, [("cachée", 0), ("sous", 0), ("l'un", 0), ("des", 0), ("endroits", 0)]),
    (36.92, 38.40, [("les", 0), ("plus", 0), ("FROIDS", 1), ("de", 0), ("la", 0), ("planète.", 0)]),
]

_font_cache = {}

def _font(size):
    if size not in _font_cache:
        f = ImageFont.truetype(FONT_PATH, size)
        try:
            f.set_variation_by_axes([800])
        except Exception:
            pass
        _font_cache[size] = f
    return _font_cache[size]

def _text_image(words, size):
    pad = 40
    f = _font(size)
    space_w = f.getlength(" ") + size * 0.10
    widths = []
    for w, _h in words:
        bb = f.getbbox(w)
        widths.append(bb[2] - bb[0])
    total = int(sum(widths) + space_w * (len(words) - 1)) + pad * 2
    hgt = int(size * 1.5) + pad * 2
    im = Image.new("RGBA", (total, hgt), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = pad
    for (w, hi), ww in zip(words, widths):
        col = (WHITE if hi == 0 else HILITE if hi == 1 else CYAN) + (255,)
        y = pad
        # drop shadow
        d.text((x + 5, y + 7), w, font=f, fill=(0, 0, 0, 200))
        d.text((x, y), w, font=f, fill=col, stroke_width=max(4, size // 12), stroke_fill=(10, 8, 8, 255))
        x += ww + space_w
    return im

def draw_subtitles(frame_rgb, t):
    """frame_rgb: uint8 HxWx3 full-res. Returns frame with subtitle composited."""
    act = None
    for g in GROUPS:
        if g[0] - 0.02 <= t <= g[1] + 0.16:
            act = g
            break
    if act is None:
        return frame_rgb
    t0, t1, words = act
    tin = np.clip((t - t0) / 0.14, 0, 1)
    tout = np.clip(((t1 + 0.16) - t) / 0.10, 0, 1)
    alpha = float(min(tin, tout))
    if alpha <= 0.01:
        return frame_rgb
    # pop-in scale with slight overshoot
    p = tin
    scale = 0.82 + 0.18 * (1 + 0.9 * (p - 1) ** 3 + 0.35 * p * (1 - p) * 4) if p < 1 else 1.0
    size = int(72 * max(0.4, min(scale, 1.25)))
    txt = _text_image(words, size)
    if txt.width > FW - 60:
        txt = _text_image(words, max(48, int(72 * (FW - 60) / txt.width)))
    a = txt.split()[3].point(lambda v: int(v * alpha))
    txt.putalpha(a)
    base = Image.fromarray(frame_rgb).convert("RGBA")
    y = int(FH * 0.70) - txt.height // 2
    base.alpha_composite(txt, ((FW - txt.width) // 2, y))
    return np.asarray(base.convert("RGB"))
