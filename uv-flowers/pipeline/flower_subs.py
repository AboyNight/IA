"""Word-synced French subtitles (white thick sans, yellow keywords, max 2 lines)."""
import json, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FW, FH = 1080, 1920
FONT_PATH = "assets/fonts/Montserrat-ExtraBold.ttf"
WHITE = (255, 255, 255)
YELLOW = (255, 222, 60)

HL = {"dessins", "ultraviolets", "ultraviolet", "invisible", "motifs", "uniforme",
      "sombres", "cible", "nectar", "absorbent", "réfléchissent", "détails",
      "abeilles", "cas", "brillent"}

FIX = {
    "l'uniforme.": "uniforme.",
    "leur": "leurs",
    "pétale.": "pétales.",
    "absorbe": "absorbent",
    "rappelles": "rappelle",
    "-toi,": "-toi :",
}

def _norm(w):
    w2 = w
    for k, v in FIX.items():
        if w2 == k:
            return v
    return w2

def load_groups():
    d = json.load(open("audio/words.json"))
    raw = [(w["start"], w["end"], w["w"]) for w in d["words"]]
    toks = []
    for s, e, w in raw:
        if w.startswith("'") or w.startswith("-"):
            if toks:
                ps, pe, pt = toks[-1]
                toks[-1] = (ps, e, pt + w)
                continue
        toks.append((s, e, w))
    groups = []
    cur, chars = [], 0
    for s, e, w in toks:
        wn = _norm(w)
        cur.append((s, e, wn))
        chars += len(wn) + 1
        end_punct = wn[-1:] in ".,!?…:"
        if (chars > 24 or len(cur) >= 5 or end_punct) and cur:
            groups.append((cur[0][0], cur[-1][1], [(t[2], t[2].strip(".,!?…:").lower() in HL) for t in cur]))
            cur, chars = [], 0
    if cur:
        groups.append((cur[0][0], cur[-1][1], [(t[2], t[2].strip(".,!?…:").lower() in HL) for t in cur]))
    # merge tiny trailing groups
    merged = []
    for g in groups:
        if merged and (g[1] - g[0] < 0.35 and len(g[2]) == 1):
            ps, pe, pw = merged[-1]
            merged[-1] = (ps, g[1], pw + [g[2][0]])
        else:
            merged.append(g)
    return merged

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

def _text_block(words, size, max_w=980):
    f = _font(size)
    sp = f.getlength(" ")
    lines, line, wline = [], [], 0
    for w, hi in words:
        ww = f.getlength(w)
        if line and wline + sp + ww > max_w:
            lines.append(line); line, wline = [], 0
        line.append((w, hi)); wline += (sp if line else 0) + ww
    if line:
        lines.append(line)
    line_h = int(size * 1.28)
    pad = 26
    W = int(max(sum(f.getlength(w) for w, _ in ln) + sp * (len(ln) - 1) for ln in lines)) + pad * 2
    H = line_h * len(lines) + pad * 2
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    y = pad
    for ln in lines:
        x = pad
        for w, hi in ln:
            col = YELLOW if hi else WHITE
            d.text((x + 4, y + 6), w, font=f, fill=(0, 0, 0, 210))
            d.text((x, y), w, font=f, fill=col + (255,), stroke_width=max(4, size // 11),
                   stroke_fill=(12, 10, 6, 255))
            x += f.getlength(w) + sp
        y += line_h
    return im

GRP = None

def draw_subtitles(frame_rgb, t):
    global GRP
    if GRP is None:
        GRP = load_groups()
    act = None
    for g in GRP:
        if g[0] - 0.02 <= t <= g[1] + 0.18:
            act = g
            break
    if act is None:
        return frame_rgb
    t0, t1, words = act
    tin = np.clip((t - t0) / 0.12, 0, 1)
    tout = np.clip(((t1 + 0.18) - t) / 0.09, 0, 1)
    alpha = float(min(tin, tout))
    if alpha <= 0.01:
        return frame_rgb
    p = tin
    scale = 0.84 + 0.16 * (1 + 0.9 * (p - 1) ** 3 + 1.2 * p * (1 - p))
    size = int(64 * min(scale, 1.15))
    txt = _text_block(words, size)
    a = txt.split()[3].point(lambda v: int(v * alpha))
    txt.putalpha(a)
    base = Image.fromarray(frame_rgb).convert("RGBA")
    y = int(FH * 0.72) - txt.height // 2
    base.alpha_composite(txt, ((FW - txt.width) // 2, y))
    return np.asarray(base.convert("RGB"))
