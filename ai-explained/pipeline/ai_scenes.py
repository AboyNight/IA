"""AI explainer — procedural scenes + director (no voiceover, kinetic typography).
60 s, internal 756x1344, final 1080x1920 @ 60 FPS.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TW, TH = 756, 1344
FONT_PATH = "assets/fonts/Montserrat-ExtraBold.ttf"
YELLOW = (255, 222, 60)
CYAN = (120, 220, 255)
WHITE = (240, 246, 255)
DIM = (150, 170, 195)

def C(c):
    return np.array(c, np.float32) / 255.0

def ss(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)

def blur_rgb(img, r):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0

def warp(img, zoom, panx, pany, rot=0.0):
    h, w = img.shape[:2]
    z = max(0.05, zoom)
    cx, cy = w / 2, h / 2
    a = 1.0 / z
    ca, sa = np.cos(np.deg2rad(rot)) * a, np.sin(np.deg2rad(rot)) * a
    c = cx - (ca * cx - sa * cy) - panx * w
    f = cy - (sa * cx + ca * cy) - pany * h
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    out = im.transform((w, h), Image.AFFINE, (ca, -sa, c, sa, ca, f), resample=Image.BILINEAR,
                       fillcolor=(4, 6, 14))
    return np.asarray(out, np.float32) / 255.0

_fcache = {}
def font(size):
    if size not in _fcache:
        f = ImageFont.truetype(FONT_PATH, size)
        try:
            f.set_variation_by_axes([800])
        except Exception:
            pass
        _fcache[size] = f
    return _fcache[size]

def ease_out_back(x):
    x = float(np.clip(x, 0, 1))
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2

# ---------------- background ----------------
_BG = None
def bg():
    global _BG
    if _BG is None:
        h, w = TH, TW
        t = (np.linspace(0, 1, h, dtype=np.float32) ** 1.2)[:, None, None]
        a = C((10, 14, 34))[None, None, :] * np.ones((h, w, 1), np.float32)
        b = C((3, 5, 14))[None, None, :] * np.ones((h, w, 1), np.float32)
        img = a + (b - a) * t
        rng = np.random.default_rng(3)
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for _ in range(130):
            x, y = rng.random() * w, rng.random() * h
            br = int(18 + rng.random() * 55)
            d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(br, br + 8, br + 18))
        _BG = np.asarray(im, np.float32) / 255.0
    return _BG.copy()

def grid_bg(img, t, alpha=0.16):
    h, w = img.shape[:2]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    sp = 84
    ox = int((t * 8) % sp)
    for x in range(-sp, w + sp, sp):
        d.line([x + ox, 0, x + ox, h], fill=(90, 140, 200, int(38 * alpha / 0.16)), width=1)
    for y in range(-sp, h + sp, sp):
        d.line([0, y + ox, w, y + ox], fill=(90, 140, 200, int(28 * alpha / 0.16)), width=1)
    im.alpha_composite(ov)
    return np.asarray(im.convert("RGB"), np.float32) / 255.0

def to_img(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).convert("RGBA")

def to_arr(im):
    return np.asarray(im.convert("RGB"), np.float32) / 255.0

# ---------------- text helpers ----------------
def big_text(d, txt, y, size, fill=WHITE, alpha=255, stroke=(6, 10, 22), pop=1.0, center=True, x=None):
    f = font(size)
    bb = d.textbbox((0, 0), txt, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    xx = (TW - tw) // 2 if center else int(x)
    scale = max(0.2, min(pop, 1.06))
    if abs(scale - 1.0) > 0.01:
        pass  # pop handled by caller via size
    d.text((xx + 3, y + 4), txt, font=f, fill=(0, 0, 0, int(alpha * 0.85)))
    d.text((xx, y), txt, font=f, fill=fill + (int(alpha),), stroke_width=max(2, size // 14),
           stroke_fill=stroke + (int(alpha),))
    return tw, th

def text_pop(t, t0, dur_in=0.28):
    return ease_out_back(ss((t - t0) / dur_in))

# ---------------- P1 : chat hook ----------------
def scene_chat(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # chat panel
    pw = int(TW * 0.86)
    px, py = (TW - pw) // 2, int(TH * 0.30)
    tin = ss(t / 0.4)
    if tin > 0:
        d.rounded_rectangle([px, py, px + pw, py + 210], radius=28,
                            fill=(24, 30, 56, int(235 * tin)), outline=(90, 130, 190, int(120 * tin)), width=2)
        # typing dots then message
        if t < 1.5:
            for k in range(3):
                r = 9 + 4 * max(0.0, np.sin(t * 7 - k * 0.9))
                d.ellipse([px + 60 + k * 44 - r, py + 95 - r, px + 60 + k * 44 + r, py + 95 + r],
                          fill=(140, 180, 230, 200))
        else:
            f = font(34)
            d.text((px + 40, py + 40), "Comment ça marche,", font=f, fill=(235, 242, 252, 245))
            d.text((px + 40, py + 92), "une IA ?", font=f, fill=(235, 242, 252, 245))
            cur = int(70 * (0.5 + 0.5 * np.sin(t * 6)))
            d.rectangle([px + 40 + f.getlength("une IA ?") + 12, py + 96, px + 56 + f.getlength("une IA ?") + 12, py + 130],
                        fill=(120, 210, 255, cur))
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P2 : tokens ----------------
SENT = ["JE", "PENSE", "DONC", "JE", "SUIS"]
def scene_tokens(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = font(40)
    fw = [f.getlength(w) + 36 for w in SENT]
    total = sum(fw)
    x = (TW - total) / 2
    y = int(TH * 0.36)
    for k, word in enumerate(SENT):
        a = ss((t - (4.8 + k * 0.22)) / 0.30)
        if a <= 0:
            x += fw[k]
            continue
        pop = ease_out_back(a)
        wpx = fw[k] * pop
        d.rounded_rectangle([x, y, x + wpx, y + 74], radius=14,
                            fill=(30, 44, 86, int(235 * a)), outline=(120, 190, 250, int(200 * a)), width=2)
        bb = d.textbbox((0, 0), word, font=f)
        d.text((x + (wpx - (bb[2] - bb[0])) / 2, y + 16), word, font=f,
               fill=(235, 244, 255, int(250 * a)))
        x += fw[k]
    # numbers under tokens
    if t > 6.6:
        x = (TW - total) / 2
        for k, word in enumerate(SENT):
            a = ss((t - (6.7 + k * 0.18)) / 0.35)
            rng = np.random.default_rng(100 + k)
            if a > 0:
                fx = font(22)
                for r in range(3):
                    line = " ".join(f"{rng.random()*2-1:5.2f}" for _ in range(3))
                    d.text((x, y + 92 + r * 26), line, font=fx,
                           fill=(120, 220, 255, int(215 * a)))
            x += fw[k]
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P3 : neural network ----------------
_NET = None
def net_nodes():
    global _NET
    if _NET is None:
        layers = [4, 6, 6, 3]
        nodes = []
        x0, x1 = TW * 0.16, TW * 0.84
        y0, y1 = TH * 0.30, TH * 0.62
        for li, n in enumerate(layers):
            lx = x0 + (x1 - x0) * li / (len(layers) - 1)
            col = []
            for j in range(n):
                ly = y0 + (y1 - y0) * (j + 0.5) / n
                col.append((lx, ly))
            nodes.append(col)
        edges = []
        rng = np.random.default_rng(7)
        for li in range(len(layers) - 1):
            for i, p1 in enumerate(nodes[li]):
                for j, p2 in enumerate(nodes[li + 1]):
                    if rng.random() < 0.55:
                        edges.append((p1, p2, rng.random()))
        _NET = (nodes, edges)
    return _NET

def scene_net(img, t, strength=1.0):
    im = to_img(img)
    nodes, edges = net_nodes()
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for (p1, p2, wgt) in edges:
        a = int(46 * strength * (0.5 + 0.5 * np.sin(wgt * 40 + t * 2.0)))
        d.line([p1, p2], fill=(90, 130, 200, a), width=1)
    # traveling pulses
    for k, (p1, p2, wgt) in enumerate(edges):
        if (k * 7 + int(t * 3)) % 11 == 0:
            ph = ((t * 1.4 + wgt * 3 + k * 0.13) % 1.0)
            px = p1[0] + (p2[0] - p1[0]) * ph
            py = p1[1] + (p2[1] - p1[1]) * ph
            r = 4.5
            d.ellipse([px - r, py - r, px + r, py + r], fill=(160, 230, 255, 235))
    for li, col in enumerate(nodes):
        for (nx, ny) in col:
            r = 10 + 3 * max(0.0, np.sin(t * 4 + nx * 0.05 + ny * 0.03))
            d.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(40, 70, 120, 255),
                      outline=(140, 210, 250, 235), width=2)
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P4 : the math ----------------
def scene_math(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    fm = font(46)
    fs = font(34)
    cy0 = int(TH * 0.32)
    # products
    rows = [("1.20", "× 0.42", "0.50"), ("0.80", "× 0.90", "0.72")]
    for k, (xv, wv, pv) in enumerate(rows):
        a = ss((t - (18.0 + k * 1.6)) / 0.5)
        if a <= 0:
            continue
        y = cy0 + k * 64
        d.text((TW * 0.16, y), xv, font=fm, fill=WHITE + (int(255 * a),))
        d.text((TW * 0.33, y), wv, font=fm, fill=CYAN + (int(255 * a),))
        prog = ss((t - (18.3 + k * 1.6)) / 0.9)
        val = float(pv) * prog
        d.text((TW * 0.58, y), f"= {val:.2f}", font=fm, fill=YELLOW + (int(255 * a),))
    # sum
    a1 = ss((t - 21.2) / 0.5)
    if a1 > 0:
        prog = ss((t - 21.5) / 0.9)
        y = cy0 + 2 * 64 + 16
        val = 1.22 * prog + 1.4 * prog
        d.text((TW * 0.16, y), "SOMME", font=fs, fill=DIM + (int(235 * a1),))
        d.text((TW * 0.58, y), f"+ 1.40 → {val:.2f}", font=fm, fill=YELLOW + (int(255 * a1),))
    # activation curve
    a2 = ss((t - 22.8) / 0.5)
    if a2 > 0:
        gx, gy, gw, gh = int(TW * 0.14), int(TH * 0.56), int(TW * 0.72), int(TH * 0.22)
        d.rounded_rectangle([gx, gy, gx + gw, gy + gh], radius=14, fill=(18, 26, 52, int(210 * a2)),
                            outline=(90, 130, 190, int(140 * a2)), width=2)
        pts = []
        for i in range(60):
            x01 = i / 59
            sig = 1 / (1 + np.exp(-8 * (x01 - 0.5)))
            pts.append((gx + x01 * gw, gy + gh - 14 - sig * (gh - 30)))
        d.line(pts, fill=(120, 220, 255, int(230 * a2)), width=3)
        ph = ss((t - 23.1) / 1.6)
        px = gx + ph * gw
        sig = 1 / (1 + np.exp(-8 * (ph - 0.5)))
        py = gy + gh - 14 - sig * (gh - 30)
        d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(255, 222, 60, int(255 * a2)))
        d.text((gx + gw - 120, gy + 10), f"{sig:.2f}", font=font(34), fill=YELLOW + (int(255 * a2),))
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P5 : layers ----------------
def scene_layers(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    n = 12
    y0, y1 = int(TH * 0.26), int(TH * 0.74)
    for k in range(n):
        yk = y0 + (y1 - y0) * k / (n - 1)
        lit = (t * 3.0 - k * 0.35) % 4.0 < 1.6
        a = 235 if lit else 120
        col = (120, 220, 255, a) if lit else (80, 100, 150, a)
        d.rounded_rectangle([TW * 0.30, yk - 16, TW * 0.70, yk + 16], radius=12,
                            fill=(26, 38, 74, 200), outline=col, width=3)
        d.text((TW * 0.74, yk - 14), f"{k+1:02d}", font=font(26), fill=col)
    # descending packet
    ph = (t * 0.55) % 1.0
    py = y0 + (y1 - y0) * ph
    r = 16 + 4 * np.sin(t * 9)
    d.ellipse([TW * 0.5 - r, py - r, TW * 0.5 + r, py + r], fill=(255, 222, 60, 255))
    trail = [(TW * 0.5, py - i * 26) for i in range(1, 6)]
    for (tx, ty) in trail:
        rr = 10 - i * 1.2 if (i := trail.index((tx, ty)) + 1) else 10
        d.ellipse([tx - rr, ty - rr, tx + rr, ty + rr], fill=(255, 222, 60, int(160 - i * 26)))
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P6 : prediction ----------------
CANDS = [("je", 38), ("le", 24), ("un", 21), ("notre", 9), ("mon", 8)]
def scene_predict(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    y = int(TH * 0.30)
    maxw = TW * 0.60
    win_t = 34.6
    for k, (word, pct) in enumerate(CANDS):
        a = ss((t - (31.9 + k * 0.22)) / 0.3)
        if a <= 0:
            continue
        yy = y + k * 74
        grow = ss((t - (32.2 + k * 0.22)) / 0.8)
        is_win = k == 0
        burst = ss((t - win_t) / 0.35) if is_win else 0.0
        col = YELLOW if is_win else CYAN if k == 1 else DIM
        d.text((TW * 0.12, yy), word, font=font(38), fill=col + (int(255 * a),))
        bw = maxw * (pct / 40.0) * (0.3 + 0.7 * grow) * (1 + 0.06 * burst)
        d.rounded_rectangle([TW * 0.30, yy + 4, TW * 0.30 + bw, yy + 48], radius=10,
                            fill=(int(col[0] * 0.5), int(col[1] * 0.5), int(col[2] * 0.5), int(200 * a)),
                            outline=col + (int(235 * a),), width=2)
        pv = pct * ss((t - (32.4 + k * 0.22)) / 1.0)
        d.text((TW * 0.30 + bw + 14, yy + 2), f"{pv:.0f}%", font=font(30),
               fill=col + (int(240 * a),))
        if is_win and burst > 0:
            pop = 1 + 0.08 * (1 - burst)
            d.rounded_rectangle([TW * 0.30 - 8 * pop, yy - 4 * pop, TW * 0.30 + bw + 8 * pop, yy + 56 * pop],
                                radius=12, outline=YELLOW + (int(255 * burst),), width=3)
    # loop arrow
    a2 = ss((t - 36.6) / 0.4)
    if a2 > 0:
        cx, cy2, r = TW * 0.5, TH * 0.72, 46
        ang0 = -np.pi * 0.5 + a2 * np.pi * 1.6
        pts = [(cx + r * np.cos(ang0 - i * 0.06), cy2 + r * np.sin(ang0 - i * 0.06)) for i in range(30)]
        d.line(pts, fill=(120, 220, 255, int(235 * a2)), width=5)
        hx, hy = pts[0]
        d.polygon([(hx, hy - 12), (hx - 11, hy + 8), (hx + 11, hy + 8)], fill=(120, 220, 255, int(235 * a2)))
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P7 : autocompletion ----------------
def scene_autoc(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    aL = ss((t - 39.9) / 0.4)
    aR = ss((t - 40.9) / 0.4)
    # left: phone keyboard suggestion
    if aL > 0:
        px, py = TW * 0.08, TH * 0.28
        pw = TW * 0.38
        d.rounded_rectangle([px, py, px + pw, py + 320], radius=24, fill=(24, 30, 56, int(235 * aL)),
                            outline=(90, 130, 190, int(150 * aL)), width=2)
        d.text((px + 18, py + 16), "TON CLAVIER", font=font(26), fill=DIM + (int(240 * aL),))
        d.text((px + 18, py + 64), "Je pense donc…", font=font(28), fill=WHITE + (int(245 * aL),))
        sug = "je"[: max(0, int((t - 40.6) * 2))]
        d.rounded_rectangle([px + 18, py + 120, px + pw - 18, py + 170], radius=10,
                            fill=(40, 52, 92, int(235 * aL)))
        d.text((px + 30, py + 126), sug, font=font(30), fill=CYAN + (int(235 * aL),))
        for row, keys in enumerate(["AZERTYUIOP", "QSDFGHJKLM", "WXCVBN"]):
            for ki, kk in enumerate(keys):
                kx = px + 20 + ki * (pw - 44) / 10
                ky = py + 200 + row * 36
                d.rounded_rectangle([kx, ky, kx + (pw - 44) / 10 - 5, ky + 30], radius=5,
                                    fill=(36, 46, 82, int(230 * aL)))
    # right: AI continues
    if aR > 0:
        px = TW * 0.54
        pw = TW * 0.38
        d.rounded_rectangle([px, TH * 0.28, px + pw, TH * 0.28 + 320], radius=24,
                            fill=(28, 36, 68, int(235 * aR)), outline=(120, 220, 255, int(200 * aR)), width=2)
        d.text((px + 18, TH * 0.28 + 16), "L'IA", font=font(26), fill=CYAN + (int(240 * aR),))
        full = "Je pense donc je suis, donc je doute, donc…"
        nch = int(np.clip((t - 41.3) / 2.6, 0, 1) * len(full))
        shown = full[:nch]
        fx = font(24)
        words = shown.split(" ")
        ly = TH * 0.28 + 64
        line = ""
        for wd in words:
            if fx.getlength(line + wd) > pw - 40:
                d.text((px + 18, ly), line, font=fx, fill=WHITE + (int(245 * aR),))
                ly += 34
                line = ""
            line += wd + " "
        d.text((px + 18, ly), line, font=fx, fill=WHITE + (int(245 * aR),))
        cur = int(70 * (0.5 + 0.5 * np.sin(t * 6)))
        d.rectangle([px + 20 + fx.getlength(line), ly, px + 33 + fx.getlength(line), ly + 26],
                    fill=(255, 222, 60, cur))
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P8 : training / gradient ----------------
def scene_train(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    a1 = ss((t - 46.9) / 0.4)
    if a1 > 0:
        # error counter
        err = 12.4 + (3.1 - 12.4) * ss((t - 47.2) / 4.0)
        d.text((TW * 0.14, TH * 0.27), "ERREUR", font=font(30), fill=DIM + (int(235 * a1),))
        d.text((TW * 0.14, TH * 0.305), f"{err:.1f}%", font=font(64),
               fill=YELLOW + (int(255 * a1),))
        # weight heatmap being nudged
        rng = np.random.default_rng(9)
        gx, gy = int(TW * 0.56), int(TH * 0.27)
        cs = 34
        for r in range(5):
            for c in range(5):
                v = rng.random()
                flick = 0.5 + 0.5 * np.sin(t * 6 + r * 2 + c * 3)
                v = np.clip(v * 0.7 + flick * 0.5, 0, 1)
                col = (int(30 + 90 * v), int(40 + 160 * v), int(80 + 170 * v), int(215 * a1))
                d.rectangle([gx + c * cs, gy + r * cs, gx + c * cs + cs - 3, gy + r * cs + cs - 3], fill=col)
    # gradient descent curve
    a2 = ss((t - 50.7) / 0.5)
    if a2 > 0:
        gx, gy, gw, gh = int(TW * 0.12), int(TH * 0.55), int(TW * 0.76), int(TH * 0.22)
        d.rounded_rectangle([gx, gy, gx + gw, gy + gh], radius=14, fill=(18, 26, 52, int(210 * a2)),
                            outline=(90, 130, 190, int(140 * a2)), width=2)
        pts = []
        for i in range(80):
            x01 = i / 79
            yy = 0.15 + 0.85 * (x01 - 0.5) ** 2 * 4
            pts.append((gx + x01 * gw, gy + gh - 16 - yy * (gh - 30)))
        d.line(pts, fill=(120, 220, 255, int(230 * a2)), width=3)
        ph = ss((t - 51.0) / 2.2)
        px = gx + (0.5 + (0.08 - 0.5) * (1 - ph)) * gw  # slide toward min at 0.08? keep simple: 0->min
        px = gx + (1 - ph * 0.84) * gw
        x01 = (px - gx) / gw
        yy = 0.15 + 0.85 * (x01 - 0.5) ** 2 * 4
        py = gy + gh - 16 - yy * (gh - 30)
        d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(255, 222, 60, int(255 * a2)))
        d.text((gx + 14, gy + 10), "∇ DESCENTE DE GRADIENT", font=font(24),
               fill=CYAN + (int(235 * a2),))
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- P9 : counter punchline ----------------
def scene_counter(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    a = ss((t - 53.9) / 0.5)
    if a <= 0:
        return to_arr(im)
    d.text((TW * 0.5, TH * 0.30), "MULTIPLICATIONS", font=font(38), fill=DIM + (int(245 * a),), anchor="mm")
    d.text((TW * 0.5, TH * 0.345), "PAR SECONDE", font=font(38), fill=DIM + (int(245 * a),), anchor="mm")
    prog = ss((t - 54.4) / 3.0)
    val = int(100_000_000_000 * (prog ** 2.2))
    txt = f"{val:,}".replace(",", " ")
    d.text((TW * 0.5, TH * 0.45), txt, font=font(56), fill=YELLOW + (int(255 * a),), anchor="mm")
    a2 = ss((t - 57.6) / 0.35)
    if a2 > 0:
        d.text((TW * 0.5, TH * 0.60), "PAS DE MAGIE.", font=font(52), fill=WHITE + (int(255 * a2),), anchor="mm")
    a3 = ss((t - 58.3) / 0.35)
    if a3 > 0:
        d.text((TW * 0.5, TH * 0.665), "JUSTE DES MATHS.", font=font(52), fill=YELLOW + (int(255 * a3),), anchor="mm")
    im.alpha_composite(ov)
    return to_arr(im)

# ---------------- top captions (step labels) ----------------
CAPTIONS = [
    (0.9, 4.4, "UNE IA NE COMPREND RIEN", WHITE),
    (2.4, 4.4, "ELLE NE FAIT QUE DES CALCULS", YELLOW),
    (4.8, 10.4, "ÉTAPE 1 · LES TOKENS", CYAN),
    (7.0, 10.4, "CHAQUE MOT DEVIENT DES NOMBRES", WHITE),
    (10.9, 17.4, "ÉTAPE 2 · LE RÉSEAU DE NEURONES", CYAN),
    (13.6, 17.4, "DES MILLIARDS DE CONNEXIONS", WHITE),
    (18.0, 25.4, "LE CALCUL, CONCRÈTEMENT", CYAN),
    (20.4, 25.4, "MULTIPLIER → ADDITIONNER → ACTIVER", WHITE),
    (25.9, 31.4, "COUCHE APRÈS COUCHE", CYAN),
    (28.4, 31.4, "L'INFORMATION SE RAFFINE", WHITE),
    (31.9, 39.4, "ÉTAPE 3 · LE MOT SUIVANT", CYAN),
    (34.8, 39.4, "LE PLUS PROBABLE GAGNE", YELLOW),
    (37.0, 39.4, "ET ON RECOMMENCE, MOT PAR MOT", WHITE),
    (39.9, 46.4, "UNE SUPER-AUTOCOMPLÉTION ?", CYAN),
    (46.9, 50.6, "MAIS D'OÙ VIENNENT LES POIDS ?", CYAN),
    (47.4, 50.6, "L'ENTRAÎNEMENT CORRIGE L'ERREUR", WHITE),
    (50.9, 53.4, "DESCENTE DE GRADIENT", CYAN),
    (54.0, 59.6, "100 MILLIARDS DE CALCULS / SECONDE", YELLOW),
]

def draw_captions(img, t):
    im = to_img(img)
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for t0, t1, txt, col in CAPTIONS:
        if not (t0 <= t <= t1):
            continue
        a = ss((t - t0) / 0.25) * ss((t1 - t) / 0.25)
        size = 40
        f = font(size)
        while f.getlength(txt) > TW * 0.88 and size > 26:
            size -= 2
            f = font(size)
        y = int(TH * 0.115)
        bb = d.textbbox((0, 0), txt, font=f)
        d.rounded_rectangle([TW / 2 - (bb[2] - bb[0]) / 2 - 20, y - 12,
                             TW / 2 + (bb[2] - bb[0]) / 2 + 20, y + (bb[3] - bb[1]) + 22],
                            radius=12, fill=(10, 14, 30, int(150 * a)))
        d.text((TW / 2 + 2, y + 3), txt, font=f, fill=(0, 0, 0, int(200 * a)), anchor="ma")
        d.text((TW / 2, y), txt, font=f, fill=col + (int(255 * a),), anchor="ma",
               stroke_width=2, stroke_fill=(4, 8, 18, int(255 * a)))
    im.alpha_composite(ov)
    return to_arr(im)
