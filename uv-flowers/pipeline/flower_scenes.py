"""UV Flowers — procedural cinematic renderer: macro flower, bee, UV false-color science views.

All scene bases are static and cached; per-frame work is camera warp + dynamic overlays.
Colors 0-255 via C(), images float 0-1.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TW, TH = 756, 1344

def C(c):
    return np.array(c, np.float32) / 255.0

def _rand_grid(w, h, seed):
    return np.random.default_rng(seed).random((h, w)).astype(np.float32)

def _resize(arr, w, h):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L")
    return np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0

def fbm(w, h, seed, octaves=4, base=3):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = _rand_grid(max(2, base * 2 ** o), max(2, base * 2 ** o), seed + o * 17)
        out += amp * _resize(g, w, h)
        tot += amp; amp *= 0.55
    return out / tot

def blur_rgb(img, r):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0

def blur_mask(m, r):
    im = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8), "L")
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
                       fillcolor=(6, 10, 8))
    return np.asarray(out, np.float32) / 255.0

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def ss(x):
    return float(ease(x))

# ============================================================
# Flower rendering
# ============================================================
def _petal_img(length, width, base_col, tip_col, seed, veins=7):
    """Single petal rendered in local coords (u across, v along)."""
    w = int(width); h = int(length)
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    u = (np.linspace(-1, 1, w, dtype=np.float32)[None, :] * np.ones((h, 1), np.float32))
    halfw = np.sin(np.clip(v, 0, 0.999999) * np.pi) ** 0.75 * 0.92
    body = np.clip(1 - (np.abs(u) / (halfw + 1e-5)) ** 2.4, 0, 1)
    body = np.clip(body - 0.0, 0, 1)
    n = fbm(w, h, seed, octaves=4, base=4)
    grad = base_col[None, None, :] * (1 - v[:, :, None]) + tip_col[None, None, :] * v[:, :, None]
    img = grad * (0.86 + 0.22 * n[:, :, None])
    # central vein + side veins
    for k in range(-veins // 2, veins // 2 + 1):
        off = k / max(1, veins * 0.55)
        vein = np.exp(-((u - off * v) / 0.045) ** 2)
        img *= (1 - vein * 0.10 * (0.4 + 0.6 * v))[:, :, None]
    vein = np.exp(-((u) / 0.025) ** 2)
    img *= (1 - vein * 0.16)[:, :, None]
    # darker rim
    rim = np.clip(1 - body, 0, 1)
    img = img * body[:, :, None] + np.array((210, 170, 60), np.float32) / 255.0 * rim[:, :, None] * 0.12
    a = blur_mask(body, 1.2)
    return img, a

def render_flower(seed=10, petals=13, cx=0.5, cy=0.58, scale=1.0,
                  base_col=(238, 190, 40), tip_col=(252, 232, 120),
                  heart_col=(190, 110, 20), uv=None):
    """uv: None (normal) or function(row_uv) applied as darkness on petals for nectar guides."""
    h, w = TH, TW
    X, Y = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32),
                       np.linspace(0, 1, h, dtype=np.float32))
    img = render_garden_bg(seed + 100)
    layer = np.zeros((h, w, 3), np.float32)
    amask = np.zeros((h, w), np.float32)
    cxp, cyp = cx * w, cy * h
    L = 0.44 * h * scale
    Wd = 0.16 * h * scale
    rng = np.random.default_rng(seed)
    order = np.arange(petals)
    for i in order:
        ang = 360.0 * i / petals + rng.uniform(-4, 4)
        pl = L * rng.uniform(0.88, 1.06)
        pw = Wd * rng.uniform(0.9, 1.15)
        pi, pa = _petal_img(pl, pw, np.array(base_col, np.float32),
                            np.array(tip_col, np.float32), seed + i * 7)
        light = 0.72 + 0.55 * max(0.0, np.cos(np.deg2rad(ang) - (-2.4)))
        pi = pi * light
        if uv is not None:
            v = np.linspace(0, 1, pi.shape[0], dtype=np.float32)[:, None] * np.ones((1, pi.shape[1]), np.float32)
            u = np.linspace(-1, 1, pi.shape[1], dtype=np.float32)[None, :] * np.ones((pi.shape[0], 1), np.float32)
            d = uv(u, v)
            pi = pi * (1 - d[:, :, None])
        pim = Image.fromarray((np.clip(pi, 0, 1) * 255).astype(np.uint8))
        pam = Image.fromarray((np.clip(pa, 0, 1) * 255).astype(np.uint8), "L")
        pim = pim.rotate(-ang + 90, resample=Image.BILINEAR, expand=True)
        pam = pam.rotate(-ang + 90, resample=Image.BILINEAR, expand=True)
        p = np.asarray(pim, np.float32) / 255.0
        a = np.asarray(pam, np.float32) / 255.0
        ph, pw2 = a.shape
        # petal grows from center outward along angle
        rad = np.deg2rad(ang)
        ox = cxp + np.cos(rad) * pl * 0.34
        oy = cyp + np.sin(rad) * pl * 0.34
        x0, y0 = int(ox - pw2 / 2), int(oy - ph / 2)
        x1, y1 = x0 + pw2, y0 + ph
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        sub_a = a[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, None]
        sub_p = p[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        reg_a = amask[sy0:sy1, sx0:sx1, None]
        reg_p = layer[sy0:sy1, sx0:sx1]
        layer[sy0:sy1, sx0:sx1] = reg_p * (1 - sub_a) + sub_p * sub_a
        amask[sy0:sy1, sx0:sx1] = np.maximum(amask[sy0:sy1, sx0:sx1], sub_a[:, :, 0])
    img = img * (1 - amask[:, :, None]) + layer * amask[:, :, None]
    # flower heart
    R = 0.075 * h * scale
    d2 = (X - cx) ** 2 + ((Y - cy) * h / w) ** 2
    heart = np.exp(-d2 / (2 * (R / w) ** 2 * 0.55))
    hn = fbm(w, h, seed + 55, octaves=5, base=24)
    hcol = C(heart_col)[None, None, :] * np.ones((h, w, 1), np.float32) * (0.55 + 0.75 * hn[:, :, None])
    hh = blur_mask(heart, 2)
    img = img * (1 - hh[:, :, None]) + hcol * hh[:, :, None]
    img = img + C((255, 230, 160))[None, None, :] * blur_mask(heart, 9)[:, :, None] * 0.18
    # stamens: crisp bright dots
    r = np.random.default_rng(seed + 77)
    im2 = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d2d = ImageDraw.Draw(im2)
    for _ in range(120):
        a = r.random() * 6.283; rr = r.random() ** 0.6 * R * 0.85
        px, py = cxp + np.cos(a) * rr, cyp + np.sin(a) * rr
        br = int(200 + r.random() * 55)
        d2d.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=(br, br, int(br * 0.75)))
    img = np.asarray(im2, np.float32) / 255.0
    return img, amask

def render_garden_bg(seed=200, blur=14):
    h, w = TH, TW
    img = vgrad_local(h, w, (60, 96, 46), (26, 48, 30), exp=1.2)
    r = np.random.default_rng(seed)
    bokeh = Image.new("RGB", (w, h), 0)
    db = ImageDraw.Draw(bokeh)
    for _ in range(26):
        bx, by = r.random() * w, r.random() * h
        br = 40 + r.random() * 150
        g = int(40 + r.random() * 90)
        db.ellipse([bx - br, by - br * 0.8, bx + br, by + br * 0.8], fill=(g, int(g * 1.25), int(g * 0.55)))
    bokeh = np.asarray(bokeh.filter(ImageFilter.GaussianBlur(30)), np.float32) / 255.0
    img = img + bokeh * 0.55
    n = fbm(w, h, seed + 3, octaves=5, base=6)
    img = img * (0.78 + 0.42 * n[:, :, None])
    # sun glow top-left
    X, Y = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32), np.linspace(0, 1, h, dtype=np.float32))
    sun = np.exp(-(((X - 0.18) ** 2) * 6 + ((Y - 0.10) ** 2) * 9))
    img = img + C((255, 244, 200))[None, None, :] * sun[:, :, None] * 0.35
    return blur_rgb(np.clip(img, 0, 1), blur)

def vgrad_local(h, w, c0, c1, exp=1.0):
    t = (np.linspace(0, 1, h, dtype=np.float32) ** exp)[:, None, None]
    a = C(c0)[None, None, :] * np.ones((h, w, 1), np.float32)
    b = C(c1)[None, None, :] * np.ones((h, w, 1), np.float32)
    return a + (b - a) * t

# UV nectar-guide pattern: dark bullseye center + streaks along petal veins
def uv_pattern(u, v):
    d1 = np.exp(-(v ** 2) * 9.0) * np.exp(-(u ** 2) * 3.0)          # base of petal dark
    d2 = np.exp(-((v - 0.45) / 0.30) ** 2) * np.exp(-(u ** 2) * 1.2) * 0.55
    star = np.abs(np.sin(u * 9.0)) * np.exp(-(v ** 2) * 3.0) * 0.35
    return np.clip(d1 + d2 + star * 0.6, 0, 0.85)

def uv_pattern_center(u, v):
    return np.clip(np.exp(-(v ** 2) * 14.0) * np.exp(-(u ** 2) * 1.6), 0, 0.9)

# False-color scientific visualization (clearly not "real bee colors")
def false_color(img, strength):
    """Duotone false-color: luminance -> violet-black to yellow-green scientific ramp."""
    luma = img @ np.array([0.299, 0.587, 0.114], np.float32)[:, None]
    l = np.clip(luma, 0, 1)
    lo = C((24, 10, 60)); hi = C((220, 250, 120))
    fc = lo[None, None, :] * (1 - l) + hi[None, None, :] * l
    fc += C((255, 60, 140))[None, None, :] * np.clip(l - 0.75, 0, 1) * 0.5
    return img * (1 - strength) + fc * strength

# ============================================================
# Bee sprite
# ============================================================
def render_bee(seed=5, wing_phase=0.0, scale=1.0):
    """Stylized-realistic bee facing right, returns RGBA numpy."""
    w, h = int(260 * scale), int(220 * scale)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # abdomen (striped) lower-left
    d.ellipse([10, h * 0.45, w * 0.55, h * 0.95], fill=(52, 40, 28, 255))
    for k in range(4):
        x0 = 16 + k * (w * 0.13)
        d.ellipse([x0, h * 0.47, x0 + w * 0.06, h * 0.93], fill=(228, 190, 60, 255))
    # thorax fuzzy golden
    th = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dt = ImageDraw.Draw(th)
    dt.ellipse([w * 0.42, h * 0.30, w * 0.78, h * 0.72], fill=(198, 150, 52, 255))
    r = np.random.default_rng(seed)
    for _ in range(700):
        a = r.random() * 6.283; rr = r.random() ** 0.5
        px = w * 0.60 + np.cos(a) * rr * w * 0.17
        py = h * 0.51 + np.sin(a) * rr * h * 0.20
        ln = 4 + r.random() * 7
        angd = a + np.pi / 2 + r.uniform(-0.5, 0.5)
        dt.line([px, py, px + np.cos(angd) * ln, py + np.sin(angd) * ln],
                fill=(222, 180, 84, 255), width=1)
    im.alpha_composite(th)
    d = ImageDraw.Draw(im)
    # head + compound eyes
    d.ellipse([w * 0.72, h * 0.36, w * 0.95, h * 0.66], fill=(38, 30, 24, 255))
    d.ellipse([w * 0.80, h * 0.38, w * 0.95, h * 0.56], fill=(18, 14, 12, 255))
    d.ellipse([w * 0.83, h * 0.41, w * 0.91, h * 0.47], fill=(90, 110, 130, 255))
    # wings (two phases)
    wa = int(26 * abs(np.sin(wing_phase * np.pi)))
    for sgn in (1, -1):
        box = [w * 0.50, h * (0.02 + 0.05 * sgn * wing_phase), w * 1.02, h * (0.42 + 0.08 * sgn * wing_phase)]
        d.ellipse(box, fill=(210, 228, 240, 90), outline=(240, 248, 255, 140))
    # legs
    for k in range(3):
        x0 = w * (0.40 + k * 0.12)
        d.line([x0, h * 0.70, x0 - 14, h * 0.88], fill=(40, 32, 24, 255), width=4)
    # antennae
    d.line([w * 0.90, h * 0.36, w * 1.00, h * 0.22], fill=(30, 24, 18, 255), width=3)
    return im

def bee_to_layer(bee_im, cx, cy, rot=0.0, scl=1.0):
    """Composite bee RGBA into full-res layer at center (cx,cy)."""
    if rot != 0.0 or scl != 1.0:
        bee_im = bee_im.rotate(rot, resample=Image.BILINEAR, expand=True)
        if scl != 1.0:
            nw, nh = int(bee_im.width * scl), int(bee_im.height * scl)
            bee_im = bee_im.resize((nw, nh), Image.BILINEAR)
    lay = Image.new("RGBA", bee_im.size, (0, 0, 0, 0))
    return bee_im, (int(cx - bee_im.width / 2), int(cy - bee_im.height / 2))

# ============================================================
# Compound eye macro
# ============================================================
def render_compound_eye(t, seed=9):
    """Hexagonal lenslet grid, breathing micro-motion."""
    w, h = TW, TH
    img = vgrad_local(h, w, (26, 22, 18), (8, 7, 6), exp=1.1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    X = xx / w; Y = yy / h
    # slight spherical curvature
    cx, cy = 0.5, 0.55
    rr = np.sqrt((X - cx) ** 2 + ((Y - cy) * h / w) ** 2)
    size = 0.052
    a = np.arctan2((Y - cy) * h / w, X - cx)
    # hex grid
    row = np.floor(Y / (size * 0.86))
    colm = np.floor(X / size)
    off = (row % 2) * 0.5
    fx = X - (colm + off) * size
    fy = Y - row * (size * 0.86)
    dcell = np.sqrt(fx ** 2 + fy ** 2)
    lens = np.clip(1 - dcell / (size * 0.52), 0, 1)
    # per-cell phase for shimmer
    ph = np.sin(colm * 2.3 + row * 1.7 + t * 1.5) * 0.5 + 0.5
    shade = 0.35 + 0.65 * ph
    col = C((96, 130, 150))[None, None, :] * np.ones((h, w, 1), np.float32)
    spec = np.exp(-((fx - 0.008) ** 2 + (fy - 0.008) ** 2) / (2 * (size * 0.10) ** 2))
    eye = img * (1 - lens[:, :, None] * 0.9) + col * lens[:, :, None] * shade[:, :, None] * 0.9
    eye += C((220, 240, 255))[None, None, :] * spec[:, :, None] * 0.9
    eye += C((255, 240, 210))[None, None, :] * blur_mask(np.exp(-rr ** 2 * 2.5), 30)[:, :, None] * 0.12
    eye *= (1 - 0.5 * np.clip(rr - 0.25, 0, 1)[:, :, None])
    return np.clip(eye, 0, 1)

# ============================================================
# Wavelength spectrum
# ============================================================
def wavelength_to_rgb(lam):
    """Approximate visible spectrum color for 380-750nm."""
    if lam < 380: return (70, 0, 140)
    if lam < 440:
        x = (lam - 380) / 60; return (int(98 + 60 * x), 0, int(190 - 30 * x))
    if lam < 490:
        x = (lam - 440) / 50; return (158, int(180 * x), 160)
    if lam < 510:
        x = (lam - 490) / 20; return (int(158 - 100 * x), 180, int(160 + 60 * x))
    if lam < 580:
        x = (lam - 510) / 70; return (58, 180, int(220 - 190 * x))
    if lam < 645:
        x = (lam - 580) / 65; return (int(58 + 160 * x), 180 - int(70 * x), 30)
    return (218, 110, 30)

def draw_spectrum(d, x0, x1, y, hgt, uv_marker=0.0):
    n = 200
    for i in range(n):
        lam = 300 + (750 - 300) * i / n
        c = wavelength_to_rgb(max(380, lam))
        alpha = 70 if lam < 380 else 255
        xx = x0 + (x1 - x0) * i / n
        d.rectangle([xx, y, xx + (x1 - x0) / n + 1, y + hgt], fill=c + (alpha,))
    if uv_marker > 0:
        xx = x0 + (x1 - x0) * (uv_marker * (380 - 300) + 300 - 300) / 450
        d.ellipse([xx - 16, y - 16, xx + 16, y + 16], outline=(255, 255, 255, 255), width=4)
