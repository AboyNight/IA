"""Mnemiopsis leidyi — procedural cinematic renderer.
Transparent ctenophore, iridescent comb rows, deep-blue water. Bases cached, shimmer per-frame.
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
    return np.asarray(im.resize((w, h), Image.BILINEAR), np.float32) / 255.0

def fbm(w, h, seed, octaves=4, base=3):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * _resize(_rand_grid(max(2, base * 2 ** o), max(2, base * 2 ** o), seed + o * 17), w, h)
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
                       fillcolor=(2, 4, 10))
    return np.asarray(out, np.float32) / 255.0

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def ss(x):
    return float(ease(x))

def hue_rgb(h, s=0.9, v=1.0):
    """h in [0,1) -> rgb 0-255."""
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p = v * (1 - s); q = v * (1 - f * s); tt = v * (1 - (1 - f) * s)
    r, g, b = [(v, tt, p), (q, v, p), (p, v, tt), (p, q, v), (tt, p, v), (v, p, q)][i]
    return (int(r * 255), int(g * 255), int(b * 255))

# ---------------- deep water background (cached) ----------------
def render_water(seed=60):
    h, w = TH, TW
    img = vgrad(h, w, (6, 18, 44), (1, 4, 12), exp=1.1)
    # god rays from top
    xs = np.linspace(0, 1, w, dtype=np.float32)
    rays = (0.5 + 0.5 * np.sin(xs * 34 + 0.8)) * (0.5 + 0.5 * np.sin(xs * 13 - 2.0))
    rays = np.clip(rays, 0, 1) ** 2.6
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    fade = np.clip((0.85 - rows) / 0.85, 0, 1) ** 1.7
    img = img + (rays[None, :] * fade)[:, :, None] * C((60, 130, 190))[None, None, :] * 0.30
    # caustic glow blobs
    n = fbm(w, h, seed, octaves=5, base=4)
    img = img + C((30, 90, 140))[None, None, :] * np.clip(n - 0.55, 0, 1)[:, :, None] * 0.55
    # marine snow
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(seed + 5)
    for _ in range(240):
        px, py = r.random() * w, r.random() * h
        br = int(30 + r.random() * 80)
        rr = 1 + r.random() * 2.2
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(br, int(br * 1.2), int(br * 1.5)))
    img = blur_rgb(np.asarray(im, np.float32) / 255.0, 0.8)
    return img

def vgrad(h, w, c0, c1, exp=1.0):
    t = (np.linspace(0, 1, h, dtype=np.float32) ** exp)[:, None, None]
    a = C(c0)[None, None, :] * np.ones((h, w, 1), np.float32)
    b = C(c1)[None, None, :] * np.ones((h, w, 1), np.float32)
    return a + (b - a) * t

# ---------------- ctenophore ----------------
def body_profile(X, Y, cx, cy, rx, ry, tilt_deg=0.0):
    """Body mask + radial coordinate for an ellipsoid with slight lobes."""
    a = np.deg2rad(tilt_deg)
    xr = (X - cx) * np.cos(a) + (Y - cy) * np.sin(a)
    yr = -(X - cx) * np.sin(a) + (Y - cy) * np.cos(a)
    # slight aboral taper (rear narrower)
    taper = 1 + 0.16 * np.clip(yr / ry, -1, 1)
    d = np.sqrt((xr / (rx * taper)) ** 2 + (yr / ry) ** 2)
    return d, xr, yr

def render_cteno_base(water, seed=10, cx=0.5, cy=0.52, rx=0.30, ry=0.40, tilt=-8.0, scale=1.0):
    """Transparent body + rim + faint canals; comb rows drawn per-frame (shimmer)."""
    h, w = TH, TW
    X, Y = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32),
                       np.linspace(0, 1, h, dtype=np.float32))
    img = water.copy()
    rx *= scale; ry *= scale
    dist, xr, yr = body_profile(X, Y, cx, cy, rx, ry, tilt)
    inside = np.clip(1.25 * (1 - dist), 0, 1)
    body = blur_mask(np.clip(inside * 2.5, 0, 1), 3)
    gel = fbm(w, h, seed + 3, octaves=5, base=5)
    # translucent gel: brightens background slightly, blue-cyan tint
    tint = C((110, 190, 210))[None, None, :] * np.ones((h, w, 1), np.float32)
    img = img * (1 - body[:, :, None] * 0.35) + tint * body[:, :, None] * 0.16
    img = img + tint * (gel * body)[:, :, None] * 0.10
    # inner canals (faint curved lines)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    rr = np.random.default_rng(seed + 9)
    for k in range(6):
        ph = rr.random() * 6.28
        pts = []
        for s in np.linspace(0.15, 0.85, 26):
            xx = cx + 0.16 * np.sin(s * 5 + ph) * (0.4 + 0.6 * np.sin(s * np.pi))
            yy = cy - ry * 0.8 + s * ry * 1.6 * 0.8
            pts.append((xx * w, yy * h))
        dr.line(pts, fill=(120, 180, 205), width=2)
    img = np.asarray(im, np.float32) / 255.0
    # bright rim
    rim = np.clip(1 - np.abs(dist - 0.92) * 22, 0, 1) * np.clip(inside * 3, 0, 1)
    rim = blur_mask(rim, 1.6)
    img = img + C((150, 220, 240))[None, None, :] * rim[:, :, None] * 0.55
    # two oral lobes (faint, lower half)
    l1, _, _ = body_profile(X, Y, cx - 0.10, cy + 0.16, rx * 0.55, ry * 0.34, tilt - 14)
    l2, _, _ = body_profile(X, Y, cx + 0.10, cy + 0.16, rx * 0.55, ry * 0.34, tilt + 14)
    lobes = blur_mask(np.clip((1.3 * (1 - l1)), 0, 1) * 0.8 + np.clip((1.3 * (1 - l2)), 0, 1) * 0.8, 5)
    img = img + C((90, 170, 200))[None, None, :] * lobes[:, :, None] * 0.10
    return np.clip(img, 0, 1), body

def comb_rows(img, t, cx=0.5, cy=0.52, rx=0.30, ry=0.40, tilt=-8.0, scale=1.0,
              rows=8, shimmer=1.0, intensity=1.0):
    """Iridescent comb plates along meridian curves: smooth spectral gradient
    sliding along each row (diffraction look), drawn additively with a glow pass."""
    h, w = TH, TW
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    ov = Image.new("RGB", (w, h), (0, 0, 0))
    d = ImageDraw.Draw(ov)
    rx *= scale; ry *= scale
    a = np.deg2rad(tilt)
    NS = 64
    for k in range(rows):
        phi = -0.85 + 1.7 * k / (rows - 1)   # spread across visible hemisphere
        sx = np.sin(phi)
        pts = []
        for i in range(NS):
            s = i / (NS - 1)
            th = np.pi * s
            px = cx + rx * sx * np.sin(th)
            py = cy - ry * np.cos(th)
            xr = (px - cx) * np.cos(a) - (py - cy) * np.sin(a)
            yr2 = (px - cx) * np.sin(a) + (py - cy) * np.cos(a)
            pts.append(((cx + xr) * w, (cy + yr2) * h))
        # comb plates: rainbow band sliding along the row
        for i in range(0, NS - 1, 2):
            s = i / (NS - 1)
            hue = (s * 1.6 + t * 0.45 + k * 0.085) % 1.0
            br = 0.62 + 0.38 * np.sin(s * 26 - t * 7.5 + k * 1.3)
            br = max(0.0, br) * shimmer * intensity
            col = tuple(int(c * br) for c in hue_rgb(hue, s=0.82, v=1.0))
            x0, y0 = pts[i]; x1, y1 = pts[i + 1]
            nx, ny = (y1 - y0), -(x1 - x0)
            ln = np.hypot(nx, ny) + 1e-6
            nx, ny = nx / ln * 6.5, ny / ln * 6.5
            d.line([x0 - nx, y0 - ny, x0 + nx, y0 + ny], fill=col, width=3)
    glow = ov.filter(ImageFilter.GaussianBlur(2.6))
    add = (np.asarray(ov, np.float32) / 255.0) * 0.95 + (np.asarray(glow, np.float32) / 255.0) * 0.55
    return np.clip(np.asarray(base, np.float32) / 255.0 + add, 0, 1)

# ---------------- pore animation (rear pole region) ----------------
def pore_overlay(img, t, cx, cy, open_amt, zoom_ref=1.0):
    """Small temporary pore at rear pole: soft dark ellipse + ripple rings. Non-graphic."""
    if open_amt <= 0.001:
        return img
    h, w = img.shape[:2]
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    R = 16 * open_amt * zoom_ref
    d.ellipse([cx - R, cy - R * 0.8, cx + R, cy + R * 0.8], fill=(8, 14, 26, int(210 * open_amt)))
    d.ellipse([cx - R, cy - R * 0.8, cx + R, cy + R * 0.8],
              outline=(160, 220, 240, int(180 * open_amt)), width=2)
    for k in range(2):
        rr = R * (1.5 + k * 0.9) * (0.8 + 0.2 * np.sin(t * 3 + k))
        al = int(90 * open_amt * (1 - k * 0.4))
        d.ellipse([cx - rr, cy - rr * 0.8, cx + rr, cy + rr * 0.8],
                  outline=(140, 210, 235, al), width=1)
    base.alpha_composite(ov)
    return np.asarray(base.convert("RGB"), np.float32) / 255.0

# ---------------- jellyfish sprite (comparison) ----------------
def render_jelly(seed=4, scale=1.0):
    w, h = int(180 * scale), int(240 * scale)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([w * 0.08, h * 0.05, w * 0.92, h * 0.55], fill=(120, 180, 200, 110),
              outline=(180, 230, 245, 200))
    for k in range(7):
        x0 = w * (0.15 + 0.1 * k)
        pts = [(x0 + 6 * np.sin(0.3 * j + k), h * 0.55 + j * h * 0.16) for j in range(10)]
        d.line(pts, fill=(150, 210, 230, 140), width=2)
    return im

def render_cteno_sprite(seed=6, scale=1.0):
    w, h = int(150 * scale), int(210 * scale)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([w * 0.15, h * 0.08, w * 0.85, h * 0.92], fill=(110, 175, 195, 120),
              outline=(170, 225, 240, 200))
    for k in range(4):
        x0 = w * (0.28 + 0.15 * k)
        d.line([x0, h * 0.10, x0, h * 0.90], fill=(220, 240, 250, 150), width=2)
    return im

# ---------------- clock ----------------
def clock_face(t, label, sweep_frac, radius=90):
    size = radius * 2 + 100
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = size / 2
    d.ellipse([c - radius, c - radius, c + radius, c + radius],
              outline=(170, 220, 240, 220), width=5)
    for k in range(12):
        a = np.pi * 2 * k / 12
        d.line([c + 0.85 * radius * np.cos(a), c + 0.85 * radius * np.sin(a),
                c + 0.95 * radius * np.cos(a), c + 0.95 * radius * np.sin(a)],
               fill=(170, 220, 240, 180), width=3)
    a = -np.pi / 2 + np.pi * 2 * sweep_frac
    d.line([c, c, c + 0.72 * radius * np.cos(a), c + 0.72 * radius * np.sin(a)],
           fill=(255, 222, 60, 255), width=6)
    f = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", 34)
    bb = d.textbbox((0, 0), label, font=f)
    d.text((c - (bb[2] - bb[0]) / 2, c + radius + 8), label, font=f, fill=(255, 255, 255, 235))
    return im
