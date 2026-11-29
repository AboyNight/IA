"""Blood Falls — procedural cinematic scene renderer (numpy/PIL). All colors 0-255, images float 0-1."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IW, IH = 540, 960            # internal render res (upscaled 2x at the end)
TW, TH = 756, 1344           # texture res with camera headroom (~1.4x)

def C(c):
    return np.array(c, np.float32) / 255.0

# ---------- noise helpers ----------
def _rand_grid(w, h, seed):
    r = np.random.default_rng(seed)
    return r.random((h, w)).astype(np.float32)

def _resize(arr, w, h):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L")
    return np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0

def fbm(w, h, seed, octaves=4, base=3):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = _rand_grid(max(2, base * 2 ** o), max(2, base * 2 ** o), seed + o * 17)
        out += amp * _resize(g, w, h)
        tot += amp
        amp *= 0.55
    return out / tot

class ScrollNoise:
    def __init__(self, seed, gw=340, gh=640):
        self.seed = seed
    def sample(self, w, h, ox=0.0, oy=0.0, zoom=1.0, octaves=4):
        out = np.zeros((h, w), np.float32)
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            g = _rand_grid(max(2, 48 * 2 ** o), max(2, 90 * 2 ** o), self.seed + o * 31)
            n = _resize(g, w * 2, h * 2)
            ww = max(2, int(w * 2 / (zoom * (2 ** o)))); hh = max(2, int(h * 2 / (zoom * (2 ** o))))
            x0 = int(ox * (60 + 40 * o)) % max(1, n.shape[1] - ww - 2)
            y0 = int(oy * (60 + 40 * o)) % max(1, n.shape[0] - hh - 2)
            win = n[y0:y0 + hh, x0:x0 + ww]
            out += amp * _resize(win, w, h)
            tot += amp; amp *= 0.55
        return out / tot

def vgrad(h, w, c0, c1, exp=1.0):
    t = (np.linspace(0, 1, h, dtype=np.float32) ** exp)[:, None, None]
    a = C(c0)[None, None, :] * np.ones((h, w, 1), np.float32)
    b = C(c1)[None, None, :] * np.ones((h, w, 1), np.float32)
    return a + (b - a) * t

def blur_rgb(img, r):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255.0

def blur_mask(m, r):
    im = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8), "L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255.0

# ---------- palette ----------
SKY_TOP = (10, 24, 46); SKY_LOW = (150, 168, 172)
ICE_DARK = (66, 96, 118); ICE_LIT = (188, 214, 224)
RUST = (168, 44, 18); RUST_BRIGHT = (238, 92, 34)

def sky(h, w, dusk=0.0):
    g = vgrad(h, w, SKY_TOP, SKY_LOW, exp=1.4)
    clouds = fbm(w, h, 101, octaves=5, base=3)[:, :, None]
    g = g * (0.86 + 0.28 * clouds)
    if dusk > 0:
        warm = C((214, 120, 70))[None, None, :]
        band = np.exp(-((np.linspace(0, 1, h, dtype=np.float32) - 0.42) / 0.16) ** 2)[:, None, None]
        g = g + warm * band * dusk * 0.55
    return np.clip(g, 0, 1.2)

def ridge_mask(w, h, base_y, amp, seed, rough=4):
    r = fbm(w, 1, seed, octaves=5, base=rough)[0]
    r = (r - r.min()) / max(1e-5, (r.max() - r.min()))
    yy = base_y - amp * r
    rows = np.arange(h, dtype=np.float32)[:, None]
    return (rows > yy[None, :]).astype(np.float32)

def ice_tex(h, w, seed):
    n = fbm(w, h, seed, octaves=5, base=6)
    vert = fbm(w, h * 6, seed + 3, octaves=4, base=18)
    vert = _resize(vert[::6], w, h)
    return (0.65 * n + 0.35 * vert)[:, :, None]

def glacier_face(h, w, seed=31):
    tex = ice_tex(h, w, seed)
    base = vgrad(h, w, ICE_LIT, ICE_DARK, exp=0.9)
    img = base * (0.55 + 0.75 * tex)
    shade = fbm(w, h, seed + 9, octaves=3, base=3)[:, :, None]
    img *= (0.82 + 0.36 * shade)
    return np.clip(img, 0, 1)

def add_glow(img, a, color, radius, gain):
    g = blur_mask(a, radius)[:, :, None]
    c = C(color)[None, None, :] * np.ones_like(g)
    return img + c * g * gain

def snow_ground(h, w, y0, seed=77):
    n = fbm(w, h, seed, octaves=5, base=5)
    g = vgrad(h, w, (206, 214, 222), (160, 176, 190), exp=0.8)
    img = g * (0.82 + 0.30 * n[:, :, None])
    mask = (np.arange(h, dtype=np.float32)[:, None] > y0 * h).astype(np.float32)
    return img, blur_mask(mask, 6)

def particles(h, w, pts, color, size=2, gain=1.0):
    layer = np.zeros((h, w), np.float32)
    xi = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
    yi = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
    np.add.at(layer, (yi, xi), pts[:, 2].astype(np.float32))
    layer = blur_mask(layer, size)
    return C(color)[None, None, :] * layer[:, :, None] * gain

def falls_streak(h, w, cx_frac, top_frac, width_frac, t, intensity=1.0, seed=57):
    ys = np.linspace(0, 1, h, dtype=np.float32)
    xs = np.linspace(0, 1, w, dtype=np.float32)
    wob = fbm(1, h, seed, octaves=3, base=6)[0]
    wob = (wob - wob.mean()) * 0.035
    path = cx_frac + wob[:, None] * np.ones((1, w), np.float32)
    X = np.ones((h, 1), np.float32) * xs[None, :]
    width = width_frac * (0.35 + 0.9 * ys)[:, None] * np.ones((1, w), np.float32)
    d = np.abs(X - path) / (width + 1e-5)
    core = np.exp(-(d ** 2) * 2.2)
    flow = ScrollNoise(seed).sample(w, h, oy=t * 1.6, zoom=1.0, octaves=5)
    core = core * (0.55 + 0.75 * flow)
    top_fade = np.clip((ys - top_frac) / 0.06, 0, 1)[:, None]
    bot = np.clip((0.985 - ys) / 0.05, 0, 1)[:, None]
    a = np.clip(core * top_fade * bot, 0, 1) * intensity
    col = C(RUST)[None, None, :] * np.ones((h, w, 1), np.float32)
    hot = np.clip((a - 0.42) * 2.0, 0, 1)[:, :, None]
    col = col * (1 - hot * 0.45) + C(RUST_BRIGHT)[None, None, :] * hot * 0.42
    return col, np.clip(a, 0, 1)

# ---------- scenes ----------
def scene_falls_close(t, red_amt, zoom, panx=0.0, pany=0.0):
    h, w = TH, TW
    img = sky(int(h * 0.42), w, dusk=0.35)
    face = glacier_face(h - int(h * 0.42), w)
    img = np.concatenate([img, face], axis=0)
    col, a = falls_streak(h, w, 0.5, 0.46, 0.058, t, intensity=red_amt)
    ac = np.clip(a, 0, 0.92)
    img = img * (1 - ac[:, :, None]) + col * ac[:, :, None]
    img = add_glow(img, a * red_amt, RUST_BRIGHT, 14, 0.45)
    # warm rim light on the face around the falls
    rim = blur_mask(a, 26) * (1 - np.clip(a * 3, 0, 1))
    img = img + C((255, 120, 60))[None, None, :] * rim[:, :, None] * 0.12 * red_amt
    base_y = 0.86
    stain = fbm(w, h, 12, octaves=4, base=4)
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    stain_mask = np.clip((rows - base_y) / 0.08, 0, 1) * np.clip(stain * 1.4, 0, 1)
    sm = np.clip(stain_mask * red_amt, 0, 1) * 0.75
    img = img * (1 - sm[:, :, None]) + C((150, 52, 26))[None, None, :] * sm[:, :, None]
    sn = ScrollNoise(88).sample(w, h, ox=t * 0.8, oy=t * 2.2, zoom=1.2, octaves=5)
    snowm = np.clip((sn - 0.82) * 6.0, 0, 1) * 0.30
    img = img + snowm[:, :, None] * C((235, 242, 250))[None, None, :]
    return img, (zoom, panx, pany)

def scene_wide(t, zoom, panx=0.0, pany=0.0, river=False, red_amt=1.0):
    h, w = TH, TW
    img = sky(h, w, dusk=0.25)
    m1 = ridge_mask(w, h, h * 0.42, h * 0.10, 21, rough=3)
    far = vgrad(h, w, (120, 150, 168), (86, 116, 140)) * (0.8 + 0.3 * fbm(w, h, 5, octaves=4, base=4)[:, :, None])
    img = img * (1 - m1[:, :, None]) + far * m1[:, :, None]
    m2 = ridge_mask(w, h, h * 0.50, h * 0.13, 22, rough=4)
    mid = vgrad(h, w, (150, 176, 190), (108, 138, 158)) * (0.8 + 0.3 * fbm(w, h, 6, octaves=4, base=5)[:, :, None])
    img = img * (1 - m2[:, :, None]) + mid * m2[:, :, None]
    tongue = ridge_mask(w, h, h * 0.62, h * 0.10, 23, rough=5)
    gf = vgrad(h, w, ICE_LIT, (150, 178, 192), exp=0.8) * (0.75 + 0.4 * ice_tex(h, w, 33))
    img = img * (1 - tongue[:, :, None]) + gf * tongue[:, :, None]
    col, a = falls_streak(h, w, 0.46, 0.50, 0.035, t, intensity=red_amt)
    af = np.clip(a, 0, 0.95) * tongue
    img = img * (1 - af[:, :, None]) + col * af[:, :, None]
    img = add_glow(img, af * red_amt, RUST_BRIGHT, 8, 0.35)
    if river:
        rr = fbm(w, h, 44, octaves=4, base=3)
        rows = np.arange(h, dtype=np.float32)[:, None] / h
        river_m = np.clip((rows - 0.72) / 0.05, 0, 1) * np.clip((0.95 - rows) / 0.06, 0, 1)
        river_m = river_m * np.clip(rr * 1.6 - 0.25, 0, 1)
        river_m = blur_mask(river_m, 3) * 0.85 * red_amt
        img = img * (1 - river_m[:, :, None]) + C((172, 40, 20))[None, None, :] * river_m[:, :, None]
    sg, sm = snow_ground(h, w, 0.78)
    img = img * (1 - sm[:, :, None]) + sg * sm[:, :, None]
    haze = fbm(w, h, 9, octaves=4, base=3)
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    hz = np.exp(-((rows - 0.55) / 0.22) ** 2) * np.clip(haze - 0.35, 0, 1) * 0.5
    img = img + hz[:, :, None] * C((180, 200, 214))[None, None, :]
    sn = ScrollNoise(90).sample(w, h, ox=t * 0.5, oy=t * 3.0, zoom=1.2, octaves=5)
    snowm = np.clip((sn - 0.84) * 6.0, 0, 1) * 0.26
    img = img + snowm[:, :, None] * C((240, 246, 252))[None, None, :]
    return img, (zoom, panx, pany)

def scene_water_science(t, redness):
    h, w = TH, TW
    bg = vgrad(h, w, (8, 14, 26), (24, 40, 58), exp=1.2)
    n = fbm(w, h, 61, octaves=5, base=4)
    bg = bg * (0.8 + 0.35 * n[:, :, None])
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    band = np.exp(-((rows - 0.52) / 0.16) ** 2)
    flow = ScrollNoise(62).sample(w, h, ox=t * 1.8, oy=t * 0.4, zoom=1.0, octaves=5)
    band = band * (0.65 + 0.6 * flow)
    ripple = ScrollNoise(64).sample(w, h, ox=t * 2.6, oy=t * 0.2, zoom=0.8, octaves=5)
    band = band + np.abs(ripple - 0.5) * 0.5 * band
    wcol = C((190, 40, 22)) * redness + C((60, 130, 170)) * (1 - redness)
    img = bg + wcol[None, None, :] * band[:, :, None] * 1.05
    r = np.random.default_rng(5)
    npts = 260
    px = r.random(npts) * w
    drift = (t * 60 + r.random(npts) * 400) % (h + 80) - 40
    py = drift * (0.6 + 0.4 * r.random(npts))
    br = 0.4 + 0.6 * r.random(npts)
    img = img + particles(h, w, np.stack([px, py, br], 1), (210, 235, 250), size=1.2, gain=0.5)
    g = ScrollNoise(71).sample(w, h, ox=t * 0.2, zoom=3.0)
    glint = np.clip((g - 0.88) * 9, 0, 1)
    img = img + glint[:, :, None] * C((220, 240, 255))[None, None, :] * 0.5 * band[:, :, None]
    img = add_glow(img, band * (1 - redness) * 0.6, (120, 200, 240), 18, 0.35)
    return img

def scene_under_ice(t, zoom, pany, iron_amt, salt_amt):
    h, w = TH, TW
    img = vgrad(h, w, (26, 46, 62), (4, 10, 20), exp=1.3)
    ceil = ridge_mask(w, h, h * 0.34, h * 0.10, 41, rough=5)
    icetex = ice_tex(h, w, 43) * 0.5 + fbm(w, h, 45, octaves=4, base=5)[:, :, None] * 0.5
    icecol = C((120, 170, 196))[None, None, :] * np.ones((h, w, 1), np.float32) * (0.5 + 0.7 * icetex)
    img = img * (1 - ceil[:, :, None]) + icecol * ceil[:, :, None]
    xs = np.linspace(0, 1, w, dtype=np.float32)
    shafts = (0.5 + 0.5 * np.sin(xs * 40 + 1.2)) * (0.5 + 0.5 * np.sin(xs * 17 - 0.7))
    shafts = np.clip(shafts, 0, 1) ** 2.2
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    fade = np.clip((0.75 - rows) / 0.75, 0, 1) ** 1.5
    shaft = (shafts[None, :] * fade) * (1 - ceil)
    img = img + shaft[:, :, None] * C((150, 210, 235))[None, None, :] * 0.35
    pool = blur_mask(np.clip((rows - 0.78) / 0.1, 0, 1), 8)
    pooln = fbm(w, h, 47, octaves=4, base=4)
    img = img + pool[:, :, None] * C((120, 60, 20))[None, None, :] * (0.35 + 0.5 * pooln[:, :, None]) * (0.25 + 0.75 * iron_amt)
    if salt_amt > 0:
        g = ScrollNoise(73).sample(w, h, ox=t * 0.1, zoom=2.2)
        glint = np.clip((g - 0.86) * 8, 0, 1) * salt_amt
        img = img + glint[:, :, None] * C((225, 240, 255))[None, None, :] * 0.75
    if iron_amt > 0:
        r = np.random.default_rng(11)
        npts = 420
        base = r.random((npts, 2)) * np.array([w, h], np.float32)
        px = (base[:, 0] + 26 * np.sin(t * 0.5 + r.random(npts) * 6.28)) % w
        py = (base[:, 1] + t * 14 * (0.4 + r.random(npts))) % h
        br = 0.35 + 0.65 * r.random(npts)
        img = img + particles(h, w, np.stack([px, py, br], 1), (235, 140, 60), size=1.4, gain=0.85 * iron_amt)
        pg = particles(h, w, np.stack([px, py, br * 0.6], 1), (200, 110, 40), size=3, gain=1.0)
        img = img + blur_rgb(pg, 6) * iron_amt * 0.5
    return img, (zoom, 0.0, pany)

def scene_crevasse(t, prog):
    h, w = TH, TW
    img = vgrad(h, w, (10, 20, 34), (3, 8, 16), exp=1.0)
    xs = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    open_r = 0.10 + 0.38 * prog
    cy = 0.42 - 0.10 * prog
    wall = np.clip((np.abs(xs) - open_r) / 0.5, 0, 1)
    tex = fbm(w, h, 81, octaves=5, base=5)
    wall3 = np.repeat(wall, h, axis=0)
    icecol = C((96, 156, 190))[None, None, :] * np.ones((h, w, 1), np.float32)
    img = img * (1 - wall3[:, :, None]) + icecol * (0.4 + 0.8 * tex[:, :, None]) * wall3[:, :, None]
    opening = np.clip(1 - (np.abs(xs) / open_r), 0, 1) * np.clip(1 - np.abs(rows - cy) / (0.30 + 0.25 * prog), 0, 1)
    opening = blur_mask(opening, 6)
    img = img + opening[:, :, None] * C((225, 240, 250))[None, None, :] * (0.45 + 0.55 * prog)
    img = add_glow(img, opening, (190, 230, 250), 22, 0.30)
    sn = ScrollNoise(84).sample(w, h, oy=-t * 1.8, zoom=1.0, octaves=5)
    streaks = np.clip((sn - 0.82) * 5, 0, 1) * 0.25 * (1 - wall3 * 0.6)
    img = img + streaks[:, :, None] * C((180, 220, 240))[None, None, :]
    return img

def scene_oxidation(t, ox_prog):
    h, w = TH, TW
    img = vgrad(h, w, (150, 165, 176), (90, 108, 122), exp=1.1)
    tex = fbm(w, h, 91, octaves=5, base=5)
    img = img * (0.8 + 0.3 * tex[:, :, None])
    col, a = falls_streak(h, w, 0.5, -0.05, 0.16, t, intensity=1.0)
    a2 = np.clip(a, 0, 0.95)
    img = img * (1 - a2[:, :, None]) + col * a2[:, :, None]
    img = add_glow(img, a2, RUST_BRIGHT, 16, 0.4)
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    foam = np.clip((rows - 0.55) / 0.12, 0, 1) * np.clip((0.92 - rows) / 0.10, 0, 1)
    sn = ScrollNoise(93).sample(w, h, oy=t * 2.0, zoom=1.0, octaves=5)
    foam = blur_mask(foam * np.clip(sn * 1.8 - 0.45, 0, 1), 2)
    img = img + foam[:, :, None] * C((235, 240, 246))[None, None, :] * 0.9
    r = np.random.default_rng(13)
    npts = 520
    base = r.random((npts, 2)) * np.array([w, h * 0.55], np.float32) + np.array([0, h * 0.30], np.float32)
    px = (base[:, 0] + 20 * np.sin(t * 1.1 + r.random(npts) * 6.28)) % w
    py = (base[:, 1] + t * 30 * (0.5 + r.random(npts))) % (h * 0.55) + h * 0.30
    br = 0.4 + 0.6 * r.random(npts)
    pcol = C((150, 150, 158)) * (1 - ox_prog) + C(RUST_BRIGHT) * ox_prog
    img = img + particles(h, w, np.stack([px, py, br], 1), tuple(pcol), size=1.6, gain=0.9)
    stain = np.clip((rows - 0.80) / (0.06 + 0.10 * ox_prog), 0, 1)
    stain = blur_mask(stain * np.clip(fbm(w, h, 95, octaves=4, base=4) * 1.5, 0, 1), 4) * ox_prog
    img = img * (1 - stain[:, :, None] * 0.8) + C((165, 46, 20))[None, None, :] * stain[:, :, None] * 0.8
    return img

def scene_micro(t, prog):
    h, w = TH, TW
    img = vgrad(h, w, (10, 18, 30), (3, 6, 12), exp=1.0)
    n = fbm(w, h, 101, octaves=5, base=4)
    img = img * (0.8 + 0.4 * n[:, :, None])
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    r = np.random.default_rng(23)
    glow = Image.new("RGB", (w, h), 0)
    dg = ImageDraw.Draw(glow)
    for i in range(9):
        ph = r.random() * 6.28
        sp = 0.25 + r.random() * 0.5
        cx = (r.random() * 1.2 - 0.1) * w + 30 * np.sin(t * sp + ph)
        cy = (r.random() * 1.2 - 0.1) * h + 26 * np.cos(t * sp * 0.8 + ph)
        rw = 34 + r.random() * 55
        rh = rw * (0.55 + r.random() * 0.4)
        ang = r.random() * 180
        cell = Image.new("L", (int(rw * 2 + 8), int(rh * 2 + 8)), 0)
        dc = ImageDraw.Draw(cell)
        dc.ellipse([4, 4, 4 + rw * 2, 4 + rh * 2], outline=200, width=3)
        dc.ellipse([4 + rw * 0.55, 4 + rh * 0.5, 4 + rw * 1.35, 4 + rh * 1.4], fill=120)
        cell = cell.rotate(ang, resample=Image.BILINEAR, expand=True)
        cm = np.asarray(cell, np.float32) / 255.0
        ys0, xs0 = int(cy - cm.shape[0] / 2), int(cx - cm.shape[1] / 2)
        ys1, xs1 = ys0 + cm.shape[0], xs0 + cm.shape[1]
        if ys1 <= 0 or xs1 <= 0 or ys0 >= h or xs0 >= w:
            continue
        ys0c, xs0c = max(0, ys0), max(0, xs0)
        ys1c, xs1c = min(h, ys1), min(w, xs1)
        sub = cm[ys0c - ys0:ys1c - ys0, xs0c - xs0:xs1c - xs0]
        region = np.asarray(im.crop((xs0c, ys0c, xs1c, ys1c)), np.float32)
        region = region + C((120, 235, 190))[None, None, :] * sub[:, :, None] * 255 * 0.55
        im.paste(Image.fromarray(np.clip(region, 0, 255).astype(np.uint8)), (xs0c, ys0c))
        dg.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=(40, 120, 90))
    img = np.asarray(im, np.float32) / 255.0
    glow = np.asarray(glow.filter(ImageFilter.GaussianBlur(14)), np.float32) / 255.0
    img = img + glow * 0.30
    r2 = np.random.default_rng(29)
    npts = 90
    px = r2.random(npts) * w
    py = r2.random(npts) * h
    br = 0.2 + 0.5 * r2.random(npts)
    img = img + particles(h, w, np.stack([px, py, br], 1), (90, 200, 160), size=3.5, gain=0.30 * (0.4 + 0.6 * prog))
    return img

# ---------- camera / compositing ----------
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
                       fillcolor=(8, 12, 20))
    return np.asarray(out, np.float32) / 255.0

def cam_shake(t, amp=1.0, seed=3):
    r1 = fbm(64, 1, seed, octaves=3, base=4)[0]
    r2 = fbm(64, 1, seed + 5, octaves=3, base=4)[0]
    i = int(t * 30) % 64
    return (r1[i] - 0.5) * 0.012 * amp, (r2[i] - 0.5) * 0.012 * amp

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def smoothstep(a, b, x):
    return ease((x - a) / max(1e-6, (b - a)))

def ss(x):
    return float(ease(x))
