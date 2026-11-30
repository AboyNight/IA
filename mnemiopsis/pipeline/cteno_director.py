"""Director v2 — REAL photos (Wikimedia Commons, CC) + cinematic Ken Burns motion.
8 plans cut on real narration timestamps; procedural pore animation only on the macro pole shot.
"""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import cteno_scenes as F
import cteno_subs as FS

DUR = 46.0
FPS = 60
FW, FH = 1080, 1920
TW, TH = 756, 1344

# internal cuts: plan cuts + intra-plan cuts (audio whooshes regenerated accordingly)
CUTS = [2.00, 5.10, 6.85, 9.60, 11.90, 19.95, 24.50, 28.80, 32.45, 35.95, 40.40]

OVERLAYS = [
    (0.55, 4.90, "UN ANUS QUI DISPARAÎT ?"),
    (5.30, 6.80, "C'EST RÉEL"),
    (7.10, 11.85, "UNE CTÉNAIRE"),
    (12.10, 19.90, "OBSERVÉ AU MICROSCOPE"),
    (20.15, 24.45, "LE PORE S'OUVRE"),
    (24.70, 28.75, "PUIS IL DISPARAÎT"),
    (28.95, 35.90, "10 MINUTES → 1 HEURE"),
    (36.20, 44.60, "LA NATURE EST INCROYABLE"),
]

PHOTOS = {
    "A": "photos/ph_01_Mnemiopsis_leidyi_png.jpg",        # whole animal, black bg, very sharp
    "B": "photos/ph_05_Mnemiopsis_leidyi_004_png.jpg",    # vertical macro, pole top
    "C": "photos/ph_02_Mnemiopsis_leidyi__I0853___14921061.jpg",  # whole, black bg
    "D": "photos/ph_08_Mnemiopsis_leidyi_247259012_jpg.jpg",      # blue water bg
    "E": "photos/ph_06_Mnemiopsis_leidyi_007_png.jpg",    # vertical macro sharp (pore star)
    "F": "photos/ph_04_Mnemiopsis_leidyi_001_png.jpg",    # diagonal macro (juvenile shot)
    "G": "photos/ph_00_Ctenophora_Mnemiopsis_leidyi_2_png.jpg",   # whole, big
    "H": "photos/ph_03_Mnemiopsis_leidyi___Oslofjord__Norw.jpg",  # fills frame
    "I": "photos/ph_20_Sea_walnut__Boston_Aquarium_jpg.jpg",      # group, aquarium
}

# shots: (t0, t1, photo, (cx0,cy0,vw0), (cx1,cy1,vw1))
SHOTS = [
    (0.00, 2.00, "A", (0.50, 0.50, 0.400), (0.50, 0.48, 0.330)),
    (2.00, 5.10, "B", (0.50, 0.42, 0.320), (0.50, 0.26, 0.200)),
    (5.10, 6.85, "C", (0.50, 0.50, 0.400), (0.44, 0.48, 0.330)),
    (6.85, 9.60, "D", (0.35, 0.48, 0.400), (0.35, 0.45, 0.310)),
    (9.60, 11.90, "I", (0.50, 0.50, 0.700), (0.50, 0.46, 0.560)),
    (11.90, 19.95, "E", (0.50, 0.55, 0.420), (0.50, 0.50, 0.330)),
    (19.95, 24.50, "E", (0.50, 0.25, 0.187), (0.50, 0.25, 0.155)),
    (24.50, 28.80, "E", (0.50, 0.30, 0.190), (0.50, 0.48, 0.330)),
    (28.80, 32.45, "F", (0.50, 0.50, 0.360), (0.47, 0.48, 0.290)),
    (32.45, 35.95, "G", (0.50, 0.50, 0.600), (0.50, 0.52, 0.480)),
    (35.95, 40.40, "H", (0.50, 0.50, 0.420), (0.50, 0.48, 0.330)),
    (40.40, 46.00, "D", (0.35, 0.46, 0.400), (0.35, 0.48, 0.500)),
]

CACHE = {}

def _font(size):
    f = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", size)
    try:
        f.set_variation_by_axes([800])
    except Exception:
        pass
    return f

def _init():
    if "PH" in CACHE:
        return
    CACHE["PH"] = {k: Image.open(p).convert("RGB") for k, p in PHOTOS.items()}
    CACHE["JELLY"] = F.render_jelly(seed=4, scale=1.8)
    CACHE["CTENO"] = F.render_cteno_sprite(seed=6, scale=1.8)
    CACHE["RAYS"] = _make_rays()
    CACHE["VIG"] = _make_vig()
    _make_snow()

def _make_vig():
    yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
    r = np.sqrt(((xx - FW / 2) / (FW / 2)) ** 2 + ((yy - FH * 0.5) / (FH * 0.75)) ** 2)
    return (1.0 - 0.40 * np.clip(r - 0.30, 0, 2) ** 1.8)[:, :, None].astype(np.float32)

def _make_rays():
    w, h = TW, TH
    xs = np.linspace(0, 1, w, dtype=np.float32)
    stripes = (0.5 + 0.5 * np.sin(xs * 21 + 1.0)) * (0.5 + 0.5 * np.sin(xs * 7 - 0.6))
    stripes = np.clip(stripes, 0, 1) ** 2.2
    rows = np.arange(h, dtype=np.float32)[:, None] / h
    fade = np.clip((0.9 - rows) / 0.9, 0, 1) ** 1.5
    g = stripes[None, :] * fade
    im = Image.fromarray((g * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(18))
    g = np.asarray(im, np.float32) / 255.0
    return g[:, :, None] * np.array([0.22, 0.42, 0.55], np.float32)[None, None, :]

def _make_snow():
    rng = np.random.default_rng(21)
    n = 230
    CACHE["SNOW"] = {
        "x": rng.random(n).astype(np.float32),
        "y": rng.random(n).astype(np.float32),
        "d": (0.25 + 0.75 * rng.random(n)).astype(np.float32),
        "s": rng.random(n).astype(np.float32),
        "ph": rng.random(n).astype(np.float32) * 6.28,
    }

def ss(x):
    return F.ss(x)

def kb(photo, cx, cy, vw):
    """Ken-Burns view: crop 9:16 window (cx,cy,vw normalized to photo width) -> internal canvas."""
    W, H = photo.size
    cw = vw * W
    ch = cw * 16 / 9
    if ch > H:
        ch = H
        cw = ch * 9 / 16
    x0 = cx * W - cw / 2
    y0 = cy * H - ch / 2
    y0 = float(np.clip(y0, 0, H - ch))
    x0 = float(np.clip(x0, 0, W - cw))
    a = cw / TW
    return np.asarray(photo.transform((TW, TH), Image.AFFINE,
                                      (a, 0, x0, 0, a, y0), resample=Image.BILINEAR),
                      np.float32) / 255.0

def shot_view(t):
    idx = 0
    for k, s in enumerate(SHOTS):
        if t >= s[0]:
            idx = k
    t0, t1, ph, v0, v1 = SHOTS[idx]
    p = ss((t - t0) / max(0.01, (t1 - t0)))
    view = tuple(a + (b - a) * p for a, b in zip(v0, v1))
    return idx, view

def _snow(img, t):
    sn = CACHE["SNOW"]
    n = len(sn["x"])
    yy = (sn["y"] + t * (0.008 + 0.030 * sn["d"])) % 1.15 - 0.07
    xx = (sn["x"] + 0.006 * np.sin(t * 0.7 + sn["ph"])) % 1.0
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for i in range(n):
        r = 1.0 + 2.6 * sn["d"][i]
        br = int(40 + 130 * sn["d"][i])
        x, y = xx[i] * TW, yy[i] * TH
        d.ellipse([x - r, y - r, x + r, y + r], fill=(180, 220, 240, br))
    ov = ov.filter(ImageFilter.GaussianBlur(0.7))
    im.alpha_composite(ov)
    return np.asarray(im.convert("RGB"), np.float32) / 255.0

def _grade(img):
    x = np.clip(img, 0, 1)
    sc = x * x * (3 - 2 * x)
    img = x * 0.68 + sc * 0.32
    vec = np.array([0.299, 0.587, 0.114], np.float32)[:, None]
    l = img @ vec
    img += (np.array([0.002, 0.022, 0.030], np.float32) * (1 - l) -
            np.array([0.016, 0.004, -0.020], np.float32) * l)
    l2 = img @ vec
    img = l2 + (img - l2) * 1.20
    # glow on highlights
    bright = np.clip(img - 0.55, 0, 1) ** 1.5
    br_l = (bright @ np.array([0.299, 0.587, 0.114], np.float32))
    im = Image.fromarray((np.clip(br_l * 2.2, 0, 1) * 255).astype(np.uint8), "L")
    im = im.filter(ImageFilter.GaussianBlur(9))
    glow = np.asarray(im, np.float32) / 255.0
    glow = glow[:, :, None] * np.array([0.35, 0.55, 0.65], np.float32)[None, None, :]
    return np.clip(img + glow * 0.5, 0, 1)

def _to_img(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).convert("RGBA")

def _to_arr(im):
    return np.asarray(im.convert("RGB"), np.float32) / 255.0

# ---------------- decorations ----------------

def _microscope(img, t):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = w * 0.5, h * 0.46, w * 0.44
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    soft = 1.0 - np.clip((dist - 0.86) / 0.16, 0, 1)
    soft = F.blur_mask(soft, 3)
    out = img * soft[:, :, None]
    outside = np.clip(dist - 0.9, 0, 1)
    out = out * (1 - np.clip(outside * 6, 0, 1))[:, :, None] + \
        np.array([0.010, 0.022, 0.045], np.float32) * np.clip(outside * 6, 0, 1)[:, :, None]
    im = _to_img(out)
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    a = 120
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(150, 210, 235, a), width=3)
    for ang in range(0, 360, 30):
        aa = np.deg2rad(ang)
        d.line([cx + r * 0.93 * np.cos(aa), cy + r * 0.93 * np.sin(aa),
                cx + r * 1.02 * np.cos(aa), cy + r * 1.02 * np.sin(aa)], fill=(150, 210, 235, a), width=2)
    sy = cy + r * (0.5 + 0.42 * np.sin(t * 0.9))
    d.line([cx - r * 0.9, sy, cx + r * 0.9, sy], fill=(120, 200, 230, 46), width=1)
    d.line([cx, cy - r, cx, cy + r], fill=(150, 210, 235, 34), width=1)
    d.line([cx - r, cy, cx + r, cy], fill=(150, 210, 235, 34), width=1)
    f = _font(24)
    d.text((cx + r * 0.55, cy + r * 0.78), "200 µm", font=f, fill=(180, 225, 245, 170))
    d.line([cx + r * 0.55, cy + r * 0.78 - 34, cx + r * 0.55 + 92, cy + r * 0.78 - 34],
           fill=(180, 225, 245, 170), width=2)
    im.alpha_composite(ov)
    return _to_arr(im)

def _sprites_p3(img, t):
    base = _to_img(img)
    a = F.ss((t - 9.9) / 0.6)
    if a <= 0:
        return img
    ov = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    bob = 6 * np.sin(t * 1.8)
    jelly, cteno = CACHE["JELLY"], CACHE["CTENO"]
    jx, jy = int(TW * 0.26 - jelly.width / 2), int(TH * 0.66 - jelly.height / 2 + bob)
    cx2, cy2 = int(TW * 0.74 - cteno.width / 2), int(TH * 0.66 - cteno.height / 2 - bob)
    j2 = jelly.copy(); j2.putalpha(j2.split()[3].point(lambda v: int(v * a)))
    c2 = cteno.copy(); c2.putalpha(c2.split()[3].point(lambda v: int(v * a)))
    base.alpha_composite(j2, (jx, jy))
    base.alpha_composite(c2, (cx2, cy2))
    d = ImageDraw.Draw(ov)
    f = _font(40)
    for txt, x in [("MÉDUSE", TW * 0.26), ("CTÉNAIRE", TW * 0.74)]:
        bb = d.textbbox((0, 0), txt, font=f)
        d.text((x - (bb[2] - bb[0]) / 2, TH * 0.66 + 150), txt, font=f,
               fill=(220, 240, 250, int(235 * a)), stroke_width=2,
               stroke_fill=(5, 12, 20, int(235 * a)))
    base.alpha_composite(ov)
    return _to_arr(base)

def _name_reveal(frame, t):
    if not (7.3 <= t <= 11.9):
        return frame
    a = F.ss((t - 7.4) / 0.55) * F.ss((11.55 - t) / 0.35)
    if a <= 0.01:
        return frame
    base = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    txt = "MNEMIOPSIS LEIDYI"
    f = _font(58)
    bb = d.textbbox((0, 0), txt, font=f)
    tw = bb[2] - bb[0]
    x, y = (FW - tw) // 2, int(FH * 0.30)
    d.text((x + 4, y + 5), txt, font=f, fill=(0, 0, 0, int(220 * a)))
    d.text((x, y), txt, font=f, fill=(255, 255, 255, int(255 * a)),
           stroke_width=3, stroke_fill=(8, 20, 30, int(255 * a)))
    d.rounded_rectangle([x - 30, y + bb[3] + 16, x - 22 + int((tw + 40) * a), y + bb[3] + 24],
                        radius=4, fill=(255, 222, 60, int(255 * a)))
    base.alpha_composite(ov)
    return np.asarray(base.convert("RGB")).astype(np.float32)

def _clocks(frame, t):
    juvenile = t < 32.45
    if juvenile:
        frac = F.ss((t - 29.0) / 3.3); label = "≈ 10 MIN"
    else:
        frac = F.ss((t - 33.1) / 2.6); label = "≈ 1 H"
    ck = F.clock_face(t, label, float(np.clip(frac, 0, 1)), radius=140)
    a = F.ss((t - 29.1) / 0.5) * (F.ss((32.45 - t) / 0.2) if juvenile else
                                 F.ss((t - 32.55) / 0.3) * F.ss((35.9 - t) / 0.2))
    if a <= 0.01:
        return frame
    ck.putalpha(ck.split()[3].point(lambda v: int(v * a)))
    base = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).convert("RGBA")
    base.alpha_composite(ck, (int(FW * 0.62), int(FH * 0.30)))
    return np.asarray(base.convert("RGB")).astype(np.float32)

def _overlay(img, t):
    for t0, t1, txt in OVERLAYS:
        if not (t0 <= t <= t1):
            continue
        tin = F.ss((t - t0) / 0.30)
        tout = F.ss((t1 - t) / 0.30)
        alpha = min(tin, tout)
        base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
        ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        f = _font(54)
        bb = d.textbbox((0, 0), txt, font=f)
        tw = bb[2] - bb[0]
        x, y = (FW - tw) // 2, 260
        d.text((x + 4, y + 6), txt, font=f, fill=(0, 0, 0, int(200 * alpha)))
        d.text((x, y), txt, font=f, fill=(255, 255, 255, int(255 * alpha)),
               stroke_width=3, stroke_fill=(10, 16, 26, int(255 * alpha)))
        d.rounded_rectangle([x - 26, y + bb[3] + 18, x - 18 + int((tw + 36) * tin), y + bb[3] + 26],
                            radius=4, fill=(255, 222, 60, int(255 * alpha)))
        base.alpha_composite(ov)
        img = np.asarray(base.convert("RGB")).astype(np.float32)
    return img

# ---------------- main frame ----------------

def render_frame(i):
    _init()
    t = (i + 0.5) / FPS

    idx, (cx, cy, vw) = shot_view(t)

    # zoom-burst on any cut: blur + zoom spike over +-4 frames
    burst = 0.0
    for c in CUTS:
        dt = abs(t - c)
        if dt < 0.075:
            burst = max(burst, 1.0 - dt / 0.075)
    if burst > 0:
        vw = vw * (1.0 - 0.10 * burst)
    img = kb(CACHE["PH"][SHOTS[idx][2]], cx, cy, vw)
    if burst > 0:
        img = F.blur_rgb(img, 1.0 + 3.5 * burst)

    # punch-in micro pulses on reveals (already amplified by impact pulses later)
    img = _snow(img, t)

    if SHOTS[idx][2] == "E" and 11.90 <= t < 19.95:
        img = _microscope(img, t)
    if SHOTS[idx][2] == "I":
        img = _sprites_p3(img, t)

    # pore animation on the pole macro shot (P5/P6)
    if 19.95 <= t < 28.80:
        if t < 24.50:
            open_amt = F.ss((t - 23.05) / 0.55)
            zref = 0.187 / vw
        else:
            open_amt = max(0.0, 1.0 - F.ss((t - 26.35) / 0.75))
            zref = 0.19 / vw
        if open_amt > 0.001:
            img = F.pore_overlay(img, t, TW * 0.5, TH * 0.40, open_amt, zoom_ref=zref * 2.4)

    # volumetric rays (subtle, stronger in wide blue shots)
    rays = CACHE["RAYS"] * (0.55 + 0.45 * np.sin(t * 1.7))
    amp = 0.5 if SHOTS[idx][2] in ("D", "I") else 0.30
    img = img + rays * amp

    img = _grade(np.clip(img, 0, 1))
    up = Image.fromarray((img * 255).astype(np.uint8)).resize((FW, FH), Image.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=1.8, percent=70, threshold=2))
    frame = np.asarray(up).astype(np.float32) * CACHE["VIG"]

    # impact pulses on reveals
    for tc, amp2 in [(0.5, 0.05), (2.0, 0.05), (5.3, 0.06), (7.3, 0.05), (12.05, 0.05), (16.0, 0.05),
                     (20.15, 0.05), (23.3, 0.08), (24.7, 0.06), (28.8, 0.05), (33.0, 0.05),
                     (36.2, 0.05), (40.4, 0.05)]:
        if abs(t - tc) < 0.35:
            d = abs(t - tc) / 0.35
            frame = frame * (1 + amp2 * (1 - d) ** 2)

    frame = np.clip(frame, 0, 255)
    frame = _name_reveal(frame, t)
    frame = _overlay(frame, t)
    if 28.8 <= t < 35.95:
        frame = _clocks(frame, t)
    frame = FS.draw_subtitles(frame.astype(np.uint8), t).astype(np.float32)

    g = np.random.default_rng(5000 + i).normal(0, 2.0, (FH // 2, FW // 2)).astype(np.float32)
    g = np.clip(g * 8 + 128, 0, 255).astype(np.uint8)
    g = np.asarray(Image.fromarray(g, "L").resize((FW, FH), Image.BILINEAR), np.float32)[:, :, None]
    frame = frame + (g - 128) * (2.0 / 8.0)

    frame = np.clip(frame, 3, 255)
    return frame.astype(np.uint8)
