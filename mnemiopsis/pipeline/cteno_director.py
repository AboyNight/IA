"""Director — 8 plans, cuts on real narration timestamps, overlays, pore animation, 60 FPS."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import cteno_scenes as F
import cteno_subs as FS

DUR = 46.0
FPS = 60
FW, FH = 1080, 1920

CUTS = [5.10, 6.85, 11.90, 19.95, 24.50, 28.80, 35.95]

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

GEO_MAIN = dict(cx=0.5, cy=0.52, rx=0.30, ry=0.40, tilt=-8.0)
GEO_SMALL = dict(cx=0.5, cy=0.58, rx=0.30, ry=0.40, tilt=-8.0, scale=0.55)
GEO_MACRO = dict(cx=0.5, cy=0.62, rx=0.40, ry=0.36, tilt=-6.0)

CACHES = {}

def _font(size):
    f = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", size)
    try:
        f.set_variation_by_axes([800])
    except Exception:
        pass
    return f

def _init():
    if "MAIN" in CACHES:
        return
    water = F.render_water()
    base, _ = F.render_cteno_base(water, seed=10, **GEO_MAIN)
    small, _ = F.render_cteno_base(water, seed=14, **GEO_SMALL)
    macro, _ = F.render_cteno_base(water, seed=18, **GEO_MACRO)
    CACHES["MAIN"] = base
    CACHES["SMALL"] = small
    CACHES["MACRO"] = macro
    CACHES["JELLY"] = F.render_jelly(seed=4, scale=1.35)
    CACHES["CTENO"] = F.render_cteno_sprite(seed=6, scale=1.35)

def shimmer(base, t, geo, intensity=1.0, shimmer=1.0):
    return F.comb_rows(base, t, rows=8, shimmer=shimmer, intensity=intensity, **geo)

def _vig():
    if "VIG" not in CACHES:
        yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
        r = np.sqrt(((xx - FW / 2) / (FW / 2)) ** 2 + ((yy - FH * 0.5) / (FH * 0.75)) ** 2)
        CACHES["VIG"] = (1.0 - 0.38 * np.clip(r - 0.32, 0, 2) ** 1.8)[:, :, None].astype(np.float32)
    return CACHES["VIG"]

def _grade(img):
    x = np.clip(img, 0, 1)
    sc = x * x * (3 - 2 * x)
    img = x * 0.70 + sc * 0.30
    vec = np.array([0.299, 0.587, 0.114], np.float32)[:, None]
    l = img @ vec
    img += (np.array([0.004, 0.018, 0.014], np.float32) * (1 - l) -
            np.array([0.012, 0.004, -0.014], np.float32) * l)
    l2 = img @ vec
    img = l2 + (img - l2) * 1.16
    return img

def _to_img(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).convert("RGBA")

def _to_arr(im):
    return np.asarray(im.convert("RGB"), np.float32) / 255.0

# ---------------- plan-specific decorations (internal res, 0-1 in/out) ----------------

def _microscope(img, t):
    """Circular field-of-view + reticle + drift. 0-1 internal in/out."""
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
        x0, y0 = cx + r * 0.93 * np.cos(aa), cy + r * 0.93 * np.sin(aa)
        x1, y1 = cx + r * 1.02 * np.cos(aa), cy + r * 1.02 * np.sin(aa)
        d.line([x0, y0, x1, y1], fill=(150, 210, 235, a), width=2)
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

def _pore_fx(img, t, cx, cy, z, open_amt):
    img = F.pore_overlay(img, t, cx, cy, open_amt, zoom_ref=z)
    return img

def _sprites_p3(img, t):
    """Jellyfish vs ctenophore comparison + labels. 0-1 internal in/out."""
    base = _to_img(img)
    ov = Image.new("RGBA", (F.TW, F.TH), (0, 0, 0, 0))
    a = F.ss((t - 9.9) / 0.6)
    if a <= 0:
        return img
    bob = 6 * np.sin(t * 1.8)
    jelly, cteno = CACHES["JELLY"], CACHES["CTENO"]
    jx, jy = int(F.TW * 0.26 - jelly.width / 2), int(F.TH * 0.66 - jelly.height / 2 + bob)
    cx2, cy2 = int(F.TW * 0.74 - cteno.width / 2), int(F.TH * 0.66 - cteno.height / 2 - bob)
    j2 = jelly.copy(); j2.putalpha(j2.split()[3].point(lambda v: int(v * a)))
    c2 = cteno.copy(); c2.putalpha(c2.split()[3].point(lambda v: int(v * a)))
    base.alpha_composite(j2, (jx, jy))
    base.alpha_composite(c2, (cx2, cy2))
    d = ImageDraw.Draw(ov)
    f = _font(30)
    for txt, x in [("MÉDUSE", F.TW * 0.26), ("CTÉNAIRE", F.TW * 0.74)]:
        bb = d.textbbox((0, 0), txt, font=f)
        d.text((x - (bb[2] - bb[0]) / 2, F.TH * 0.66 + 110), txt, font=f,
               fill=(220, 240, 250, int(235 * a)), stroke_width=2,
               stroke_fill=(5, 12, 20, int(235 * a)))
    base.alpha_composite(ov)
    return _to_arr(base)

def _name_reveal(frame, t):
    """Big scientific name, final res, P3."""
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
    pop = 1 + 0.06 * (1 - F.ss((t - 7.4) / 0.55))
    d.text((x + 4, y + 5), txt, font=f, fill=(0, 0, 0, int(220 * a)))
    d.text((x, y), txt, font=f, fill=(255, 255, 255, int(255 * a)),
           stroke_width=3, stroke_fill=(8, 20, 30, int(255 * a)))
    d.rounded_rectangle([x - 30, y + bb[3] + 16, x - 22 + int((tw + 40) * a), y + bb[3] + 24],
                        radius=4, fill=(255, 222, 60, int(255 * a)))
    base.alpha_composite(ov)
    return np.asarray(base.convert("RGB")).astype(np.float32)

def _clocks(frame, t):
    """P7: clock sweeping. Final res RGBA composite."""
    juvenile = t < 32.45
    if juvenile:
        frac = F.ss((t - 29.0) / 3.3)
        label = "≈ 10 MIN"
    else:
        frac = F.ss((t - 33.1) / 2.6)
        label = "≈ 1 H"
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

# ---------------- plans ----------------

def render_frame(i):
    _init()
    t = (i + 0.5) / FPS

    def plan1():
        z = 1.04 + 0.24 * F.ss(t / 2.0) + 1.30 * F.ss((t - 2.0) / 2.5)
        py = 0.36 * F.ss((t - 1.8) / 2.7)
        img = F.warp(CACHES["MAIN"], z, 0.0, py)
        return shimmer(img, t, GEO_MAIN, intensity=0.9)

    def plan2():
        z = 1.14 + 0.03 * np.sin(t * 0.9)
        py = 0.03 + 0.012 * np.sin(t * 1.3)
        img = F.warp(CACHES["MAIN"], z, 0.012 * np.sin(t * 0.7), py)
        return shimmer(img, t, GEO_MAIN)

    def plan3():
        img = F.warp(CACHES["MAIN"], 1.02, 0.0, 0.02 + 0.008 * np.sin(t * 1.1))
        img = shimmer(img, t, GEO_MAIN, intensity=0.75)
        img = _sprites_p3(img, t)
        return img

    def plan4():
        z = 1.30 + 0.10 * F.ss((t - 12.4) / 2.5)
        py = 0.32 + 0.03 * F.ss((t - 14.0) / 3.0)
        img = F.warp(CACHES["MAIN"], z, 0.0, py)
        img = shimmer(img, t, GEO_MAIN, intensity=0.8)
        return _microscope(img, t)

    def plan5():
        z = 1.85
        img = F.warp(CACHES["MACRO"], z, 0.0, 0.24)
        img = shimmer(img, t, GEO_MACRO, intensity=0.55)
        open_amt = F.ss((t - 23.05) / 0.55)
        if t > 21.9:
            shake = 2.2 * (1 - F.ss((t - 23.1) / 0.5))
            img = F.warp(img, 1.0 + 0.004 * shake, 0.0016 * shake * np.sin(t * 60), 0)
        return _pore_fx(img, t, F.TW * 0.5, F.TH * 0.5, z, open_amt)

    def plan6():
        open_amt = 1.0 - F.ss((t - 26.35) / 0.75)
        z = 1.85 - 0.62 * F.ss((t - 27.3) / 1.3)
        py = 0.24 - 0.14 * F.ss((t - 27.3) / 1.3)
        img = F.warp(CACHES["MACRO"], z, 0.0, py)
        img = shimmer(img, t, GEO_MACRO, intensity=0.6 + 0.25 * F.ss((t - 27.3) / 1.3))
        return _pore_fx(img, t, F.TW * 0.5, F.TH * 0.5, z, max(0.0, open_amt))

    def plan7():
        if t < 32.45:
            img = F.warp(CACHES["SMALL"], 1.06, -0.05, 0.02)
            img = shimmer(img, t, GEO_SMALL, intensity=0.85)
        else:
            img = F.warp(CACHES["MAIN"], 1.10, 0.02, 0.02)
            img = shimmer(img, t, GEO_MAIN, intensity=0.95)
        return img

    def plan8():
        z = 1.16 - 0.14 * F.ss((t - 36.2) / 4.5) + 0.012 * np.sin(t * 0.5)
        img = F.warp(CACHES["MAIN"], z, 0.02 * np.sin(t * 0.4), 0.035 - 0.02 * F.ss((t - 38.0) / 4.0))
        return shimmer(img, t, GEO_MAIN, intensity=1.0)

    PLANS = [(0.0, plan1), (CUTS[0], plan2), (CUTS[1], plan3), (CUTS[2], plan4),
             (CUTS[3], plan5), (CUTS[4], plan6), (CUTS[5], plan7), (CUTS[6], plan8)]

    idx = 0
    for k, (t0, _) in enumerate(PLANS):
        if t >= t0:
            idx = k
    img = PLANS[idx][1]()

    if idx > 0 and abs(t - PLANS[idx][0]) < 0.05:
        k = F.ss((t - PLANS[idx][0]) / 0.05)
        prev = PLANS[idx - 1][1]()
        img = prev * (1 - k) + img * k

    for tc, amp in [(0.5, 0.05), (5.3, 0.06), (7.3, 0.05), (12.05, 0.05), (16.0, 0.05),
                    (20.15, 0.05), (23.3, 0.07), (24.7, 0.06), (28.8, 0.05),
                    (33.0, 0.05), (36.2, 0.05), (40.6, 0.05)]:
        if abs(t - tc) < 0.35:
            d = abs(t - tc) / 0.35
            img = img * (1 + amp * (1 - d) ** 2)

    img = np.clip(_grade(np.clip(img, 0, 1)), 0, 1)
    up = Image.fromarray((img * 255).astype(np.uint8)).resize((FW, FH), Image.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=1.8, percent=62, threshold=2))
    frame = np.asarray(up).astype(np.float32) * _vig()

    frame = np.clip(frame, 0, 255)
    if 11.9 <= t < 19.95 or CUTS[2] <= t < CUTS[2] + 0.05:
        pass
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
