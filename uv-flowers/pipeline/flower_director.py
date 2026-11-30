"""Director — 9 plans, cuts synchronized with narration, overlays, 60 FPS."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import flower_scenes as F
import flower_subs as FS

DUR = 41.5
FPS = 60
FW, FH = 1080, 1920

# cut points (from word timestamps)
CUTS = [3.95, 6.15, 9.95, 13.20, 15.80, 19.60, 25.30, 34.95]

# top-screen overlays: (t0, t1, text)
OVERLAYS = [
    (0.55, 3.80, "DES DESSINS INVISIBLES ?"),
    (4.20, 6.10, "C'EST RÉEL"),
    (6.40, 9.90, "LES ABEILLES VOIENT LES UV"),
    (10.15, 13.05, "DES MOTIFS CACHÉS"),
    (13.40, 15.70, "NOTRE VISION"),
    (15.98, 19.45, "LA VISION DE L'ABEILLE"),
    (19.80, 25.05, "UN GUIDE VERS LE NECTAR"),
    (25.60, 34.85, "ABSORBER OU RÉFLÉCHIR"),
    (35.15, 40.60, "TU NE VOIS PAS TOUT"),
]

BASE_A = None
BASE_B = None
BEE = {}
BEE2 = {}

def _init():
    global BASE_A, BASE_B, BEE, BEE2
    if BASE_A is not None:
        return
    img, _ = F.render_flower(seed=10)
    BASE_A = img
    uv_img, _ = F.render_flower(seed=10, uv=F.uv_pattern)
    BASE_B = F.false_color(uv_img, 0.88)
    for ph in (0.0, 0.5):
        BEE[ph] = F.render_bee(wing_phase=ph, scale=0.62)
        BEE2[ph] = F.render_bee(wing_phase=ph, scale=1.15)

_vig = None

def _vignette():
    global _vig
    if _vig is None:
        yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
        r = np.sqrt(((xx - FW / 2) / (FW / 2)) ** 2 + ((yy - FH * 0.5) / (FH * 0.75)) ** 2)
        _vig = (1.0 - 0.38 * np.clip(r - 0.32, 0, 2) ** 1.8)[:, :, None].astype(np.float32)
    return _vig

def _grade(img, warm=0.0):
    x = np.clip(img, 0, 1)
    sc = x * x * (3 - 2 * x)
    img = x * 0.70 + sc * 0.30
    vec = np.array([0.299, 0.587, 0.114], np.float32)[:, None]
    l = img @ vec
    img += (np.array([0.006, 0.020, 0.012], np.float32) * (1 - l) -
            np.array([0.014, 0.006, -0.012], np.float32) * l)
    l2 = img @ vec
    img = l2 + (img - l2) * 1.14
    return img

def _bee_layer(t, path, big=False):
    """path: (cx, cy, scl) in final-res px. Wing flutter at 24Hz."""
    ph = 0.5 if int(t * 24) % 2 else 0.0
    spr = (BEE2 if big else BEE)[ph]
    cx, cy, scl = path
    if scl != 1.0:
        spr = spr.resize((int(spr.width * scl), int(spr.height * scl)), Image.BILINEAR)
    return spr, (int(cx - spr.width / 2), int(cy - spr.height / 2))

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
        f = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", 54)
        bb = d.textbbox((0, 0), txt, font=f)
        tw = bb[2] - bb[0]
        x, y = (FW - tw) // 2, 260
        d.text((x + 4, y + 6), txt, font=f, fill=(0, 0, 0, int(200 * alpha)))
        d.text((x, y), txt, font=f, fill=(255, 255, 255, int(255 * alpha)),
               stroke_width=3, stroke_fill=(20, 16, 8, int(255 * alpha)))
        d.rounded_rectangle([x - 26, y + bb[3] + 18, x - 18 + int((tw + 36) * tin), y + bb[3] + 26],
                            radius=4, fill=(255, 222, 60, int(255 * alpha)))
        base.alpha_composite(ov)
        img = np.asarray(base.convert("RGB")).astype(np.float32)
    return img

def _uv_rays(img, t, prog):
    """UV ray animation over macro petals: absorbed left, reflected right (false-color violet).
    Operates on 0-1 internal-res image, returns 0-1."""
    if prog <= 0:
        return img
    h, w = img.shape[:2]
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    n = 9
    for i in range(n):
        x0 = 100 + i * 66
        right = x0 > w / 2
        speed = (t * 360 + i * 90) % 620
        y0 = -60 + speed * 0.9
        col = (196, 130, 255)
        if right:
            hit = 540 + (i % 3) * 45
            if y0 < hit:
                d.line([x0, y0, x0 + 12, y0 + 32], fill=col + (int(210 * prog),), width=3)
            else:
                d.line([x0, hit, x0 + 105 + i * 8, hit - 185], fill=col + (int(200 * prog),), width=3)
                d.line([x0, y0, x0, hit], fill=col + (int(60 * prog),), width=3)
        else:
            hit = 510 + (i % 4) * 50
            if y0 < hit:
                d.line([x0, y0, x0 - 7, y0 + 32], fill=col + (int(210 * prog),), width=3)
            else:
                d.ellipse([x0 - 20, hit - 15, x0 + 20, hit + 15], fill=(130, 50, 170, int(170 * prog)))
    f = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", 34)
    if t > 28.9:
        a2 = F.ss((t - 28.9) / 0.4)
        d.text((105, 960), "ABSORBE", font=f, fill=(226, 170, 255, int(255 * a2)),
               stroke_width=2, stroke_fill=(20, 8, 30, int(255 * a2)))
        d.text((450, 960), "RÉFLÉCHIT", font=f, fill=(230, 180, 255, int(255 * a2)),
               stroke_width=2, stroke_fill=(20, 8, 30, int(255 * a2)))
    base.alpha_composite(ov.filter(ImageFilter.GaussianBlur(0.5)))
    return np.asarray(base.convert("RGB")).astype(np.float32) / 255.0

def _target_rings(img, t, appear):
    if appear <= 0:
        return img
    base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cx, cy = F.TW / 2, F.TH * 0.58
    pulse = 1 + 0.03 * np.sin(t * 2.2)
    for k, r in enumerate([105, 182, 266]):
        a = appear * (1 - k * 0.18)
        d.ellipse([cx - r * pulse, cy - r * pulse, cx + r * pulse, cy + r * pulse],
                  outline=(255, 90, 90, int(150 * a)), width=6)
    base.alpha_composite(ov)
    return np.asarray(base.convert("RGB")).astype(np.float32)

def _spectrum(img, t, prog):
    if prog <= 0:
        return img
    base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x0, x1, y, hgt = 120, 960, 1180, 110
    import flower_scenes as FS2
    n = 140
    for i in range(n):
        lam = 300 + (750 - 300) * i / n
        c = FS2.wavelength_to_rgb(max(380, lam))
        alpha = 90 if lam < 380 else 255
        xx = x0 + (x1 - x0) * i / n
        d.rectangle([xx, y, xx + (x1 - x0) / n + 1, y + hgt], fill=c + (alpha,))
    f = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", 40)
    d.text((x0, y + hgt + 18), "UV", font=f, fill=(210, 150, 255, 255))
    d.text((x0 + 380, y + hgt + 18), "VISIBLE", font=f, fill=(255, 255, 255, int(220 * prog)))
    # marker sweeping into UV zone
    mx = x0 + (x1 - x0) * (0.06 + 0.05 * np.sin(t * 1.8)) * prog
    d.ellipse([mx - 20, y - 22, mx + 20, y + 22], outline=(255, 255, 255, int(255 * prog)), width=6)
    base.alpha_composite(ov)
    return np.asarray(base.convert("RGB")).astype(np.float32)

def render_frame(i):
    _init()
    t = (i + 0.5) / FPS
    internal_t = t

    # ---------- plan cameras ----------
    def plan1():
        z = 1.02 + 0.28 * F.ss(t / 3.4) + 0.55 * F.ss((t - 3.40) / 0.55)
        return F.warp(BASE_A, z, 0.01 * F.ss(t / 3.4), 0.02 * F.ss(t / 3.4))

    def plan2():
        img = F.warp(BASE_A, 1.85, 0.0, 0.03)
        uv = F.warp(BASE_B, 1.85, 0.0, 0.03)
        k = F.ss((t - 4.16) / 0.9)
        return img * (1 - k) + uv * k

    def plan3():
        if t < 8.2:
            img = F.warp(BASE_A, 0.98, -0.02, 0.04)
            bx = 0.24 + 0.30 * F.ss((t - 6.15) / 2.0)
            by = 0.78 - 0.16 * F.ss((t - 6.15) / 2.0)
            base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
            spr, pos = _bee_layer(t, (bx * F.TW, by * F.TH, 0.6))
            base.alpha_composite(spr, pos)
            return np.asarray(base.convert("RGB"), np.float32) / 255.0
        z = 1.10 + 0.16 * F.ss((t - 8.2) / 1.7)
        eye = F.render_compound_eye(internal_t * 0.8)
        return F.warp(eye, z, 0.0, -0.01)

    def plan4():
        img = F.warp(BASE_A, 1.12, 0.0, 0.0)
        uv = F.warp(BASE_B, 1.12, 0.0, 0.0)
        k = F.ss((t - 10.08) / 3.0)
        return img * (1 - k) + uv * k

    def plan5():
        img = F.warp(BASE_A, 1.05 + 0.02 * np.sin(t * 0.6), 0.0, 0.0)
        return img

    def plan6():
        img = F.warp(BASE_B, 1.15 + 0.22 * F.ss((t - 15.8) / 3.6), 0.0, 0.02)
        return img

    def plan7():
        if t < 24.3:
            img = F.warp(BASE_A, 1.02, 0.0, 0.01)
            base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
            bx = 0.86 - 0.36 * F.ss((t - 19.7) / 1.5)
            by = 0.32 + 0.20 * F.ss((t - 19.7) / 1.5)
            wob = 0.012 * np.sin(t * 9)
            spr, pos = _bee_layer(t, ((bx + wob) * F.TW, (by + wob) * F.TH, 0.7), big=True)
            base.alpha_composite(spr, pos)
            fr = np.asarray(base.convert("RGB"), np.float32) / 255.0
            fr = _target_rings(fr * 255.0, t, F.ss((t - 20.4) / 0.8) * (1 if t < 24.3 else 0)) / 255.0
            return fr
        z = 2.2 * F.ss((t - 24.3) / 0.9) + 0.02
        return F.warp(BASE_A, max(1.0, z), 0.0, 0.045)

    def plan8():
        img = F.warp(BASE_A, 2.15 + 0.10 * F.ss((t - 25.3) / 9.0), 0.02, -0.03)
        img = _uv_rays(img, t, F.ss((t - 25.6) / 0.8))
        return np.clip(img, 0, 1)

    def plan9():
        z = 1.00 - 0.10 * F.ss((t - 35.1) / 1.9) + 0.015 * F.ss((t - 38.5) / 2.5)
        img = F.warp(BASE_A, z, 0.0, 0.03 + 0.01 * F.ss((t - 35.1) / 2))
        base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
        if t < 39.6:
            bx = 0.16 + 0.30 * F.ss((t - 35.3) / 2.4)
            by = 0.36 + 0.24 * F.ss((t - 35.3) / 2.4)
            spr, pos = _bee_layer(t, (bx * F.TW, by * F.TH, 0.8))
            base.alpha_composite(spr, pos)
        fr = np.asarray(base.convert("RGB"), np.float32) / 255.0
        return fr

    PLANS = [(0.0, plan1), (CUTS[0], plan2), (CUTS[1], plan3), (CUTS[2], plan4),
             (CUTS[3], plan5), (CUTS[4], plan6), (CUTS[5], plan7), (CUTS[6], plan8),
             (CUTS[7], plan9)]

    idx = 0
    for k, (t0, _) in enumerate(PLANS):
        if t >= t0:
            idx = k
    img = PLANS[idx][1]()

    # soft 3-frame crossfade on cuts
    if idx > 0 and abs(t - PLANS[idx][0]) < 0.05:
        k = F.ss((t - PLANS[idx][0]) / 0.05)
        prev = PLANS[idx - 1][1]()
        img = prev * (1 - k) + img * k

    # impact pulses on reveals
    for tc, amp in [(4.2, 0.05), (8.2, 0.04), (15.9, 0.05), (20.5, 0.05),
                    (24.3, 0.05), (25.6, 0.06), (29.0, 0.05), (35.1, 0.05)]:
        if abs(t - tc) < 0.35:
            d = abs(t - tc) / 0.35
            img = img * (1 + amp * (1 - d) ** 2)

    img = np.clip(_grade(np.clip(img, 0, 1)), 0, 1)
    up = Image.fromarray((img * 255).astype(np.uint8)).resize((FW, FH), Image.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=1.8, percent=62, threshold=2))
    frame = np.asarray(up).astype(np.float32) * _vignette()

    frame = np.clip(frame, 0, 255)
    frame = _overlay(frame, t)
    if 8.7 < t < 10.0:
        frame = _spectrum(frame, t, F.ss((t - 8.7) / 0.4) * F.ss((10.0 - t) / 0.25))
    frame = FS.draw_subtitles(frame.astype(np.uint8), t).astype(np.float32)

    g = np.random.default_rng(5000 + i).normal(0, 2.0, (FH // 2, FW // 2)).astype(np.float32)
    g = np.clip(g * 8 + 128, 0, 255).astype(np.uint8)
    g = np.asarray(Image.fromarray(g, "L").resize((FW, FH), Image.BILINEAR), np.float32)[:, :, None]
    frame = frame + (g - 128) * (2.0 / 8.0)

    frame = np.clip(frame, 3, 255)
    return frame.astype(np.uint8)
