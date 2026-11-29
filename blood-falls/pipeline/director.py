"""Director: per-frame composition, camera choreography, transitions, post-FX."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import scenes as S
import subtitles as ST

DUR = 39.5
FPS = 30
FW, FH = 1080, 1920

_vig = None

def _vignette():
    global _vig
    if _vig is None:
        h, w = FH, FW
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h * 0.5) / (h * 0.72)) ** 2)
        _vig = (1.0 - 0.34 * np.clip(r - 0.35, 0, 2) ** 1.8)[:, :, None].astype(np.float32)
    return _vig

def _grade(img):
    x = np.clip(img, 0, 1)
    sc = x * x * (3 - 2 * x)
    img = x * 0.72 + sc * 0.28
    vec = np.array([0.299, 0.587, 0.114], np.float32)[:, None]
    luma = img @ vec
    img += (np.array([0.010, 0.030, 0.055], np.float32) * (1 - luma) -
            np.array([0.012, 0.004, -0.010], np.float32) * luma)
    l2 = img @ vec
    img = l2 + (img - l2) * 1.12
    return img

def _flash(img, amt, color=(255, 255, 255)):
    if amt <= 0.001:
        return img
    c = np.array(color, np.float32) / 255.0
    return img + c[None, None, :] * amt

def _streaks(img, t, amt):
    if amt <= 0.01:
        return img
    h, w = img.shape[:2]
    sn = S.ScrollNoise(66).sample(w, h, oy=t * 9.0, zoom=0.5, octaves=3)
    streaks = np.clip((sn - 0.6) * 2.5, 0, 1) * amt
    return img + streaks[:, :, None] * np.array((200, 225, 245), np.float32) / 255.0

def _title(img255, t):
    if not (5.22 <= t <= 8.9):
        return img255
    tin = S.ss((t - 5.22) / 0.35)
    tout = S.ss((8.9 - t) / 0.45)
    alpha = min(tin, tout)
    scale = 1.0 + (1 - tin) * 0.25
    base = Image.fromarray(np.clip(img255, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f1 = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", int(104 * scale))
    f2 = ImageFont.truetype("assets/fonts/Montserrat-ExtraBold.ttf", 34)
    txt = "BLOOD FALLS"
    bb = d.textbbox((0, 0), txt, font=f1)
    tw = bb[2] - bb[0]
    x, y = (FW - tw) // 2, 360
    d.text((x + 4, y + 6), txt, font=f1, fill=(0, 0, 0, int(180 * alpha)))
    d.text((x, y), txt, font=f1, fill=(255, 245, 240, int(255 * alpha)),
           stroke_width=3, stroke_fill=(120, 20, 8, int(255 * alpha)))
    bw = int(tw * tin)
    d.rounded_rectangle([(FW - bw) // 2, y + bb[3] + 26, (FW + bw) // 2, y + bb[3] + 34],
                        radius=4, fill=(238, 92, 34, int(255 * alpha)))
    sub = "GLACIER TAYLOR  \u00b7  ANTARCTIQUE"
    bb2 = d.textbbox((0, 0), sub, font=f2)
    d.text(((FW - (bb2[2] - bb2[0])) // 2, y + bb[3] + 58), sub, font=f2,
           fill=(225, 232, 240, int(230 * alpha * tout)))
    base.alpha_composite(ov.filter(ImageFilter.GaussianBlur(0.6)))
    return np.asarray(base.convert("RGB")).astype(np.float32)

def _crossfade(a, b, k):
    return a * (1 - k) + b * k

def render_frame(i):
    t = (i + 0.5) / FPS
    shx, shy = S.cam_shake(t)
    near = lambda a, b: a - 0.55 <= t <= b + 0.55

    img = None

    if near(0.0, 2.95):
        z1 = 1.02 + 0.16 * S.ss(t / 2.55)
        red1 = 0.45 + 0.55 * S.ss((t - 1.10) / 1.10)
        A = S.scene_falls_close(t, red1, z1)[0]
        A = S.warp(A, z1 + 0.06, shx, shy)
        img = A

    if near(2.55, 10.75):
        wz = 1.62 - 0.57 * S.ss((t - 2.55) / 1.7) if t < 4.25 else 1.05 + 0.02 * np.sin(t * 0.5)
        wpx = -0.012 + 0.05 * S.ss((t - 4.2) / 6.0)
        Wimg = S.scene_wide(t, wz, river=(t > 34.0), red_amt=1.0)[0]
        Bimg = S.warp(Wimg, wz, wpx + shx * 0.6, -0.01 + shy * 0.6)
        img = Bimg if img is None else _crossfade(img, Bimg, S.ss((t - 2.55) / 0.40))

    if near(10.20, 15.05):
        redness = 1.0 - 0.95 * S.ss((t - 12.10) / 1.05)
        Cimg = np.clip(S.scene_water_science(t, redness), 0, 1)
        img = Cimg if img is None else _crossfade(img, Cimg, S.ss((t - 10.20) / 0.35))

    if near(14.55, 21.55):
        dive = S.ss((t - 14.55) / 0.9)
        uz = 1.55 - 0.55 * dive
        iron = S.ss((t - 17.60) / 0.9)
        salt = S.ss((t - 16.10) / 0.8)
        upan = -0.05 + 0.04 * S.ss((t - 16.0) / 5.0)
        u = S.scene_under_ice(t, uz, upan, iron, salt)[0]
        Dimg = S.warp(u, uz, shx * 0.5, upan * 0.4 + shy * 0.5)
        img = Dimg if img is None else _crossfade(img, Dimg, S.ss((t - 14.55) / 0.40))

    if near(21.00, 24.35):
        prog = S.ss((t - 21.0) / 2.5)
        Eimg = np.clip(S.scene_crevasse(t, prog), 0, 1)
        img = Eimg if img is None else _crossfade(img, Eimg, S.ss((t - 21.00) / 0.35))

    if near(23.80, 30.15):
        ox = S.ss((t - 24.05) / 1.6)
        oz = 1.18 - 0.18 * S.ss((t - 23.8) / 2.0)
        Fimg = S.warp(np.clip(S.scene_oxidation(t, ox), 0, 1), oz, shx * 0.4, shy * 0.4)
        img = Fimg if img is None else _crossfade(img, Fimg, S.ss((t - 23.80) / 0.35))

    if near(29.60, 34.45):
        mprog = S.ss((t - 29.6) / 1.2)
        mz = 1.35 - 0.30 * mprog
        Gimg = S.warp(np.clip(S.scene_micro(t, mprog), 0, 1), mz, shx * 0.3, shy * 0.3)
        img = Gimg if img is None else _crossfade(img, Gimg, S.ss((t - 29.60) / 0.35))

    if t >= 33.90:
        fz = 1.38 - 0.36 * S.ss((t - 33.9) / 1.5) + 0.10 * S.ss((t - 35.6) / 3.9)
        Himg = S.warp(S.scene_wide(t, fz, river=True, red_amt=1.0)[0], fz, shx * 0.5, shy * 0.5)
        img = Himg if img is None else _crossfade(img, Himg, S.ss((t - 33.90) / 0.40))

    # --- transition accents ---
    if 2.50 <= t <= 3.1:
        img = _streaks(img, t, 0.10 * (1 - abs(t - 2.8) / 0.3))
    if 14.45 <= t <= 15.05:
        pk = max(0.0, 1 - abs(t - 14.75) / 0.30)
        img = _flash(img, 0.42 * pk, (200, 228, 255))
        img = _streaks(img, t * 3, 0.30 * pk)
    if 21.0 <= t <= 21.6:
        pk = max(0.0, 1 - abs(t - 21.3) / 0.3)
        img = _flash(img, 0.10 * pk, (180, 220, 255))
    if 29.55 <= t <= 30.0:
        pk = max(0.0, 1 - abs(t - 29.78) / 0.23)
        img = _flash(img, 0.14 * pk, (120, 255, 200))
    if 33.85 <= t <= 34.35:
        pk = max(0.0, 1 - abs(t - 34.1) / 0.25)
        img = _flash(img, 0.30 * pk, (255, 240, 230))
        img = _streaks(img, t * 2, 0.22 * pk)

    for tc, amp in [(1.8, 0.05), (5.3, 0.05), (12.4, 0.06), (15.15, 0.07),
                    (18.0, 0.06), (24.2, 0.09), (29.85, 0.05), (34.55, 0.06)]:
        if abs(t - tc) < 0.30:
            d = abs(t - tc) / 0.30
            img = img * (1 + amp * (1 - d) ** 2)

    # --- post ---
    img = _grade(img)
    up = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((FW, FH), Image.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=2))
    frame = np.asarray(up).astype(np.float32) * _vignette()

    frame = _title(frame, t)
    frame = ST.draw_subtitles(frame.astype(np.uint8), t).astype(np.float32)

    g = np.random.default_rng(1000 + i).normal(0, 2.1, (FH // 2, FW // 2)).astype(np.float32)
    g = np.clip(g * 8 + 128, 0, 255).astype(np.uint8)
    g = np.asarray(Image.fromarray(g, "L").resize((FW, FH), Image.BILINEAR), np.float32)[:, :, None]
    frame = frame + (g - 128) * (2.1 / 8.0)

    frame = np.clip(frame, 3, 255)
    return frame.astype(np.uint8)
