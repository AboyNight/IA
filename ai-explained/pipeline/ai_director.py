"""Director — 60 s AI explainer, 8 sections, kinetic typography, 60 FPS."""
import numpy as np
from PIL import Image, ImageFilter

import ai_scenes as S

DUR = 60.0
FPS = 60
FW, FH = 1080, 1920

CUTS = [4.5, 10.5, 17.5, 25.5, 31.5, 39.5, 46.5, 53.5]
SUBCUTS = [2.2, 6.6, 13.0, 18.0, 19.6, 21.2, 22.8, 27.0, 32.0, 34.6, 36.6,
           40.9, 41.3, 47.2, 50.7, 54.4, 57.6, 58.3]

CACHE = {}

def _vig():
    if "VIG" not in CACHE:
        yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
        r = np.sqrt(((xx - FW / 2) / (FW / 2)) ** 2 + ((yy - FH * 0.5) / (FH * 0.75)) ** 2)
        CACHE["VIG"] = (1.0 - 0.36 * np.clip(r - 0.30, 0, 2) ** 1.8)[:, :, None].astype(np.float32)
    return CACHE["VIG"]

def _grade(img):
    x = np.clip(img, 0, 1)
    sc = x * x * (3 - 2 * x)
    img = x * 0.70 + sc * 0.30
    vec = np.array([0.299, 0.587, 0.114], np.float32)[:, None]
    l = img @ vec
    img += (np.array([0.004, 0.014, 0.024], np.float32) * (1 - l) -
            np.array([0.010, 0.004, -0.010], np.float32) * l)
    l2 = img @ vec
    return l2 + (img - l2) * 1.18

def _snow(img, t):
    if "SNOW" not in CACHE:
        rng = np.random.default_rng(21)
        n = 190
        CACHE["SNOW"] = {k: rng.random(n).astype(np.float32) for k in "xyds"}
    sn = CACHE["SNOW"]
    n = len(sn["x"])
    yy = (sn["y"] + t * (0.006 + 0.022 * sn["d"])) % 1.15 - 0.07
    xx = (sn["x"] + 0.004 * np.sin(t * 0.6 + sn["s"] * 6.28)) % 1.0
    im = S.to_img(img)
    ov = Image.new("RGBA", (S.TW, S.TH), (0, 0, 0, 0))
    from PIL import ImageDraw
    d = ImageDraw.Draw(ov)
    for i in range(n):
        r = 0.8 + 2.2 * sn["d"][i]
        br = int(28 + 105 * sn["d"][i])
        x, y = xx[i] * S.TW, yy[i] * S.TH
        d.ellipse([x - r, y - r, x + r, y + r], fill=(150, 200, 240, br))
    im.alpha_composite(ov)
    return S.to_arr(im)

def render_frame(i):
    t = (i + 0.5) / FPS
    img = S.bg()
    img = S.grid_bg(img, t, alpha=0.16)

    # ---- section scenes ----
    if t < 4.5:
        img = S.scene_chat(img, t)
    elif t < 10.5:
        img = S.scene_tokens(img, t)
    elif t < 17.5:
        img = S.scene_net(img, t)
    elif t < 25.5:
        img = S.scene_math(img, t)
    elif t < 31.5:
        img = S.scene_layers(img, t)
    elif t < 39.5:
        img = S.scene_predict(img, t)
    elif t < 46.5:
        img = S.scene_autoc(img, t)
    elif t < 53.5:
        img = S.scene_train(img, t)
    else:
        img = S.scene_counter(img, t)

    # subtle camera breath + zoom-burst on cuts
    burst = 0.0
    for c in CUTS + SUBCUTS:
        dt = abs(t - c)
        if dt < 0.07:
            burst = max(burst, 1.0 - dt / 0.07)
    z = 1.03 + 0.012 * np.sin(t * 0.8) - 0.05 * burst
    img = S.warp(img, z, 0.0, 0.008 * np.sin(t * 0.5))
    if burst > 0:
        img = S.blur_rgb(img, 0.8 + 2.6 * burst)

    img = _snow(img, t)
    img = np.clip(_grade(np.clip(img, 0, 1)), 0, 1)

    up = Image.fromarray((img * 255).astype(np.uint8)).resize((FW, FH), Image.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=1.8, percent=68, threshold=2))
    frame = np.asarray(up).astype(np.float32) * _vig()

    # impact pulses on section starts
    for tc, amp in [(0.5, 0.05), (2.2, 0.06), (4.5, 0.06), (10.5, 0.06), (17.5, 0.06),
                    (18.0, 0.05), (25.5, 0.06), (31.5, 0.07), (34.6, 0.08), (39.5, 0.06),
                    (46.5, 0.06), (50.7, 0.06), (53.5, 0.07), (57.6, 0.07), (58.3, 0.06)]:
        if abs(t - tc) < 0.35:
            dd = abs(t - tc) / 0.35
            frame = frame * (1 + amp * (1 - dd) ** 2)

    frame = np.clip(frame, 0, 255)
    frame = np.asarray(S.draw_captions(frame / 255.0, t), np.float32) * 255.0

    g = np.random.default_rng(5000 + i).normal(0, 2.0, (FH // 2, FW // 2)).astype(np.float32)
    g = np.clip(g * 8 + 128, 0, 255).astype(np.uint8)
    g = np.asarray(Image.fromarray(g, "L").resize((FW, FH), Image.BILINEAR), np.float32)[:, :, None]
    frame = frame + (g - 128) * (2.0 / 8.0)

    frame = np.clip(frame, 3, 255)
    return frame.astype(np.uint8)
