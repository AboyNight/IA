"""Sound design: mysterious documentary music, bee buzz, nature, whooshes, impacts, ducked voice."""
import numpy as np
import wave

SR = 48000
DUR = 41.5
N = int(SR * DUR)
t = np.arange(N, dtype=np.float32) / SR
rng = np.random.default_rng(7)

def env_points(points, n=N):
    tt = np.linspace(0, DUR, n, dtype=np.float32)
    xs = np.array([p[0] for p in points], np.float32)
    ys = np.array([p[1] for p in points], np.float32)
    return np.interp(tt, xs, ys).astype(np.float32)

def fft_filter(x, lo, hi, soft=0.4):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    ny = SR / 2
    g = np.ones_like(f)
    if lo > 0:
        g *= 1 / (1 + np.exp(-(f - lo * ny) / (lo * ny * soft + 1)))
    if hi < 1:
        g *= 1 / (1 + np.exp((f - hi * ny) / (hi * ny * soft + 1)))
    return np.fft.irfft(X * g, len(x)).astype(np.float32)

def adsr(n, a, r):
    e = np.ones(n, np.float32)
    na, nr = int(a * SR), int(r * SR)
    if na > 0: e[:na] = np.linspace(0, 1, na)
    if nr > 0: e[-nr:] *= np.linspace(1, 0, nr)
    return e

# ---------- voice ----------
wf = wave.open("audio/voice.wav", "rb")
v = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2).mean(axis=1) / 32768.0
wf.close()
voice = np.zeros(N, np.float32)
voice[:len(v)] = v
voice = np.tanh(voice * 1.6) * 0.9
voice /= max(1e-6, np.abs(voice).max()) / 0.89

win = 2400
ve = np.convolve(np.abs(voice), np.ones(win) / win, mode="same").astype(np.float32)
ve = np.clip(ve / (np.percentile(ve, 92) + 1e-6), 0, 1)
duck = 1.0 - 0.60 * np.clip(ve, 0, 1) ** 0.6

# ---------- mysterious documentary pad (A minor) ----------
def note(f, t0, dur, gain=0.1, bright=0.0):
    n0 = int(t0 * SR); m = int(dur * SR)
    if n0 >= N: return
    m = min(m, N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = (np.sin(2 * np.pi * f * tt) + bright * 0.4 * np.sin(2 * np.pi * 2 * f * tt) +
           0.25 * np.sin(2 * np.pi * 3 * f * tt))
    e = adsr(m, 0.05, dur * 0.7) * np.exp(-tt * 1.2)
    return n0, sig * e * gain

music = np.zeros(N, np.float32)
# sustained pad
pad_f = [110.0, 130.8, 164.8]
pad = sum(np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * 0.05 * i + t * 0.11)) for i, f in enumerate(pad_f))
pad = fft_filter(pad, 0.002, 0.045) * env_points([(0, 0.5), (3, 0.8), (35.0, 0.8), (38.5, 1.0), (41.5, 0.85)])
music += pad * 0.075
# sparse mallet motif (A minor pentatonic), more active after reveal at 4.2
notes_seq = [(0.5, 220.0), (2.4, 261.6), (4.3, 329.6), (6.3, 220.0), (8.5, 392.0),
             (10.1, 329.6), (13.3, 261.6), (15.9, 220.0), (17.8, 293.7), (19.7, 329.6),
             (22.0, 392.0), (24.0, 440.0), (25.5, 261.6), (29.0, 329.6), (31.0, 392.0),
             (33.4, 293.7), (35.1, 440.0), (37.5, 329.6), (39.5, 220.0)]
for t0, f in notes_seq:
    r = note(f, t0, 2.2, gain=0.055, bright=0.3)
    if r:
        n0, sig = r
        music[n0:n0 + len(sig)] += sig
music_l = fft_filter(music, 0.001, 0.12)

# ---------- bee buzz ----------
def buzz(t0, t1, gain=0.14, f0=165.0):
    n0, n1 = int(t0 * SR), min(N, int(t1 * SR))
    m = n1 - n0
    if m <= 0: return
    tt = np.arange(m, dtype=np.float32) / SR
    jitter = 12 * np.sin(2 * np.pi * 3.1 * tt) + 6 * np.sin(2 * np.pi * 7.3 * tt)
    saw = 2 * ((f0 + jitter) * tt) % 1.0 - 0.5
    am = 0.6 + 0.4 * np.sin(2 * np.pi * 26 * tt)
    sig = fft_filter(saw * am, 0.01, 0.12) * adsr(m, 0.3, 0.4)
    p = 0.85 + 0.15 * rng.random()
    audio[n0:n1, 0] += sig * gain * p
    audio[n1 - m:n1, 1] += np.roll(sig, 300) * gain * (1.3 - p)

audio = np.zeros((N, 2), np.float32)
# bee moments: flight P3, landing P7, finale P9
for a0, a1 in [(6.15, 8.2), (19.6, 25.1), (35.3, 39.8)]:
    buzz(a0, a1)

# ---------- nature ambience: birds + leaves ----------
for t0 in [1.6, 5.8, 12.4, 21.8, 36.2, 38.4]:
    n0 = int(t0 * SR); m = int(0.5 * SR)
    if n0 + m >= N: continue
    tt = np.arange(m, dtype=np.float32) / SR
    f0 = 2400 + rng.random() * 1800
    chirp = np.sin(2 * np.pi * (f0 + 900 * np.sin(2 * np.pi * 6 * tt)) * tt)
    e = adsr(m, 0.05, 0.3)
    audio[n0:n0 + m, 0] += chirp * e * 0.035
    audio[n0:n0 + m, 1] += chirp * e * 0.03
leaves = fft_filter(rng.normal(0, 1, N).astype(np.float32), 0.06, 0.3)
lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t)
audio[:, 0] += leaves * lfo * 0.022
audio[:, 1] += np.roll(leaves, 800) * (0.8 - 0.4 * lfo) * 0.022

# ---------- whooshes on cuts ----------
def whoosh(t0, dur=0.55, pan=0.0, gain=0.4):
    n0 = int(t0 * SR)
    m = min(int(dur * SR), N - n0)
    if m <= 0: return
    e = adsr(m, 0.12, 0.45) ** 1.3
    x = rng.normal(0, 1, m).astype(np.float32)
    tt = np.linspace(0, 1, m, dtype=np.float32)
    lo = fft_filter(x, 0.008, 0.08)
    hi = fft_filter(x, 0.08, 0.4)
    sig = lo * (1 - tt) + hi * tt
    l, r = 1 - max(0, pan), 1 - max(0, -pan)
    audio[n0:n0 + m, 0] += sig * e * gain * l
    audio[n0:n0 + m, 1] += sig * e * gain * r

cuts = [3.95, 6.15, 9.95, 13.20, 15.80, 19.60, 25.30, 34.95]
for k, c in enumerate(cuts):
    whoosh(c - 0.12, pan=(-1) ** k * 0.4, gain=0.42)

# ---------- impacts on reveals ----------
def impact(t0, gain=0.7, freq=52.0):
    n0 = int(t0 * SR); m = min(int(0.6 * SR), N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    e = np.exp(-tt * 8)
    sig = np.sin(2 * np.pi * freq * tt * (1 - 0.2 * tt)) * e
    sig += fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.03, 0.25) * e * 0.3
    audio[n0:n0 + m, 0] += sig * gain
    audio[n0:n0 + m, 1] += sig * gain

for t0, g in [(0.15, 0.5), (4.2, 0.8), (8.2, 0.55), (10.1, 0.5), (15.9, 0.65),
              (20.4, 0.6), (24.3, 0.6), (25.5, 0.75), (29.0, 0.55), (35.1, 0.8)]:
    impact(t0, gain=g)

# ---------- shimmer blips on UV reveals ----------
for t0, f in [(5.0, 1560), (11.5, 1750), (21.2, 1400), (29.2, 1880), (36.0, 1650)]:
    n0 = int(t0 * SR); m = int(0.35 * SR)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * f * tt + 2.5 * np.sin(2 * np.pi * 2.1 * f * tt)) * adsr(m, 0.02, 0.28)
    audio[n0:n0 + m, 0] += sig * 0.10
    audio[n0:n0 + m, 1] += sig * 0.12

# ---------- mix ----------
musicst = np.stack([music_l * duck, np.roll(music_l, 400) * duck], 1)
vst = np.stack([voice, voice], 1)
mix = vst * 1.0 + musicst + audio * duck[:, None]
mix = np.tanh(mix * 1.12) * 0.92
mix /= max(1e-6, np.abs(mix).max()) / 0.94
fi = int(0.12 * SR); fo = int(0.7 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]
mix[-fo:] *= np.linspace(1, 0, fo)[:, None]

pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
w = wave.open("audio/mix.wav", "wb")
w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
w.writeframes(pcm.tobytes())
w.close()
print("mix.wav:", mix.shape, "peak", round(float(np.abs(mix).max()), 3))
