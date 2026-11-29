"""Sound design + final mix: glacial ambience, wind, cracks, whooshes, impacts, ducked voice."""
import numpy as np
import wave

SR = 48000
DUR = 39.5
N = int(SR * DUR)

def env_points(points, n=N):
    """Piecewise-linear envelope from [(t, v), ...]."""
    t = np.linspace(0, DUR, n, dtype=np.float32)
    xs = np.array([p[0] for p in points], np.float32)
    ys = np.array([p[1] for p in points], np.float32)
    return np.interp(t, xs, ys).astype(np.float32)

def fft_filter(x, lo, hi, soft=0.4):
    """Bandpass via FFT with soft edges (fractions of Nyquist)."""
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
    if na > 0:
        e[:na] = np.linspace(0, 1, na)
    if nr > 0:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e

rng = np.random.default_rng(42)

# ---------- voice ----------
wf = wave.open("audio/voice.wav", "rb")
v = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2).mean(axis=1) / 32768.0
wf.close()
voice = np.zeros(N, np.float32)
voice[:len(v)] = v
voice = np.tanh(voice * 1.6) * 0.9          # gentle compression
voice /= max(1e-6, np.abs(voice).max()) / 0.89

# voice envelope for ducking
win = 2400  # 50 ms
ve = np.convolve(np.abs(voice), np.ones(win) / win, mode="same").astype(np.float32)
ve = np.clip(ve / (np.percentile(ve, 92) + 1e-6), 0, 1)
duck = 1.0 - 0.62 * np.clip(ve, 0, 1) ** 0.6

# ---------- glacial drone bed ----------
t = np.arange(N, dtype=np.float32) / SR
drone = (0.9 * np.sin(2 * np.pi * 55 * t + 1.3 * np.sin(2 * np.pi * 0.07 * t)) +
         0.6 * np.sin(2 * np.pi * 82.5 * t + 0.9 * np.sin(2 * np.pi * 0.11 * t)) +
         0.45 * np.sin(2 * np.pi * 110.3 * t) +
         0.30 * np.sin(2 * np.pi * 164.8 * t + 0.5 * np.sin(2 * np.pi * 0.05 * t)))
drone *= env_points([(0, 0.0), (1.2, 0.8), (33.5, 0.8), (36.5, 1.0), (39.5, 0.9)])
brown = np.cumsum(rng.normal(0, 1, N)).astype(np.float32)
brown = fft_filter(brown / (np.abs(brown).max() + 1e-6), 0.004, 0.03)
drone = fft_filter(drone * 0.5 + brown * 0.7, 0.003, 0.06) * 0.10

# ---------- polar wind ----------
w1 = fft_filter(rng.normal(0, 1, N).astype(np.float32), 0.01, 0.05)
w2 = fft_filter(rng.normal(0, 1, N).astype(np.float32), 0.03, 0.12)
lfo = 0.55 + 0.45 * np.sin(2 * np.pi * 0.13 * t + 1.0) * np.sin(2 * np.pi * 0.041 * t)
exterior = env_points([(0, 1.0), (9.8, 1.0), (10.6, 0.25), (14.2, 0.25), (15.2, 0.12),
                       (20.8, 0.12), (21.4, 0.5), (23.4, 0.9), (24.2, 0.55),
                       (29.2, 0.5), (30.2, 0.06), (33.4, 0.06), (34.4, 1.0), (39.5, 1.0)])
wind = (w1 * 0.8 + w2 * 0.35) * lfo * exterior * 0.16

# ---------- whooshes ----------
def whoosh(t0, dur=0.75, pan=0.0, gain=0.5):
    n0 = int(t0 * SR); n1 = min(N, n0 + int(dur * SR))
    if n0 >= N: return np.zeros((N, 2), np.float32)
    m = n1 - n0
    e = adsr(m, 0.18, 0.62) ** 1.4
    x = rng.normal(0, 1, m).astype(np.float32)
    tt = np.linspace(0, 1, m, dtype=np.float32)
    lo = fft_filter(x, 0.01, 0.10)
    hi = fft_filter(x, 0.10, 0.45)
    sig = lo * (1 - tt) + hi * tt
    out = np.zeros((N, 2), np.float32)
    l, r = 1 - max(0, pan), 1 - max(0, -pan)
    out[n0:n1, 0] = sig * e * gain * l
    out[n0:n1, 1] = sig * e * gain * r
    return out

def impact(t0, gain=0.9, freq=46.0):
    n0 = int(t0 * SR); m = int(0.65 * SR)
    if n0 >= N: return np.zeros((N, 2), np.float32)
    m = min(m, N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    e = np.exp(-tt * 7.5)
    sig = np.sin(2 * np.pi * freq * tt * (1 - 0.25 * tt)) * e + fft_filter(
        rng.normal(0, 1, m).astype(np.float32), 0.02, 0.2) * e * 0.4
    out = np.zeros((N, 2), np.float32)
    out[n0:n0 + m, 0] = sig * gain
    out[n0:n0 + m, 1] = sig * gain
    return out

def crack(t0, gain=0.5):
    n0 = int(t0 * SR); m = int(0.35 * SR)
    if n0 >= N: return np.zeros((N, 2), np.float32)
    m = min(m, N - n0)
    sig = np.zeros(m, np.float32)
    k = int(m * 0.5)
    idx = rng.integers(0, m - 2, k)
    sig[idx] = rng.normal(0, 1, k).astype(np.float32)
    sig = fft_filter(sig, 0.12, 0.7) * np.exp(-np.arange(m) / (SR * 0.045))
    out = np.zeros((N, 2), np.float32)
    p = 0.8 + 0.2 * rng.random()
    out[n0:n0 + m, 0] = sig * gain * p
    out[n0:n0 + m, 1] = sig * gain * (1.4 - p)
    return out

def blip(t0, gain=0.16, f=1500.0):
    n0 = int(t0 * SR); m = int(0.30 * SR)
    if n0 >= N: return np.zeros((N, 2), np.float32)
    m = min(m, N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * f * tt + 3 * np.sin(2 * np.pi * 2.2 * f * tt)) * adsr(m, 0.02, 0.25)
    out = np.zeros((N, 2), np.float32)
    out[n0:n0 + m, 0] = sig * gain * 0.7
    out[n0:n0 + m, 1] = sig * gain
    return out

sfx = np.zeros((N, 2), np.float32)
whooshes = [(2.55, -0.5), (10.20, 0.5), (14.55, 0.0), (21.00, -0.4), (23.80, 0.4), (29.60, -0.3), (33.90, 0.2)]
for t0, p in whooshes:
    sfx += whoosh(t0, pan=p, gain=0.55)
for t0, g, f in [(1.8, 0.8, 44), (5.3, 0.6, 50), (12.4, 0.55, 44), (15.15, 0.85, 40),
                 (18.0, 0.6, 46), (24.2, 0.95, 42), (29.85, 0.6, 55), (34.55, 0.9, 40)]:
    sfx += impact(t0, gain=g, freq=f)
for t0, g in [(2.2, 0.4), (8.6, 0.3), (14.5, 0.5), (18.6, 0.35), (26.4, 0.28), (33.9, 0.45), (37.2, 0.25)]:
    sfx += crack(t0, gain=g)
for t0, f in [(16.2, 1400), (17.7, 1650), (25.0, 1250), (30.0, 1750)]:
    sfx += blip(t0, f=f)
# riser into the final reveal
n0 = int(33.30 * SR); m = int(1.15 * SR)
riser = fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.02, 0.5)
tt = np.linspace(0, 1, m, dtype=np.float32)
sfx[n0:n0 + m] += (riser * (tt ** 2.2) * 0.4)[:, None]

# ---------- mix ----------
music = drone[:, None] * np.array([1.0, 0.94], np.float32) * duck[:, None]
windst = np.stack([wind * 1.0, np.roll(wind, int(0.011 * SR)) * 0.92], 1) * duck[:, None]
mix = voice[:, None] * 1.0 + music + windst + sfx * 0.9
mix = np.tanh(mix * 1.15) * 0.92
mix /= max(1e-6, np.abs(mix).max()) / 0.94
# fade-in 0.15s / fade-out 0.6s
fi = int(0.15 * SR); fo = int(0.6 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]
mix[-fo:] *= np.linspace(1, 0, fo)[:, None]

pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
ww = wave.open("audio/mix.wav", "wb")
ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR)
ww.writeframes(pcm.tobytes())
ww.close()
print("mix.wav written:", mix.shape, "peak", np.abs(mix).max())
