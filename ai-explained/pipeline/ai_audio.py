"""Sound design — 60 s driving electronic bed + SFX (no voice, no ducking)."""
import numpy as np
import wave

SR = 48000
DUR = 60.0
N = int(SR * DUR)
t = np.arange(N, dtype=np.float32) / SR
rng = np.random.default_rng(5)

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
    na, nr = min(int(a * SR), n), min(int(r * SR), n)
    if na > 0: e[:na] = np.linspace(0, 1, na)
    if nr > 0: e[-nr:] *= np.linspace(1, 0, nr)
    return e

audio = np.zeros((N, 2), np.float32)
music = np.zeros(N, np.float32)

BPM = 100.0
beat = 60.0 / BPM

# ---------- driving bass (D minor, 8th notes) ----------
bass_seq = [73.42, 73.42, 110.0, 73.42, 87.31, 87.31, 110.0, 87.31]  # D2 D2 A2 D2 F2 F2 A2 F2
n8 = int(beat / 2 * SR)
k = 0
while k * n8 < N:
    f = bass_seq[k % len(bass_seq)]
    m = min(n8, N - k * n8)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = (np.sign(np.sin(2 * np.pi * f * tt)) * 0.5 + 0.5 * np.sin(2 * np.pi * f * tt))
    sig = fft_filter(sig, 0.0008, 0.06) * adsr(m, 0.008, 0.09) * (0.5 + 0.5 * np.exp(-tt * 6))
    music[k * n8:k * n8 + m] += sig * 0.16
    k += 1

# ---------- pad ----------
pad_f = [146.83, 220.0, 293.66]
pad = sum(np.sin(2 * np.pi * f * t + 0.7 * np.sin(2 * np.pi * 0.05 * i + t * 0.13)) for i, f in enumerate(pad_f))
swell = np.clip(0.55 + 0.45 * np.sin(2 * np.pi * t / 15.0 - 1.0), 0, 1)
pad = fft_filter(pad, 0.0015, 0.05) * swell
music += pad * 0.075

# ---------- arpeggio (16ths, enters at 10.5s) ----------
arp = [293.66, 349.23, 440.0, 587.33]
n16 = int(beat / 4 * SR)
k = 0
while k * n16 < N:
    t0 = k * n16 / SR
    if t0 > 10.5:
        f = arp[k % 4]
        m = min(n16, N - k * n16)
        tt = np.arange(m, dtype=np.float32) / SR
        sig = np.sin(2 * np.pi * f * tt + 0.4 * np.sin(2 * np.pi * 2 * f * tt))
        sig *= adsr(m, 0.004, 0.10) * np.exp(-tt * 9)
        music[k * n16:k * n16 + m] += sig * 0.055
    k += 1

music_l = fft_filter(music, 0.001, 0.14)

# ---------- SFX ----------
def whoosh(t0, dur=0.55, pan=0.0, gain=0.4):
    n0 = int(t0 * SR)
    m = min(int(dur * SR), N - n0)
    if m <= 0: return
    e = adsr(m, 0.13, 0.40) ** 1.3
    x = rng.normal(0, 1, m).astype(np.float32)
    tt = np.linspace(0, 1, m, dtype=np.float32)
    lo = fft_filter(x, 0.006, 0.07)
    hi = fft_filter(x, 0.07, 0.40)
    sig = lo * (1 - tt) + hi * tt
    l, r = 1 - max(0, pan), 1 - max(0, -pan)
    audio[n0:n0 + m, 0] += sig * e * gain * l
    audio[n0:n0 + m, 1] += sig * e * gain * r

def impact(t0, gain=0.7, freq=50.0):
    n0 = int(t0 * SR); m = min(int(0.7 * SR), N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    e = np.exp(-tt * 7)
    sig = np.sin(2 * np.pi * freq * tt * (1 - 0.22 * tt)) * e
    sig += fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.02, 0.22) * e * 0.3
    audio[n0:n0 + m, 0] += sig * gain
    audio[n0:n0 + m, 1] += sig * gain

def blip(t0, f=1500, gain=0.10, dur=0.18):
    n0 = int(t0 * SR); m = min(int(dur * SR), N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * f * tt + 2.0 * np.sin(2 * np.pi * 2.2 * f * tt)) * adsr(m, 0.01, 0.14)
    audio[n0:n0 + m, 0] += sig * gain
    audio[n0:n0 + m, 1] += np.roll(sig, 120) * gain

def riser(t0, t1, gain=0.16):
    n0, n1 = int(t0 * SR), int(t1 * SR)
    m = n1 - n0
    tt = np.arange(m, dtype=np.float32) / SR
    fr = 160 + 900 * (tt / (m / SR)) ** 2
    ph = 2 * np.pi * np.cumsum(fr) / SR
    sig = np.sin(ph) * (tt / (m / SR)) ** 2 * gain
    sig += fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.02, 0.3) * (tt / (m / SR)) ** 2 * gain * 0.7
    audio[n0:n1, 0] += sig
    audio[n0:n1, 1] += np.roll(sig, 200)

for k, c in enumerate([4.5, 10.5, 17.5, 25.5, 31.5, 39.5, 46.5, 53.5]):
    whoosh(c - 0.13, pan=(-1) ** k * 0.4, gain=0.45)
for c in [2.2, 6.6, 13.0, 18.0, 27.0, 32.0, 40.9, 47.2, 50.7]:
    whoosh(c - 0.08, dur=0.35, pan=rng.random() - 0.5, gain=0.28)

for t0, g in [(0.5, 0.6), (2.2, 0.7), (4.5, 0.8), (6.6, 0.5), (10.5, 0.8), (13.0, 0.5),
              (17.5, 0.8), (18.0, 0.55), (21.2, 0.5), (22.8, 0.5), (25.5, 0.7),
              (31.5, 0.8), (34.6, 0.9), (36.6, 0.5), (39.5, 0.7), (41.3, 0.5),
              (46.5, 0.7), (50.7, 0.7), (53.5, 0.85), (57.6, 0.9), (58.3, 0.85)]:
    impact(t0, gain=g)

# token pops, node blips, bar ticks, counter ticks
for t0, f in [(4.8, 900), (5.0, 980), (5.2, 1060), (5.4, 1140), (5.6, 1230),
              (6.7, 1400), (6.9, 1480), (7.1, 1560), (7.3, 1640), (7.5, 1730)]:
    blip(t0, f, 0.09, 0.14)
for t0 in [13.0, 13.6, 14.2, 14.8, 15.4, 16.0, 16.6, 17.2]:
    blip(t0, 1200 + (t0 * 13) % 500, 0.07, 0.12)
for t0 in [32.2, 32.4, 32.6, 32.8, 33.0]:
    blip(t0, 1000, 0.08, 0.12)
for t0 in np.arange(54.4, 57.4, 0.24):
    blip(t0, 1700 + (t0 - 54.4) * 400, 0.09, 0.10)
blip(34.6, 2100, 0.14, 0.30)
blip(58.3, 2400, 0.14, 0.35)

riser(30.4, 31.5)
riser(52.4, 53.5)
riser(56.9, 57.6, gain=0.12)

# ---------- mix ----------
musicst = np.stack([music_l, np.roll(music_l, 400)], 1)
mix = musicst + audio
mix = np.tanh(mix * 1.15) * 0.92
mix /= max(1e-6, np.abs(mix).max()) / 0.94
fi = int(0.15 * SR); fo = int(1.0 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]
mix[-fo:] *= np.linspace(1, 0, fo)[:, None]

pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
w = wave.open("audio/mix.wav", "wb")
w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
w.writeframes(pcm.tobytes())
w.close()
print("mix.wav:", mix.shape, "peak", round(float(np.abs(mix).max()), 3))
