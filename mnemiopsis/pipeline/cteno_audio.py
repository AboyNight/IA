"""Sound design: deep documentary pad (D minor), underwater ambience, bubbles,
whooshes, impacts, pore open/close, clock ticks, ducked voice."""
import numpy as np
import wave

SR = 48000
DUR = 46.0
N = int(SR * DUR)
t = np.arange(N, dtype=np.float32) / SR
rng = np.random.default_rng(11)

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

# ---------- deep mysterious pad (D minor) ----------
pad_f = [73.4, 110.0, 146.8]
pad = sum(np.sin(2 * np.pi * f * t + 0.9 * np.sin(2 * np.pi * 0.045 * i + t * 0.10)) for i, f in enumerate(pad_f))
pad = fft_filter(pad, 0.0015, 0.04) * env_points([(0, 0.5), (3, 0.85), (38.0, 0.85), (42.0, 1.0), (46.0, 0.8)])
music = pad * 0.085

# sparse mallet motif (D minor pentatonic)
def note(f, t0, dur, gain=0.1, bright=0.0):
    n0 = int(t0 * SR); m = int(dur * SR)
    if n0 >= N: return None
    m = min(m, N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = (np.sin(2 * np.pi * f * tt) + bright * 0.4 * np.sin(2 * np.pi * 2 * f * tt) +
           0.25 * np.sin(2 * np.pi * 3 * f * tt))
    e = adsr(m, 0.05, dur * 0.7) * np.exp(-tt * 1.1)
    return n0, sig * e * gain

notes_seq = [(0.6, 293.7), (2.5, 349.2), (4.4, 440.0), (5.4, 293.7), (7.3, 220.0),
             (9.3, 440.0), (12.1, 293.7), (14.2, 349.2), (16.0, 220.0), (18.2, 440.0),
             (20.2, 293.7), (22.6, 349.2), (24.7, 220.0), (26.4, 440.0), (28.9, 293.7),
             (31.0, 349.2), (33.3, 220.0), (35.0, 440.0), (36.3, 293.7), (38.6, 349.2),
             (40.6, 440.0), (42.4, 587.3)]
for t0, f in notes_seq:
    r = note(f, t0, 2.4, gain=0.05, bright=0.3)
    if r:
        n0, sig = r
        music[n0:n0 + len(sig)] += sig
music_l = fft_filter(music, 0.001, 0.12)

# ---------- underwater ambience: deep rumble + current + bubbles ----------
audio = np.zeros((N, 2), np.float32)
rumble = fft_filter(rng.normal(0, 1, N).astype(np.float32), 0.0008, 0.012)
audio[:, 0] += rumble * 0.05
audio[:, 1] += np.roll(rumble, 900) * 0.05
current = fft_filter(rng.normal(0, 1, N).astype(np.float32), 0.02, 0.18)
lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t)
audio[:, 0] += current * lfo * 0.028
audio[:, 1] += np.roll(current, 700) * (0.9 - 0.5 * lfo) * 0.028

def bubble(t0, f0=420.0, dur=0.16, gain=0.05):
    n0 = int(t0 * SR); m = min(int(dur * SR), N - n0)
    if m <= 0: return
    tt = np.arange(m, dtype=np.float32) / SR
    f = f0 * (1 + 1.6 * tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = np.sin(ph) * adsr(m, 0.005, 0.10)
    p = rng.random()
    audio[n0:n0 + m, 0] += sig * gain * p
    audio[n0:n0 + m, 1] += sig * gain * (1.2 - p)

for t0 in [1.2, 3.1, 6.9, 10.6, 14.8, 18.9, 25.3, 29.9, 34.1, 38.2, 41.0, 43.2]:
    bubble(t0, f0=300 + rng.random() * 300)
for t0 in [21.4, 26.9, 31.6, 37.0, 42.5]:
    bubble(t0, f0=500 + rng.random() * 300, gain=0.035)

# ---------- whooshes on cuts ----------
def whoosh(t0, dur=0.6, pan=0.0, gain=0.4):
    n0 = int(t0 * SR)
    m = min(int(dur * SR), N - n0)
    if m <= 0: return
    e = adsr(m, 0.14, 0.42) ** 1.3
    x = rng.normal(0, 1, m).astype(np.float32)
    tt = np.linspace(0, 1, m, dtype=np.float32)
    lo = fft_filter(x, 0.006, 0.07)
    hi = fft_filter(x, 0.07, 0.38)
    sig = lo * (1 - tt) + hi * tt
    l, r = 1 - max(0, pan), 1 - max(0, -pan)
    audio[n0:n0 + m, 0] += sig * e * gain * l
    audio[n0:n0 + m, 1] += sig * e * gain * r

cuts = [2.00, 5.10, 6.85, 9.60, 11.90, 19.95, 24.50, 28.80, 32.45, 35.95, 40.40]
for k, c in enumerate(cuts):
    whoosh(c - 0.14, pan=(-1) ** k * 0.4, gain=0.40)

# ---------- impacts on reveals ----------
def impact(t0, gain=0.7, freq=48.0):
    n0 = int(t0 * SR); m = min(int(0.7 * SR), N - n0)
    tt = np.arange(m, dtype=np.float32) / SR
    e = np.exp(-tt * 7)
    sig = np.sin(2 * np.pi * freq * tt * (1 - 0.22 * tt)) * e
    sig += fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.02, 0.22) * e * 0.3
    audio[n0:n0 + m, 0] += sig * gain
    audio[n0:n0 + m, 1] += sig * gain

for t0, g in [(0.15, 0.5), (5.3, 0.7), (7.3, 0.55), (12.05, 0.5), (16.0, 0.55),
              (20.15, 0.6), (23.3, 0.8), (24.7, 0.65), (28.8, 0.6), (33.0, 0.5),
              (36.2, 0.75), (40.6, 0.55)]:
    impact(t0, gain=g)

# ---------- riser before the pore opens (19.5 -> 23.3) ----------
n0, n1 = int(19.6 * SR), int(23.3 * SR)
m = n1 - n0
tt = np.arange(m, dtype=np.float32) / SR
fr = 180 + 720 * (tt / (m / SR)) ** 2
ph = 2 * np.pi * np.cumsum(fr) / SR
riser = np.sin(ph) * (tt / (m / SR)) ** 2.2 * 0.14
riser += fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.02, 0.3) * (tt / (m / SR)) ** 2 * 0.10
audio[n0:n1, 0] += riser
audio[n1 - m:n1, 1] += np.roll(riser, 200)

# ---------- pore open / close ----------
def pore_snd(t0, dur=0.5, up=True, gain=0.5):
    n0 = int(t0 * SR); m = min(int(dur * SR), N - n0)
    if m <= 0: return
    tt = np.arange(m, dtype=np.float32) / SR
    if up:
        fr = 320 + 500 * (tt / dur)
    else:
        fr = 800 - 520 * (tt / dur)
    ph = 2 * np.pi * np.cumsum(fr) / SR
    sig = np.sin(ph) * adsr(m, 0.01, 0.35) * 0.4
    sig += fft_filter(rng.normal(0, 1, m).astype(np.float32), 0.03, 0.25) * adsr(m, 0.01, 0.30) * 0.5
    audio[n0:n0 + m, 0] += sig * gain
    audio[n0:n0 + m, 1] += np.roll(sig, 150) * gain

pore_snd(23.15, up=True, gain=0.55)
pore_snd(26.95, up=False, gain=0.45)

# ---------- clock ticks (P7) ----------
for t0 in np.arange(29.2, 32.3, 0.5):
    n0 = int(t0 * SR); m = int(0.06 * SR)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * 1150 * tt) * np.exp(-tt * 70)
    audio[n0:n0 + m, 0] += sig * 0.10
    audio[n0:n0 + m, 1] += sig * 0.10
for t0 in np.arange(33.3, 35.7, 0.5):
    n0 = int(t0 * SR); m = int(0.06 * SR)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * 900 * tt) * np.exp(-tt * 70)
    audio[n0:n0 + m, 0] += sig * 0.10
    audio[n0:n0 + m, 1] += sig * 0.10

# ---------- sonar ping on the name reveal ----------
n0 = int(7.45 * SR); m = int(0.8 * SR)
tt = np.arange(m, dtype=np.float32) / SR
ping = np.sin(2 * np.pi * 880 * tt) * np.exp(-tt * 5)
audio[n0:n0 + m, 0] += ping * 0.08
audio[n0:n0 + m, 1] += ping * 0.08

# ---------- shimmer blips ----------
for t0, f in [(2.1, 1400), (9.9, 1650), (17.6, 1500), (27.9, 1750), (37.5, 1600), (42.0, 1900)]:
    n0 = int(t0 * SR); m = int(0.35 * SR)
    tt = np.arange(m, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * f * tt + 2.5 * np.sin(2 * np.pi * 2.1 * f * tt)) * adsr(m, 0.02, 0.28)
    audio[n0:n0 + m, 0] += sig * 0.08
    audio[n0:n0 + m, 1] += sig * 0.10

# ---------- mix ----------
musicst = np.stack([music_l * duck, np.roll(music_l, 400) * duck], 1)
vst = np.stack([voice, voice], 1)
mix = vst * 1.0 + musicst + audio * duck[:, None]
mix = np.tanh(mix * 1.12) * 0.92
mix /= max(1e-6, np.abs(mix).max()) / 0.94
fi = int(0.12 * SR); fo = int(0.9 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]
mix[-fo:] *= np.linspace(1, 0, fo)[:, None]

pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
w = wave.open("audio/mix.wav", "wb")
w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
w.writeframes(pcm.tobytes())
w.close()
print("mix.wav:", mix.shape, "peak", round(float(np.abs(mix).max()), 3))
