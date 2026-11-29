"""QC: duration, streams, black-frame check, key-frame extraction for visual review."""
import subprocess, sys
import numpy as np
from PIL import Image

FF = "/home/appuser/.local/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
VID = "out/blood_falls_1080x1920.mp4"

r = subprocess.run([FF, "-i", VID, "-f", "null", "-"], capture_output=True, text=True)
info = r.stderr
for line in info.splitlines():
    if "Duration" in line or "Stream" in line:
        print(line.strip())

# brightness scan: decode all frames at 1/8 scale, compute mean luminance
W, H = 135, 240
cmd = [FF, "-i", VID, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
raw = subprocess.run(cmd, capture_output=True).stdout
n = len(raw) // (W * H)
frames = np.frombuffer(raw[:n * W * H], dtype=np.uint8).reshape(n, H, W).astype(np.float32)
lum = frames.mean(axis=(1, 2)) / 255.0
print(f"\nframes decoded: {n}  ({n/30:.2f}s)")
print(f"luminance: min={lum.min():.4f} @ {lum.argmin()/30:.2f}s   max={lum.max():.4f} @ {lum.argmax()/30:.2f}s")
print(f"first 15 frames mean: {np.round(lum[:15], 3)}")
print(f"last  15 frames mean: {np.round(lum[-15:], 3)}")
dark = np.where(lum < 0.02)[0]
print("frames < 0.02 luminance:", len(dark), (dark[:20] / 30 if len(dark) else ""))
audio_ok = "Audio" in info
print("audio stream present:", audio_ok)

# extract review frames
for ts in [0.05, 0.5, 1.8, 3.0, 5.5, 9.0, 12.5, 14.8, 17.0, 19.5, 22.5, 24.5, 27.0, 30.5, 33.0, 34.8, 37.0, 39.0]:
    subprocess.run([FF, "-y", "-ss", str(ts), "-i", VID, "-frames:v", "1",
                    f"qc/f_{ts:04.1f}.jpg", "-loglevel", "error"], check=False)
print("review frames extracted")
