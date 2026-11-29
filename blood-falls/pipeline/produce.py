"""Full render: frames -> ffmpeg -> MP4 (H.264 + AAC)."""
import subprocess, sys, time
import numpy as np
import director as D

FF = "/home/appuser/.local/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
OUT = "out/blood_falls_1080x1920.mp4"
FRAMES = int(D.DUR * D.FPS)

cmd = [FF, "-y",
       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-",
       "-i", "audio/mix.wav",
       "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
       "-profile:v", "high", "-level", "4.1",
       "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
       "-shortest", "-movflags", "+faststart",
       OUT]

def main():
    import os
    os.makedirs("out", exist_ok=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    for i in range(FRAMES):
        fr = D.render_frame(i)
        p.stdin.write(fr.tobytes())
        if i % 60 == 0:
            el = time.time() - t0
            eta = el / (i + 1) * (FRAMES - i - 1)
            print(f"frame {i}/{FRAMES}  elapsed {el:5.0f}s  eta {eta:4.0f}s", flush=True)
    p.stdin.close()
    p.wait()
    print("done rc=", p.returncode, "total", round(time.time() - t0), "s")

if __name__ == "__main__":
    main()
