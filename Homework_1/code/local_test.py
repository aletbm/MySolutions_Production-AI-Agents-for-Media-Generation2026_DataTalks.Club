import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from batch_inference import Step, load_projects, run

OUT, N = Path("runs/local"), 10
cards = OUT / "cards"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

run(N, OUT, steps=[Step.TEXT])  # crea las carpetas y card.json
for p in load_projects(N):
    folder = cards / p.id
    Image.new("RGB", (512, 512), "#9aa5b1").save(folder / "illustration.png")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "color=c=gray:s=832x480:d=5:r=16", "-pix_fmt", "yuv420p",
                    str(folder / "clip.mp4")], check=True)

run(N, OUT, steps=[Step.CARD, Step.NARRATION, Step.MIX])

for p in load_projects(N):
    folder = cards / p.id
    with wave.open(str(folder / "narration.wav")) as f:
        audio_s = f.getnframes() / f.getframerate()
    frames, video_s = imageio_ffmpeg.count_frames_and_secs(str(folder / "card.mp4"))
    print(f"{p.id} {p.title[:28]:<28} audio {audio_s:.3f} s  video {video_s:.2f} s ({frames} frames)")