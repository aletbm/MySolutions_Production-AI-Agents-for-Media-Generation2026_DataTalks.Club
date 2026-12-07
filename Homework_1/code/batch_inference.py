from __future__ import annotations

import csv
import gc
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field, computed_field
from rich.console import Console

from common import load_pipeline
from models import KOKORO, SANA, WAN_I2V

import random

import json
from dataclasses import dataclass

import numpy as np

if TYPE_CHECKING:
    from diffusers import SanaPipeline, WanImageToVideoPipeline
    from kokoro import KPipeline

ASSETS = Path(__file__).resolve().parent.parent / "assets"  # data and media of this module
PROJECTS_CSV = ASSETS / "projects.csv"
FONTS = ASSETS / "fonts"
TRACKS = ASSETS / "tracks"
DEFAULT_TRACK = TRACKS / "future.mp3"

CARD_SIZE = (1080, 1350)
SLOT = (48, 48, 984, 568)
MUSIC_VOLUME = 0.28  # the music sits under the voice
MOTION_RULES = ("No people, no faces, no text, no letters, no watermarks.")

BG, ACCENT, INK, MUTED = "#070b16", "#22d3ee", "#e6f1ff", "#9db4d0"
MAX_TEXT_W = 940

VOICE_POOL = ["af_heart", "af_bella", "af_aoede", "af_kore", "af_sarah",
              "am_fenrir", "am_michael", "am_puck"]
VOICE_SEED = 7

FONT_TITLE = FONTS / "CalSans-Regular.ttf"
FONT_TOPIC = FONTS / "SmoochSans-SemiBold.ttf"
FONT_BODY = FONTS / "SmoochSans-Regular.ttf"

# Job logs aren't a terminal: soft_wrap keeps each log line on one line.
console = Console(soft_wrap=True, markup=False)


def log(message: str) -> None:
    """Print one timestamped line; in a Job it shows up in `nebius ai job logs`."""
    console.print(f"{time.strftime('%H:%M:%S')} {message}")


# --- records ------------------------------------------------------------------------------------


class Step(StrEnum):
    """The pipeline's steps, in the order run() does them."""

    TEXT = "text"
    ILLUSTRATION = "illustration"
    CARD = "card"
    CLIP = "clip"
    NARRATION = "narration"
    MIX = "mix"


Mood = Literal["calm", "playful", "adventurous", "dreamy", "warm", "magical", "cozy", "future", "ambient"]


class ProjectProfile(BaseModel):
    """One row of projects.csv. The title, narration, description and image prompt are already written."""

    id: str
    title: str = Field(min_length=1)
    audience: str
    topic: str
    description: str = Field(min_length=1)
    narration: str = Field(min_length=1)
    image_prompt: str = Field(min_length=1)
    mood: str
    music_prompt: str = Field(min_length=1)
    motion: str = Field(min_length=1)
    url: str = Field(min_length=1)

class CardText(BaseModel):
    """Everything the later steps need for one project; saved as cards/<id>/card.json."""

    project: ProjectProfile
    palette: Palette
    title: str = Field(min_length=1)
    audience: str
    topic: str
    description: str = Field(min_length=1)
    narration: str = Field(min_length=1)
    image_prompt: str = Field(min_length=1)
    mood: str
    music_prompt: str = Field(min_length=1)
    motion: str = Field(min_length=1)

class Palette(BaseModel):
    """Colors of one card, chosen in step 1 and saved in card.json."""

    name: str
    bg: str
    accent: str
    ink: str
    muted: str
    image_colors: str  # how the illustration prompt describes the colors

PALETTES = [
    Palette(name="cyan", bg="#070b16", accent="#22d3ee", ink="#e6f1ff", muted="#9db4d0",
            image_colors="glowing neon cyan and violet accents on a deep dark navy background"),
    Palette(name="magenta", bg="#12071a", accent="#e879f9", ink="#fbeaff", muted="#c4a1d1",
            image_colors="glowing neon magenta and pink accents on a deep dark purple background"),
    Palette(name="emerald", bg="#06140e", accent="#34d399", ink="#e6fff3", muted="#9fc9b5",
            image_colors="glowing emerald green and lime accents on a deep dark forest green background"),
    Palette(name="amber", bg="#160a06", accent="#fb923c", ink="#fff1e6", muted="#d1ab94",
            image_colors="glowing orange and amber accents on a deep dark brown-black background"),
    Palette(name="crimson", bg="#14060a", accent="#f43f5e", ink="#ffe9ee", muted="#d19aa6",
            image_colors="glowing red and rose accents on a deep dark maroon background"),
    Palette(name="indigo", bg="#080a1f", accent="#818cf8", ink="#eceeff", muted="#a5abd6",
            image_colors="glowing electric indigo and blue accents on a deep dark indigo background"),
    Palette(name="gold", bg="#14110a", accent="#facc15", ink="#fffbe6", muted="#cfc79a",
            image_colors="glowing golden yellow accents on a deep dark charcoal background"),
    Palette(name="teal", bg="#04141a", accent="#2dd4bf", ink="#e6fffb", muted="#9ccbc4",
            image_colors="glowing teal and turquoise accents on a deep dark petrol blue background"),
]
PALETTE_SEED = 11


class StepMetrics(BaseModel):
    """Timings for one pipeline step across the batch."""

    load_s: float | None = None
    latency_s: dict[str, float] = Field(default_factory=dict)

    @computed_field
    @property
    def median_s(self) -> float | None:
        return round(statistics.median(self.latency_s.values()), 3) if self.latency_s else None

    @computed_field
    @property
    def total_s(self) -> float:
        return round((self.load_s or 0.0) + sum(self.latency_s.values()), 3)


class Billing(StrEnum):
    """How the Job is billed. The worker cannot see this; the Job command passes it."""

    REGULAR = "regular"
    PREEMPTIBLE = "preemptible"


class RunMetrics(BaseModel):
    """Whole-run timings written to <out>/metrics_batch.json.

    gpu is the CUDA device name. region, platform, preset and billing are the Job's
    choices, passed in on the command line: a Job does not return them to the container,
    and it does not return the hourly price.
    """

    n: int
    projects_csv: str
    gpu: str | None = None
    region: str | None = None
    platform: str | None = None
    preset: str | None = None
    billing: Billing | None = None
    started_at: str
    finished_at: str
    runtime_s: float
    steps: dict[Step, StepMetrics]


def load_projects(n: int, path: Path = PROJECTS_CSV) -> list[ProjectProfile]:
    """The first n project profiles from the CSV."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [ProjectProfile.model_validate(row) for row in rows[:n]]


def read_card(folder: Path) -> CardText:
    """The card text that step 1 saved in a project's folder."""
    return CardText.model_validate_json((folder / "card.json").read_text())


# --- 1. text -----------------------------------------


def write_text(project: ProjectProfile, palette: Palette) -> CardText:
    """Copy the wish, narration and illustration prompt from the project's row into card.json."""
    return CardText(
        project=project,
        palette=palette,
        title=project.title.strip(),
        audience=project.audience,
        topic=project.topic,
        description=project.description.strip(),
        narration=project.narration.strip(),
        image_prompt=project.image_prompt.strip(),
        mood=project.mood,
        music_prompt=project.music_prompt.strip(),
        motion=project.motion.strip()
    )


# --- 2. illustration: Sana ----------------------------------------------------------------------


def load_image_model() -> SanaPipeline:
    """Sana on the GPU, pinned to one Hub commit (models.SANA)."""
    return load_pipeline(SANA)


def draw_illustration(pipe: SanaPipeline, prompt: str) -> Image.Image:
    """One illustration with the lesson's Sana settings and seed."""
    import torch  # GPU-only package: imported where it's needed

    generator = torch.Generator(device="cuda").manual_seed(SANA.seed)
    return pipe(prompt=prompt, **SANA.params, generator=generator).images[0]


# --- 3. card: Pillow, no GPU --------------------------------------------------------------------


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont,
              max_width: int) -> list[str]:
    """Split text into lines that fit max_width pixels."""
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines

def pick_palettes(n: int, seed: int = PALETTE_SEED) -> list[Palette]:
    """One palette per project: random but reproducible, no repeats until the pool runs out."""
    rng = random.Random(seed)
    palettes: list[Palette] = []
    while len(palettes) < n:
        palettes += rng.sample(PALETTES, len(PALETTES))
    return palettes[:n]


def image_style(palette: Palette) -> str:
    return (
        f"futuristic holographic illustration, {palette.image_colors} with a faint grid, "
        "soft bloom lighting, wide cinematic composition with the subject centered and "
        "empty space above and below, no text, no letters, no people"
    )

def make_qr(url: str, palette: Palette, target: int = 200) -> Image.Image:
    """A QR as a light plate with dark modules, the quiet zone included."""
    import qrcode
    from qrcode.constants import ERROR_CORRECT_M

    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_M, border=0)
    qr.add_data(url)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    box = max(1, target // len(matrix))          # whole pixels per module: crisp edges
    pad = 4 * box                                # the 4-module quiet zone the spec asks for
    side = box * len(matrix)
    plate = Image.new("RGB", (side + 2 * pad, side + 2 * pad), palette.ink)
    draw = ImageDraw.Draw(plate)
    for r, row in enumerate(matrix):
        for c, filled in enumerate(row):
            if filled:
                x, y = pad + c * box, pad + r * box
                draw.rectangle((x, y, x + box - 1, y + box - 1), fill=palette.bg)
    return plate

def blend(fg: str, bg: str, amount: float) -> str:
    """fg at `amount` strength over bg, as a hex color."""
    return "#" + "".join(
        f"{round(int(fg[i:i + 2], 16) * amount + int(bg[i:i + 2], 16) * (1 - amount)):02x}"
        for i in (1, 3, 5)
    )

def render_card(illustration: Image.Image, card: CardText) -> Image.Image:
    """A 1080x1350 card: the illustration on top, then the topic, the project title, its description and the QR code."""
    x, y, width, height = SLOT
    cx = CARD_SIZE[0] // 2
    p = card.palette
    image = Image.new("RGB", CARD_SIZE, p.bg)
    image.paste(ImageOps.fit(illustration.convert("RGB"), (width, height)), (x, y))
    draw = ImageDraw.Draw(image)
    track = blend(p.accent, p.bg, 0.35)          # the dim ring the light runs on
    draw.rectangle((x - 2, y - 2, x + width + 1, y + height + 1), outline=track, width=2)

    topic_font = ImageFont.truetype(str(FONT_TOPIC), 28)
    body_font = ImageFont.truetype(str(FONT_BODY), 34)
    cursor = y + height + 44

    # Title: shrink the font until it fits in at most 2 lines.
    for size in (64, 56, 48):
        title_font = ImageFont.truetype(str(FONT_TITLE), size)
        title_lines = wrap_text(draw, card.title, title_font, MAX_TEXT_W)
        if len(title_lines) <= 2:
            break

    cursor = y + height + 40  # first free pixel below the illustration

    # Topic label
    draw.text((cx, cursor), card.topic.upper(), font=topic_font, fill=p.accent, anchor="ma")
    cursor += 28 + 24

    # Title
    title_text = "\n".join(title_lines)
    draw.multiline_text((cx, cursor), title_text, font=title_font, fill=p.ink,
                        anchor="ma", align="center", spacing=8)
    bottom = draw.multiline_textbbox((cx, cursor), title_text, font=title_font,
                                     anchor="ma", spacing=8)[3]
    cursor = bottom + 28

    # Short accent line
    line_y = cursor
    draw.line((cx - 60, cursor, cx + 60, cursor), fill=p.accent, width=4)
    cursor += 28

    # Description
    description = "\n".join(wrap_text(draw, card.description, body_font, MAX_TEXT_W))
    draw.multiline_text((cx, cursor), description, font=body_font, fill=p.muted,
                        anchor="ma", align="center", spacing=12)
    desc_bottom = draw.multiline_textbbox((cx, cursor), description, font=body_font,
                                          anchor="ma", spacing=12)[3]

    # QR, centered in the space left below the description
    qr = make_qr(card.project.url, p)
    label_gap, label_h, margin = 14, 34, 28
    block_h = qr.height + label_gap + label_h
    top = CARD_SIZE[1] - margin - block_h 
    if top < desc_bottom + 24:
        log(f"warning: tight space for the QR on card {card.project.id}")
    image.paste(qr, (cx - qr.width // 2, top))
    draw.text((cx, top + qr.height + label_gap), "SCAN TO SEE THE PROJECT",
              font=topic_font, fill=p.accent, anchor="ma")
    return image, line_y


@contextmanager
def staged(out: Path) -> Iterator[Path]:
    """Write to local disk first, then copy once to `out` (bucket mounts reject random-write seeks)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / out.name
        yield path
        shutil.copyfile(path, out)

# --- glow: animated border and divider (CPU, numpy) ---------------------------------------------

GLOW_PERIOD_S = 4.0   # one lap of the border = one loop of the animation
GLOW_MARGIN = 24      # px kept around the illustration slot for the glow
LINE_HALF_W = 60      # half the length of the divider line, as drawn in render_card
LINE_SWEEPS = 2       # light passes along the divider per loop


@dataclass
class Glow:
    """One loop of the glow: a strip of the card, and for each frame the pixels it touches."""

    x: int
    y: int
    width: int
    height: int
    rows: np.ndarray            # y of every touched pixel, inside the strip
    cols: np.ndarray            # x of every touched pixel, inside the strip
    frames: list[np.ndarray]    # per frame, (n_pixels, 4) uint8 RGBA


def _hex_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def make_glow(palette: Palette, line_y: int, cx: int, fps: int) -> Glow:
    """A light that runs around the illustration's border and sweeps along the divider line."""
    n = int(GLOW_PERIOD_S * fps)
    sx, sy = SLOT[0] - GLOW_MARGIN, SLOT[1] - GLOW_MARGIN
    sw = SLOT[2] + 2 * GLOW_MARGIN
    sh = line_y + 2 + GLOW_MARGIN - sy
    accent, ink = _hex_rgb(palette.accent), _hex_rgb(palette.ink)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)

    # --- border: a rectangle 2 px outside the slot, where render_card draws its outline
    left, top = GLOW_MARGIN - 2, GLOW_MARGIN - 2
    w, h = SLOT[2] + 4, SLOT[3] + 4
    right, bottom = left + w, top + h
    qx = np.abs(xx - (left + w / 2)) - w / 2
    qy = np.abs(yy - (top + h / 2)) - h / 2
    dist = np.abs(np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0))
    b_rows, b_cols = np.nonzero(dist < GLOW_MARGIN - 2)
    bx, by = b_cols.astype(np.float32), b_rows.astype(np.float32)
    bd = dist[b_rows, b_cols]
    # position along the perimeter, clockwise from the top-left corner, so the light runs at a
    # constant speed: the nearest side decides how to measure it
    side = np.argmin(np.stack([np.abs(by - top), np.abs(bx - right),
                               np.abs(by - bottom), np.abs(bx - left)]), axis=0)
    s = np.select(
        [side == 0, side == 1, side == 2, side == 3],
        [np.clip(bx - left, 0, w),
         w + np.clip(by - top, 0, h),
         w + h + np.clip(right - bx, 0, w),
         2 * w + h + np.clip(bottom - by, 0, h)],
    )
    perimeter = 2 * (w + h)
    trail = 0.14 * perimeter
    radial = np.maximum(np.clip(1 - bd / 3.0, 0, 1), 0.5 * np.exp(-bd / 7.0))

    # --- divider: the pixels of a small rectangle around the line
    l_rows, l_cols = np.mgrid[line_y - sy - 10:line_y - sy + 12,
                              cx - LINE_HALF_W - sx:cx + LINE_HALF_W - sx + 1]
    l_rows, l_cols = l_rows.ravel(), l_cols.ravel()
    lx = (l_cols + sx - (cx - LINE_HALF_W)).astype(np.float32)           # 0..120 along the line
    lv = np.exp(-np.abs(l_rows + sy - (line_y - 0.5)) / 3.5)               # fades off the line

    rows = np.concatenate([b_rows, l_rows])
    cols = np.concatenate([b_cols, l_cols])
    frames = []
    for k in range(n):
        # border: bright head, fading trail behind it
        delta = (k / n * perimeter - s) % perimeter
        front = np.clip((perimeter - delta) / 40.0, 0, 1)
        lit = np.exp(-delta / trail) * front
        a_b = lit * radial
        mix_b = (lit ** 3 * radial)[:, None]                               # the head goes whiter
        rgb_b = accent + (ink - accent) * mix_b
        # divider: a soft spot that crosses it LINE_SWEEPS times per loop
        phase = (k * LINE_SWEEPS / n) % 1.0
        pos = -25 + (2 * LINE_HALF_W + 50) * phase
        a_l = np.exp(-(((lx - pos) / 16.0) ** 2)) * lv
        rgb_l = accent + (ink - accent) * (a_l ** 2)[:, None]
        alpha = np.concatenate([a_b, a_l])
        rgb = np.concatenate([rgb_b, rgb_l])
        frames.append(np.concatenate([rgb, alpha[:, None] * 255], axis=1).clip(0, 255).astype(np.uint8))
    return Glow(sx, sy, sw, sh, rows, cols, frames)

# --- 4. clip: Wan2.2 image-to-video -------------------------------------------------------------


def load_video_model() -> WanImageToVideoPipeline:
    """Wan2.2 image-to-video (models.WAN_I2V) on the GPU. The first call downloads the weights."""
    import torch  # GPU-only packages: imported where they're needed
    from diffusers import WanImageToVideoPipeline

    pipe = WanImageToVideoPipeline.from_pretrained(WAN_I2V.model, torch_dtype=torch.bfloat16)
    return pipe.to("cuda")


def animate(pipe: WanImageToVideoPipeline, illustration: Path, motion: str, out: Path) -> None:
    """Animate the illustration and save a silent MP4."""
    import torch  # GPU-only packages: imported where they're needed
    from diffusers.utils import export_to_video

    with Image.open(illustration) as still:
        first_frame = ImageOps.fit(still.convert("RGB"), WAN_I2V.size)
    generator = torch.Generator(device="cuda").manual_seed(WAN_I2V.seed)
    prompt = f"{motion} {MOTION_RULES}"
    frames = pipe(image=first_frame, prompt=prompt, **WAN_I2V.params, generator=generator).frames[0]
    frames = list(frames) + list(frames)[::-1]
    with staged(out) as tmp:
        export_to_video(frames, str(tmp), fps=WAN_I2V.fps)  # fps must be explicit: the default is 10


# --- 5. narration: Kokoro text-to-speech ---------------------------------------------------------

def pick_voices(n: int, seed: int = VOICE_SEED) -> list[str]:
    """One voice per project: random but reproducible, no repeats until the pool runs out."""
    rng = random.Random(seed)
    voices: list[str] = []
    while len(voices) < n:
        voices += rng.sample(VOICE_POOL, len(VOICE_POOL))
    return voices[:n]

def load_voice() -> KPipeline:
    """Kokoro text-to-speech for American English (models.KOKORO)."""
    from kokoro import KPipeline  # installed in the worker image and the DevLab, not on a laptop

    return KPipeline(lang_code=KOKORO.lang_code, repo_id=KOKORO.model)


TARGET_S = 30.0  # duración exacta de la narración y del video


def speak(voice: KPipeline, text: str, out: Path, target_s: float = TARGET_S, voice_name: str = KOKORO.voice) -> float:
    """Say the text and save a mono WAV of exactly target_s seconds."""
    import numpy as np

    def synth(speed: float):
        return np.concatenate(
            [np.asarray(c) for _, _, c in voice(text, voice=voice_name, speed=speed)]
        )

    target_n = int(target_s * KOKORO.sample_rate)
    audio = synth(1.0)
    natural_s = len(audio) / KOKORO.sample_rate        # <-- nueva
    ratio = len(audio) / target_n                    # >1: dura de más, <1: dura de menos
    speed = min(max(ratio, 0.85), 1.15)              # no sonar raro: máx. ±15 %
    log(f"narration natural {natural_s:.1f} s -> speed {speed:.2f} voice: {voice_name}")
    if abs(speed - 1.0) > 0.02:
        audio = synth(speed)                         # segunda pasada, es rápida
    if len(audio) > target_n:
        log(f"warning: narration longer than {target_s:.0f} s, trimming")
        audio = audio[:target_n]
    audio = np.pad(audio, (0, target_n - len(audio)))  # silencio al final hasta 30 s exactos

    with staged(out) as tmp, wave.open(str(tmp), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(KOKORO.sample_rate)
        f.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return target_s


# --- 6. mix: ffmpeg, no GPU ---------------------------------------------------------------------


def pick_music(mood: str) -> Path:
    """assets/<mood>.mp3 if you add one; otherwise the bundled jingle."""
    track = TRACKS / f"{mood}.mp3"
    return track if track.is_file() else DEFAULT_TRACK


def card_seconds(narration: Path) -> float:
    """How long the card plays: the clip's length, or the narration plus half a second if longer."""
    with wave.open(str(narration)) as f:
        narration_s = f.getnframes() / f.getframerate()
    return max(WAN_I2V.duration_s, narration_s)


def mix(card: Path, clip: Path, narration: Path, music: Path, out: Path, seconds: float,
        glow: Glow) -> None:
    """The card with the clip in its slot, the animated glow on top, the narration and quiet music."""
    import imageio_ffmpeg  # its own ffmpeg binary, the one export_to_video uses

    x, y, width, height = SLOT
    fps = WAN_I2V.fps
    fade_out_start = max(seconds - 2, 0)
    graph = (
        f"[1:v]scale={width}:{height}[c];[0:v][c]overlay={x}:{y}[v0];"
        f"[v0][4:v]overlay={glow.x}:{glow.y}[v];"
        f"[3:a]volume={MUSIC_VOLUME},afade=t=in:d=1,"
        f"afade=t=out:st={fade_out_start:.2f}:d=2[m];"
        f"[2:a][m]amix=inputs=2:duration=longest:normalize=0[a]"
    )
    with staged(out) as tmp:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(fps), "-i", str(card),  # the still card
            "-stream_loop", "-1", "-i", str(clip),
            "-i", str(narration),
            "-stream_loop", "-1", "-i", str(music),
            # the glow arrives as raw RGBA frames on stdin
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{glow.width}x{glow.height}",
            "-framerate", str(fps), "-i", "pipe:0",
            "-filter_complex", graph,
            "-map", "[v]", "-map", "[a]", "-t", f"{seconds:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-ar", "48000", "-b:a", "192k", "-movflags", "+faststart", str(tmp),
        ]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        buffer = np.zeros((glow.height, glow.width, 4), dtype=np.uint8)
        try:
            for i in range(int(seconds * fps) + 2):
                buffer[glow.rows, glow.cols] = glow.frames[i % len(glow.frames)]
                proc.stdin.write(buffer.data)
        except BrokenPipeError:
            pass                                   # ffmpeg stopped reading: it has what it needs
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            if proc.wait() != 0:
                raise subprocess.CalledProcessError(proc.returncode, command)


# --- the batch run ------------------------------------------------------------------------------


def free_gpu() -> None:
    """Release the memory of a model you've deleted, before the next model loads."""
    import torch  # GPU-only package: imported where it's needed

    gc.collect()
    torch.cuda.empty_cache()


def gpu_name() -> str | None:
    """The CUDA device name when a GPU is present, otherwise None."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def load_model(step: Step, loader: Callable[[], Any], stats: StepMetrics) -> Any:
    """Load a step's model once, record load_s, and log how long it took."""
    start = time.perf_counter()
    model = loader()
    elapsed = time.perf_counter() - start
    stats.load_s = round(elapsed, 3)
    log(f"{step} model loaded in {elapsed:.1f} s")
    return model


@contextmanager
def progress(step: Step, i: int, total: int, kid_id: str, stats: StepMetrics) -> Iterator[None]:
    """Record the step's latency for this kid and log one line for `nebius ai job logs`."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    stats.latency_s[kid_id] = round(elapsed, 3)
    log(f"{step} {i}/{total} {kid_id} {elapsed:.1f} s")


def run(
    n: int = 10,
    out: Path = Path("runs/santa"),
    steps: Sequence[Step] = tuple(Step),
    projects_csv: Path = PROJECTS_CSV,
    region: str | None = None,
    platform: str | None = None,
    preset: str | None = None,
    billing: Billing | None = None,
) -> Path:
    """Make cards for the first n kids in kids_csv, one step at a time.

    Writes <out>/metrics_batch.json and returns the folder that holds cards/<id>/.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    run_start = time.perf_counter()
    out = Path(out)
    projects = load_projects(n, projects_csv)
    cards = out / "cards"
    folders = [cards / project.id for project in projects]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    steps_metrics: dict[Step, StepMetrics] = {Step(s): StepMetrics() for s in steps}
    log(f"{len(projects)} projects from {projects_csv}, steps: {', '.join(steps)}, out: {cards}")

    if Step.TEXT in steps:
        stats = steps_metrics[Step.TEXT]
        palettes = pick_palettes(len(projects))
        for i, (project, folder, palette) in enumerate(zip(projects, folders, palettes), 1):
            with progress(Step.TEXT, i, len(projects), project.id, stats):
                card = write_text(project, palette)
                (folder / "card.json").write_text(card.model_dump_json(indent=2))

    if Step.ILLUSTRATION in steps:
        stats = steps_metrics[Step.ILLUSTRATION]
        pipe = load_model(Step.ILLUSTRATION, load_image_model, stats)
        for i, folder in enumerate(folders, 1):
            with progress(Step.ILLUSTRATION, i, len(folders), folder.name, stats):
                card = read_card(folder)
                prompt = f"{card.image_prompt}, {image_style(card.palette)}"
                illustration = draw_illustration(pipe, prompt)
                illustration.save(folder / "illustration.png")
        del pipe
        free_gpu()

    if Step.CARD in steps:
        stats = steps_metrics[Step.CARD]
        for i, folder in enumerate(folders, 1):
            with progress(Step.CARD, i, len(folders), folder.name, stats):
                with Image.open(folder / "illustration.png") as illustration:
                    image, line_y = render_card(illustration, read_card(folder))
                image.save(folder / "card.png")
                (folder / "layout.json").write_text(json.dumps({"line_y": line_y}))

    if Step.CLIP in steps:
        stats = steps_metrics[Step.CLIP]
        pipe = load_model(Step.CLIP, load_video_model, stats)
        for i, folder in enumerate(folders, 1):
            with progress(Step.CLIP, i, len(folders), folder.name, stats):
                animate(pipe, folder / "illustration.png", read_card(folder).motion, folder / "clip.mp4")
        del pipe
        free_gpu()

    if Step.NARRATION in steps:
        stats = steps_metrics[Step.NARRATION]
        voices = pick_voices(len(folders))
        voice = load_model(Step.NARRATION, load_voice, stats)
        for i, (folder, voice_name) in enumerate(zip(folders, voices), 1):
            with progress(Step.NARRATION, i, len(folders), folder.name, stats):
                speak(voice, read_card(folder).narration, folder / "narration.wav", TARGET_S, voice_name)
        del voice
        free_gpu()

    if Step.MIX in steps:
        stats = steps_metrics[Step.MIX]
        for i, folder in enumerate(folders, 1):
            with progress(Step.MIX, i, len(folders), folder.name, stats):
                card = read_card(folder)
                narration = folder / "narration.wav"
                line_y = json.loads((folder / "layout.json").read_text())["line_y"]
                glow = make_glow(card.palette, line_y, CARD_SIZE[0] // 2, WAN_I2V.fps)
                mix(folder / "card.png", folder / "clip.mp4", narration, pick_music(card.mood),
                    folder / "card.mp4", card_seconds(narration), glow)

    metrics = RunMetrics(
        n=len(projects),
        projects_csv=str(projects_csv),
        gpu=gpu_name(),
        region=region,
        platform=platform,
        preset=preset,
        billing=billing,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(),
        runtime_s=round(time.perf_counter() - run_start, 3),
        steps=steps_metrics,
    )
    metrics_path = out / "metrics_batch.json"
    metrics_path.write_text(metrics.model_dump_json(indent=2) + "\n")
    log(f"finished: {cards} (metrics: {metrics_path})")
    return cards


# --- command line -------------------------------------------------------------------------------

app = typer.Typer(add_completion=False)


@app.command()
def main(
    project: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False,
            help="The projects' features (CSV). In a Job, a path on the bucket mount.",
        ),
    ] = PROJECTS_CSV,
    n: Annotated[int, typer.Option(min=1, max=200, help="How many projects from the CSV.")] = 10,
    out: Annotated[
        Path, typer.Option(help="Output folder. In a Job, a path on the bucket mount.")
    ] = Path("runs/santa"),
    step: Annotated[
        list[Step] | None,
        typer.Option(help="Run only these steps (repeat the option). Default: all six."),
    ] = None,
    region: Annotated[
        str | None,
        typer.Option(help="Region of the project, e.g. eu-north1. The Job does not tell the worker."),
    ] = None,
    platform: Annotated[
        str | None,
        typer.Option(help="GPU type, the Job's --platform, e.g. gpu-h100-sxm."),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(help="The Job's --preset, e.g. 1gpu-16vcpu-200gb."),
    ] = None,
    billing: Annotated[
        Billing | None,
        typer.Option(help="regular or preemptible, matching the Job."),
    ] = None,
) -> None:
    """Make projects cards for the first N projects, one step at a time."""
    run(n, out, step or tuple(Step), project, region, platform, preset, billing)


if __name__ == "__main__":
    app()
