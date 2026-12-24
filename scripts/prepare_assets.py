"""Generate starter synthetic WAV SFX/BGM assets and inspect available fonts."""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_RATE = 48000


def _write_stereo_wav(path: Path, mono_or_stereo: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 [-1, 1] waveform to 16-bit PCM stereo WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(mono_or_stereo, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=1)
    else:
        stereo = arr
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 0.98:
        stereo = stereo * (0.95 / peak)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _gen_whoosh(rng: np.random.Generator) -> np.ndarray:
    """Smooth airy transition whoosh (~0.45s)."""
    dur = 0.45
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    noise = rng.standard_normal(n).astype(np.float32)
    # Moving-average smoothing sweep approximates a soft bandpass whoosh
    low = np.convolve(noise, np.ones(45, dtype=np.float32) / 45.0, mode="same")
    mid = np.convolve(noise, np.ones(12, dtype=np.float32) / 12.0, mode="same")
    sweep = np.sin(np.pi * (t / dur))
    tone = (low * (1.0 - sweep) + mid * sweep) * 2.2
    sub = 0.16 * np.sin(2.0 * np.pi * (140.0 + 220.0 * sweep) * t)
    env = (np.sin(np.pi * (t / dur)) ** 1.6).astype(np.float32)
    return (tone + sub) * env * 0.85


def _gen_riser(rng: np.random.Generator) -> np.ndarray:
    """Upward tension riser (~1.2s)."""
    dur = 1.2
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    progress = t / dur
    freq = 120.0 * (6.0 ** progress)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    synth = 0.45 * np.sin(phase) + 0.2 * np.sin(phase * 1.5)
    noise = rng.standard_normal(n).astype(np.float32)
    filtered = np.convolve(noise, np.ones(20, dtype=np.float32) / 20.0, mode="same")
    env = (progress ** 2.1) * np.clip((dur - t) / 0.04, 0.0, 1.0)
    return (synth + filtered * 0.65) * env * 0.75


def _gen_pop() -> np.ndarray:
    """Punchy clean UI/fact highlight pop (~0.14s)."""
    dur = 0.14
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    freq = 860.0 * np.exp(-t * 18.0) + 170.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.clip(t / 0.005, 0.0, 1.0) * np.exp(-t * 28.0)
    return np.sin(phase) * env * 0.88


def _gen_boom() -> np.ndarray:
    """Deep cinematic sub-bass reveal boom (~0.95s)."""
    dur = 0.95
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    freq = 115.0 * np.exp(-t * 5.2) + 36.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    body = np.sin(phase) + 0.35 * np.sin(phase * 2.0)
    saturated = np.tanh(body * 1.4)
    env = np.clip(t / 0.008, 0.0, 1.0) * np.exp(-t * 3.4)
    return saturated * env * 0.88


def _gen_glitch(rng: np.random.Generator) -> np.ndarray:
    """Short digital stutter glitch (~0.24s)."""
    dur = 0.24
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    gate = ((np.floor(t * 50.0) % 2) == 0).astype(np.float32)
    carrier = np.sign(np.sin(2.0 * np.pi * (420.0 + 380.0 * np.sin(2.0 * np.pi * 24.0 * t)) * t))
    burst = rng.uniform(-0.4, 0.4, size=n).astype(np.float32)
    env = np.clip(t / 0.004, 0.0, 1.0) * np.clip((dur - t) / 0.02, 0.0, 1.0)
    return (0.4 * carrier * gate + 0.35 * burst * (1.0 - gate)) * env * 0.72


def _gen_podcast_bgm() -> np.ndarray:
    """Warm, seamless 16-second ambient podcast pad loop (48kHz stereo)."""
    dur = 16.0
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Subtle 4-bar chord progression (Am -> F -> C -> G) with gentle detuned stereo width
    chords = [
        (220.00, 261.63, 329.63),
        (174.61, 220.00, 261.63),
        (196.00, 261.63, 329.63),
        (196.00, 246.94, 293.66),
    ]
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    bar_len = n // len(chords)

    for idx, (f1, f2, f3) in enumerate(chords):
        start = idx * bar_len
        end = start + bar_len if idx < len(chords) - 1 else n
        bt = np.linspace(0.0, (end - start) / SAMPLE_RATE, end - start, endpoint=False)
        chord_env = np.sin(np.pi * np.clip(bt / ((end - start) / SAMPLE_RATE), 0.0, 1.0)) ** 0.45
        # Soft bass pulse (subtle movement so ducking is clearly perceptible)
        pulse = 0.78 + 0.22 * np.sin(2.0 * np.pi * 1.5 * bt)
        bass = 0.20 * np.sin(2.0 * np.pi * (f1 * 0.5) * bt) * pulse
        pad_l = (
            0.12 * np.sin(2.0 * np.pi * f1 * bt)
            + 0.10 * np.sin(2.0 * np.pi * (f2 * 0.998) * bt)
            + 0.08 * np.sin(2.0 * np.pi * (f3 * 1.001) * bt)
        )
        pad_r = (
            0.12 * np.sin(2.0 * np.pi * (f1 * 1.001) * bt)
            + 0.10 * np.sin(2.0 * np.pi * (f2 * 1.002) * bt)
            + 0.08 * np.sin(2.0 * np.pi * (f3 * 0.999) * bt)
        )
        left[start:end] = (bass + pad_l) * chord_env
        right[start:end] = (bass + pad_r) * chord_env

    # Gentle crossfade at loop seam
    fade_n = int(SAMPLE_RATE * 0.2)
    fade_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    left[:fade_n] *= fade_in
    right[:fade_n] *= fade_in
    left[-fade_n:] *= fade_in[::-1]
    right[-fade_n:] *= fade_in[::-1]

    return np.stack([left, right], axis=1) * 0.85


def find_bold_font(fonts_dir: Path) -> tuple[str, Path | None]:
    """Return (font_family_name, font_file_path_or_None) preferring assets/fonts/."""
    if fonts_dir.is_dir():
        custom = sorted(
            p
            for p in fonts_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".ttf", ".otf"}
        )
        if custom:
            return custom[0].stem.replace("-", " ").replace("_", " "), custom[0]

    candidates = [
        ("Arial", Path(r"C:\Windows\Fonts\arialbd.ttf")),
        ("Segoe UI", Path(r"C:\Windows\Fonts\segoeuib.ttf")),
        ("Impact", Path(r"C:\Windows\Fonts\impact.ttf")),
        ("DejaVu Sans", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (
            "Liberation Sans",
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ),
    ]
    for family, font_path in candidates:
        if font_path.is_file():
            return family, font_path
    return "Arial", None


def ensure_starter_assets(assets_dir: Path | None = None, overwrite: bool = False) -> dict[str, object]:
    """Create missing starter SFX/BGM WAV files and report font availability."""
    base = (assets_dir or (PROJECT_ROOT / "assets")).resolve()
    sfx_dir = base / "sfx"
    bgm_dir = base / "bgm"
    fonts_dir = base / "fonts"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    bgm_dir.mkdir(parents=True, exist_ok=True)
    for mood_folder in ("comedy", "energetic", "dramatic", "podcast"):
        (bgm_dir / mood_folder).mkdir(parents=True, exist_ok=True)
    fonts_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    sfx_builders = {
        "whoosh.wav": lambda: _gen_whoosh(rng),
        "riser.wav": lambda: _gen_riser(rng),
        "pop.wav": _gen_pop,
        "boom.wav": _gen_boom,
        "glitch.wav": lambda: _gen_glitch(rng),
    }

    created_sfx: list[str] = []
    existing_sfx: list[str] = []
    for filename, builder in sfx_builders.items():
        target = sfx_dir / filename
        if overwrite or not target.is_file() or target.stat().st_size == 0:
            _write_stereo_wav(target, builder())
            created_sfx.append(filename)
        else:
            existing_sfx.append(filename)

    bgm_target = bgm_dir / "podcast_default.wav"
    has_any_bgm = any(
        p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
        for p in bgm_dir.rglob("*")
    )
    created_bgm: list[str] = []
    if overwrite or not has_any_bgm:
        _write_stereo_wav(bgm_target, _gen_podcast_bgm())
        created_bgm.append(bgm_target.name)

    font_name, font_path = find_bold_font(fonts_dir)
    return {
        "sfx_created": created_sfx,
        "sfx_existing": existing_sfx,
        "bgm_created": created_bgm,
        "font_name": font_name,
        "font_path": str(font_path) if font_path else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate starter SFX/BGM WAV files and inspect bold font availability."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate starter WAV files even if they already exist.",
    )
    args = parser.parse_args(argv)

    summary = ensure_starter_assets(overwrite=args.overwrite)
    print("=" * 72)
    print("ClipForge-OS Starter Assets Utility")
    print("=" * 72)
    print(f"SFX created  : {', '.join(summary['sfx_created']) or 'none'}")
    print(f"SFX existing : {', '.join(summary['sfx_existing']) or 'none'}")
    print(f"BGM created  : {', '.join(summary['bgm_created']) or 'none'}")
    print(
        f"Bold font    : {summary['font_name']} "
        f"({summary['font_path'] or 'system fallback name'})"
    )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
