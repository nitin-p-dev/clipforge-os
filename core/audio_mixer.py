"""Phase 3 FFmpeg audio mixer with speech clarity, SFX cues, and sidechain BGM ducking."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional

from core.ingest import find_ffmpeg_binary
from core.models import BGMMood, SFXCue, SFXType, TransformConfig

logger = logging.getLogger(__name__)

_AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")


def _list_audio_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in _AUDIO_EXTS and p.stat().st_size > 0
    )


def select_bgm_track(mood: BGMMood, bgm_dir: Path) -> Optional[Path]:
    """Select a mood-matched BGM track from ``assets/bgm/`` with clean fallback."""
    if not bgm_dir.is_dir():
        return None

    # 1. Dedicated mood subfolder (e.g. assets/bgm/intense/)
    mood_files = _list_audio_files(bgm_dir / mood)
    if mood_files:
        return mood_files[0]

    # 2. Stem match inside assets/bgm/ (e.g. podcast_default.wav)
    root_files = _list_audio_files(bgm_dir)
    mood_lower = mood.lower()
    matched = [p for p in root_files if mood_lower in p.stem.lower()]
    if matched:
        return matched[0]

    # 3. Any available track in assets/bgm/ (or nested subfolders)
    if root_files:
        return root_files[0]

    nested = sorted(
        p
        for p in bgm_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _AUDIO_EXTS and p.stat().st_size > 0
    )
    return nested[0] if nested else None


def resolve_sfx_path(sfx_type: SFXType, sfx_dir: Path) -> Optional[Path]:
    """Resolve an audio file matching ``sfx_type`` inside ``assets/sfx/``."""
    if not sfx_dir.is_dir():
        return None

    for ext in _AUDIO_EXTS:
        exact = sfx_dir / f"{sfx_type}{ext}"
        if exact.is_file() and exact.stat().st_size > 0:
            return exact

    sub_files = _list_audio_files(sfx_dir / sfx_type)
    if sub_files:
        return sub_files[0]

    root_files = _list_audio_files(sfx_dir)
    for candidate in root_files:
        if candidate.stem.lower().startswith(sfx_type.lower()):
            return candidate
    return None


def _db_to_linear(db_value: float) -> float:
    return max(0.001, min(1.0, 10.0 ** (db_value / 20.0)))


def mix_clip_audio(
    voice_wav_path: Path,
    clip_duration_sec: float,
    bgm_mood: BGMMood,
    sfx_cues: list[SFXCue],
    output_audio_path: Path,
    bgm_dir: Path,
    sfx_dir: Path,
    config: TransformConfig,
    clip_start_sec: float = 0.0,
) -> Path:
    """Mix speech (48kHz stereo), SFX cues, and sidechain-ducked BGM to -14 LUFS.

    Uses FFmpeg ``sidechaincompress`` driven by the speech track so background music
    dips smoothly (~16-18 dB) during dialogue and rises during pauses. Missing BGM
    or SFX assets log warnings and degrade gracefully without crashing the render.
    """
    source_resolved = voice_wav_path.resolve()
    if not source_resolved.is_file():
        raise FileNotFoundError(f"Voice audio source not found: {source_resolved}")

    dur = max(0.5, round(clip_duration_sec, 3))
    output_resolved = output_audio_path.resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_resolved.with_suffix(".tmp.wav")
    filter_script_path = output_resolved.with_suffix(".audio_filter.txt")

    bgm_path = select_bgm_track(bgm_mood, bgm_dir)
    if bgm_path is None:
        logger.warning(
            "No BGM track found in %s for mood '%s'; continuing with speech + SFX.",
            bgm_dir,
            bgm_mood,
        )

    resolved_sfx: list[tuple[SFXCue, Path]] = []
    for cue in sfx_cues:
        if cue.timestamp_offset < 0.0 or cue.timestamp_offset >= dur:
            continue
        sfx_file = resolve_sfx_path(cue.sfx_type, sfx_dir)
        if sfx_file is None:
            logger.warning(
                "Missing SFX asset '%s' in %s; skipping cue at %.2fs.",
                cue.sfx_type,
                sfx_dir,
                cue.timestamp_offset,
            )
            continue
        resolved_sfx.append((cue, sfx_file))

    ffmpeg_exe = find_ffmpeg_binary()
    cmd: list[str] = [ffmpeg_exe, "-y"]

    # Input 0: main speech audio (trimmed cleanly to [clip_start_sec, +dur])
    if clip_start_sec > 0.0:
        cmd.extend(["-ss", f"{clip_start_sec:.3f}"])
    cmd.extend(["-t", f"{dur:.3f}", "-i", str(source_resolved)])

    next_input_idx = 1
    bgm_input_idx: int | None = None
    if bgm_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path.resolve())])
        bgm_input_idx = next_input_idx
        next_input_idx += 1

    sfx_inputs: list[tuple[int, SFXCue]] = []
    for cue, sfx_file in resolved_sfx:
        cmd.extend(["-i", str(sfx_file.resolve())])
        sfx_inputs.append((next_input_idx, cue))
        next_input_idx += 1

    # Build FFmpeg filter graph (written to script file for path/length safety)
    filters: list[str] = []
    voice_chain = (
        f"[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"highpass=f=80,"
        f"acompressor=threshold=-18dB:ratio=3:attack=10:release=120:makeup=2,"
        f"apad=whole_dur={dur:.3f},atrim=0:{dur:.3f},asetpts=PTS-STARTPTS"
    )

    mix_labels: list[str] = []
    if bgm_input_idx is not None:
        filters.append(f"{voice_chain},asplit=2[voice_main][voice_sc]")
        mix_labels.append("[voice_main]")

        fade_out_dur = min(1.0, max(0.25, dur * 0.15))
        fade_out_start = max(0.0, dur - fade_out_dur)
        thresh_lin = _db_to_linear(config.bgm_ducking_threshold_db)
        ratio = max(1.5, min(20.0, float(config.bgm_ducking_ratio)))
        # Level-boosted sidechain keeps dialogue firmly ducking BGM ~16-18 dB
        filters.append(
            f"[{bgm_input_idx}:a]aresample=48000,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
            f"volume={config.bgm_base_volume_db:.1f}dB,"
            f"afade=t=in:st=0:d={min(0.6, dur * 0.15):.2f},"
            f"afade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.2f}[bgm_pre]"
        )
        filters.append(
            f"[bgm_pre][voice_sc]sidechaincompress="
            f"threshold={thresh_lin:.5f}:ratio={ratio:.2f}:"
            f"attack=15:release=320:level_sc=1.6:makeup=1[bgm_ducked]"
        )
        mix_labels.append("[bgm_ducked]")
    else:
        filters.append(f"{voice_chain}[voice_main]")
        mix_labels.append("[voice_main]")

    for sfx_i, (in_idx, cue) in enumerate(sfx_inputs):
        delay_ms = max(0, int(round(cue.timestamp_offset * 1000.0)))
        label = f"sfx_{sfx_i}"
        filters.append(
            f"[{in_idx}:a]aresample=48000,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={cue.volume_db:.1f}dB,"
            f"adelay={delay_ms}|{delay_ms},"
            f"apad=whole_dur={dur:.3f},atrim=0:{dur:.3f},asetpts=PTS-STARTPTS[{label}]"
        )
        mix_labels.append(f"[{label}]")

    if len(mix_labels) == 1:
        filters.append(
            f"{mix_labels[0]}alimiter=limit=0.95,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
        )
    else:
        filters.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:"
            f"duration=first:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.95,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
        )

    filter_script_path.write_text(";\n".join(filters), encoding="utf-8")
    cmd.extend(
        [
            "-filter_complex_script",
            str(filter_script_path),
            "-map",
            "[aout]",
            "-t",
            f"{dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp_out),
        ]
    )

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
            stderr_tail = (proc.stderr or "").strip()[-600:]
            raise RuntimeError(
                f"FFmpeg audio mixing failed (exit {proc.returncode}): {stderr_tail}"
            )
    finally:
        filter_script_path.unlink(missing_ok=True)

    if not tmp_out.is_file() or tmp_out.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg produced an empty mixed audio file: {tmp_out}")

    tmp_out.replace(output_resolved)
    return output_resolved
