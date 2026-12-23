"""Phase 3 FFmpeg audio mixer with sidechain BGM ducking and SFX cue placement."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.models import BGMMood, SFXCue, SFXType, TransformConfig


def select_bgm_track(mood: BGMMood, bgm_dir: Path) -> Optional[Path]:
    """Select a mood-matched royalty-free background music track from ``assets/bgm``.

    Phase 3 implementation details:
    - Scans ``bgm_dir / mood`` first, then falls back to filename matching inside
      ``bgm_dir`` for ``.mp3``/``.wav``/``.m4a`` files.
    - Returns ``None`` cleanly when no BGM assets are installed yet.
    """
    raise NotImplementedError("Implemented in Phase 3")


def resolve_sfx_path(sfx_type: SFXType, sfx_dir: Path) -> Optional[Path]:
    """Locate an audio asset matching ``sfx_type`` inside ``assets/sfx``.

    Phase 3 implementation details:
    - Resolves ``whoosh``, ``riser``, ``pop``, ``boom``, or ``glitch`` audio files
      inside ``sfx_dir`` (or ``sfx_dir / sfx_type``).
    """
    raise NotImplementedError("Implemented in Phase 3")


def mix_clip_audio(
    voice_wav_path: Path,
    clip_duration_sec: float,
    bgm_mood: BGMMood,
    sfx_cues: list[SFXCue],
    output_audio_path: Path,
    bgm_dir: Path,
    sfx_dir: Path,
    config: TransformConfig,
) -> Path:
    """Mix dialogue, sidechain-ducked BGM, and timestamped SFX cues via FFmpeg.

    Phase 3 implementation details:
    - Loops/trims the selected mood BGM track to ``clip_duration_sec`` and reduces
      its base level by ``config.bgm_base_volume_db``.
    - Uses FFmpeg ``sidechaincompress`` driven by the speech track
      (``threshold=config.bgm_ducking_threshold_db``, ``ratio=config.bgm_ducking_ratio``)
      so background music automatically ducks whenever the speaker talks and swells
      during pauses.
    - Delays each ``SFXCue`` with ``adelay`` and applies per-cue ``volume_db`` gain,
      combining speech + ducked BGM + SFX via ``amix``.
    - Applies broadcast loudness normalization (``loudnorm=I=-14:TP=-1.5:LRA=11``)
      before writing the master audio file to ``output_audio_path``.
    """
    raise NotImplementedError("Implemented in Phase 3")
