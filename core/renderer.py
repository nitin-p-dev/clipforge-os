"""Phase 3 GPU-accelerated composite video renderer (NVENC with CPU fallback)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from core.broll_fetcher import BRollAsset
from core.models import ClipPlan, TransformConfig
from core.reframer import CropKeyframe


class RenderedClip(BaseModel):
    """Output descriptor for a finished 9:16 transformative MP4 short."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    clip_id: str
    output_path: Path
    duration_sec: float = Field(..., gt=0.0)
    file_size_bytes: int = Field(..., ge=0)
    encoder_used: str
    plan: ClipPlan


def detect_nvenc_support() -> bool:
    """Return True if local FFmpeg and CUDA driver support ``h264_nvenc``.

    Phase 3 implementation details:
    - Probes ``ffmpeg -hide_banner -encoders`` and executes a lightweight test
      encode check (e.g., ``-f lavfi -i color=black:s=64x64:d=0.1 -c:v h264_nvenc``)
      to verify Kaggle/Colab T4 GPU availability before committing to NVENC.
    """
    raise NotImplementedError("Implemented in Phase 3")


def render_transformative_clip(
    source_video_path: Path,
    clip_plan: ClipPlan,
    keyframes: list[CropKeyframe],
    broll_assets: list[BRollAsset],
    mixed_audio_path: Path,
    ass_subtitle_path: Path,
    output_path: Path,
    config: TransformConfig,
    fonts_dir: Path | None = None,
) -> RenderedClip:
    """Compose and encode a monetization-safe 9:16 MP4 clip via FFmpeg.

    Phase 3 implementation details:
    - Extracts the ``[clip_plan.start_sec, clip_plan.end_sec]`` window and applies
      the smoothed 9:16 dynamic crop filter from ``core.reframer``.
    - Splices downloaded ``broll_assets`` at their ``start_offset``/``duration``
      windows using configured transitions (``crossfade``, ``zoom_in``, ``whip_pan``, etc.)
      and scales them cleanly to ``config.target_width x config.target_height``.
    - Draws optional top viral ``hook_title`` banner and ``watermark_text``.
    - Burns in ``ass_subtitle_path`` karaoke captions (passing ``fontsdir`` when
      custom fonts exist under ``assets/fonts``).
    - Muxes ``mixed_audio_path`` (AAC 192k) and encodes with ``h264_nvenc``
      (``-preset p4 -cq 20``) when ``config.prefer_nvenc`` and GPU NVENC are
      available, falling back cleanly to ``libx264`` on CPU-only machines.
    """
    raise NotImplementedError("Implemented in Phase 3")
