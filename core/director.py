"""Phase 2 Gemini AI Viral Clip Director outputting validated ClipManifest objects."""

from __future__ import annotations

from typing import Optional

from core.models import ClipManifest, TransformConfig
from core.transcribe import TranscriptResult


def generate_clip_manifest(
    transcript: TranscriptResult,
    source_url: str,
    source_title: str,
    source_duration_sec: float,
    max_clips: int = 3,
    transform_config: Optional[TransformConfig] = None,
    api_key: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
) -> ClipManifest:
    """Analyze transcript via Gemini structured output and plan viral 25-115s clips.

    Phase 2 implementation details:
    - Calls the ``google-genai`` SDK with ``response_schema=ClipManifest`` (or strict
      JSON mode validated directly against ``ClipManifest``) so every clip strictly
      obeys the 25-115s duration contract, <=8-word ``hook_title``, ``bgm_mood``,
      non-overlapping transformative ``broll_cuts``, and ``sfx_cues``.
    - Filters/ranks clips by ``virality_score`` and caps output at ``max_clips``.
    - Ensures B-roll coverage satisfies ``transform_config.min_broll_coverage_ratio``
      for monetization-safe transformative editing.
    """
    raise NotImplementedError("Implemented in Phase 2")
