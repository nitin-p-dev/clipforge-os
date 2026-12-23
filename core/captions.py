"""Phase 3 Advanced SubStation Alpha (.ass) karaoke subtitle generator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.models import CaptionStyle
from core.transcribe import WordTimestamp


def generate_ass_subtitles(
    words: list[WordTimestamp],
    clip_start_sec: float,
    clip_end_sec: float,
    output_ass_path: Path,
    style: CaptionStyle,
    hook_title: Optional[str] = None,
    watermark_text: str = "",
    canvas_width: int = 1080,
    canvas_height: int = 1920,
) -> Path:
    """Generate an ``.ass`` subtitle script with word-level karaoke highlighting.

    Phase 3 implementation details:
    - Filters ``words`` to the ``[clip_start_sec, clip_end_sec]`` window and shifts
      timestamps relative to ``0.0s``.
    - Groups words into punchy chunks of ``style.max_words_per_line`` (1-3 words)
      to maximize short-form readability.
    - Emits ASS ``{\\kf<centiseconds>}`` karaoke highlight tags using
      ``style.highlight_color`` and ``style.primary_color`` with thick outlines
      positioned inside vertical platform safe zones (``style.margin_v``).
    - Optionally writes styled ASS dialogue overlays for the top ``hook_title``
      banner and subtle ``watermark_text``.
    """
    raise NotImplementedError("Implemented in Phase 3")
