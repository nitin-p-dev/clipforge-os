"""Phase 2 GPU-accelerated speech transcription with word-level timestamps."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    """Single word timing emitted by faster-whisper for karaoke ASS sync."""

    word: str
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    """Sentence or phrase segment containing aligned word timestamps."""

    id: int = Field(..., ge=0)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)


class TranscriptResult(BaseModel):
    """Full video transcription payload passed to core.director and core.captions."""

    language: str
    language_probability: float = Field(default=1.0, ge=0.0, le=1.0)
    duration_sec: float = Field(..., gt=0.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)


def transcribe_audio(
    audio_path: Path,
    model_size: str = "medium",
    device: str = "auto",
    compute_type: str = "float16",
    language: Optional[str] = None,
) -> TranscriptResult:
    """Transcribe a 16kHz WAV file using faster-whisper with word timestamps.

    Phase 2 implementation details:
    - Loads ``WhisperModel(model_size, device=device, compute_type=compute_type)``
      to utilize Kaggle/Colab T4 GPU FP16 acceleration (falling back to CPU int8).
    - Enables ``vad_filter=True`` and ``word_timestamps=True`` so downstream
      ``.ass`` karaoke generation and Gemini clip cut selection stay frame-accurate.
    """
    raise NotImplementedError("Implemented in Phase 2")
