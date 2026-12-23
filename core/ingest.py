"""Phase 2 source video ingest and audio extraction via yt-dlp and FFmpeg."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class SourceVideo(BaseModel):
    """Metadata and local file paths for a downloaded long-form source video."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_url: str
    title: str
    channel_name: Optional[str] = None
    duration_sec: float = Field(..., gt=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)
    video_path: Path
    audio_path: Path


def download_source_video(
    url: str,
    output_dir: Path,
    cookies_path: Path | None = None,
    max_height: int = 1080,
) -> SourceVideo:
    """Download a source video via yt-dlp and extract a 16kHz mono WAV track.

    Phase 2 implementation details:
    - Uses ``yt-dlp`` to fetch best H.264/MP4 stream up to ``max_height`` (<=1080p)
      into ``output_dir`` using ``pathlib.Path``-safe quoting.
    - Passes optional ``cookies_path`` (e.g., ``cookies.txt``) when YouTube rate-limits
      cloud IPs on Kaggle/Colab.
    - Probes video stream dimensions, FPS, and duration via ``ffprobe``.
    - Extracts a 16kHz mono PCM WAV via ``extract_audio_wav`` for Whisper.
    """
    raise NotImplementedError("Implemented in Phase 2")


def extract_audio_wav(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
) -> Path:
    """Extract a mono PCM WAV audio track from ``video_path`` using FFmpeg.

    Phase 2 implementation details:
    - Executes ``ffmpeg -y -i <video_path> -vn -ac 1 -ar <sample_rate> -c:a pcm_s16le``.
    - Returns ``output_wav_path`` once verified non-empty.
    """
    raise NotImplementedError("Implemented in Phase 2")
