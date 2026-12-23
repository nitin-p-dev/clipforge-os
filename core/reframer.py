"""Phase 3 face-tracked 9:16 dynamic reframing using MediaPipe and OpenCV."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class CropKeyframe(BaseModel):
    """Smoothed 9:16 crop window coordinates in source video pixel space."""

    timestamp_sec: float = Field(..., ge=0.0)
    crop_x: int = Field(..., ge=0)
    crop_y: int = Field(..., ge=0)
    crop_w: int = Field(..., gt=0)
    crop_h: int = Field(..., gt=0)
    speaker_detected: bool = False


def detect_face_crop_keyframes(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    target_width: int = 1080,
    target_height: int = 1920,
    smoothing_window: float = 0.8,
    sample_fps: float = 5.0,
) -> list[CropKeyframe]:
    """Compute temporally smoothed 9:16 crop keyframes tracking active speakers.

    Phase 3 implementation details:
    - Samples frames between ``start_sec`` and ``end_sec`` at ``sample_fps`` via OpenCV.
    - Runs MediaPipe Face Detection to locate primary speaker face centers.
    - Applies exponential moving average / rolling-window smoothing over
      ``smoothing_window`` seconds to prevent jittery camera panning.
    - Falls back gracefully to center-crop when no face is detected (e.g., screen shares).
    """
    raise NotImplementedError("Implemented in Phase 3")


def build_reframe_filter(
    keyframes: list[CropKeyframe],
    source_width: int,
    source_height: int,
    target_width: int = 1080,
    target_height: int = 1920,
) -> str:
    """Compile crop keyframes into an FFmpeg crop+scale filter expression.

    Phase 3 implementation details:
    - Generates a piecewise-linear ``crop=w:h:x(t):y(t),scale=<w>:<h>`` filtergraph
      compatible with both ``h264_nvenc`` and ``libx264`` encoding pipelines.
    """
    raise NotImplementedError("Implemented in Phase 3")
