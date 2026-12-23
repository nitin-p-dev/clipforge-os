"""Phase 3 active-speaker 9:16 dynamic reframing with EMA smoothing and deadzone."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class CropKeyframe(BaseModel):
    """Smoothed 9:16 crop window coordinates in source video pixel space."""

    timestamp_sec: float = Field(..., ge=0.0)
    crop_x: int = Field(..., ge=0)
    crop_y: int = Field(..., ge=0)
    crop_w: int = Field(..., gt=0)
    crop_h: int = Field(..., gt=0)
    speaker_detected: bool = False


def compute_crop_dimensions(
    source_width: int,
    source_height: int,
    target_width: int = 1080,
    target_height: int = 1920,
) -> tuple[int, int]:
    """Compute even-sized crop box matching target aspect ratio inside source frame."""
    target_aspect = target_width / float(target_height)
    source_aspect = source_width / float(source_height)

    if source_aspect >= target_aspect:
        crop_h = source_height
        crop_w = int(round(crop_h * target_aspect))
    else:
        crop_w = source_width
        crop_h = int(round(crop_w / target_aspect))

    # H.264 / yuv420p requires even dimensions
    crop_w = max(2, min(source_width, crop_w - (crop_w % 2)))
    crop_h = max(2, min(source_height, crop_h - (crop_h % 2)))
    return crop_w, crop_h


class _FaceDetector:
    """MediaPipe Face Detection with automatic OpenCV Haar cascade fallback."""

    def __init__(self) -> None:
        self.backend = "none"
        self._mp_detector: Any = None
        self._haar: Any = None

        try:
            import mediapipe as mp  # type: ignore[import-untyped]

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                self._mp_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=0.5,
                )
                self.backend = "mediapipe"
                return
        except Exception:
            pass

        try:
            import cv2  # type: ignore[import-untyped]

            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.is_file():
                clf = cv2.CascadeClassifier(str(cascade_path))
                if not clf.empty():
                    self._haar = clf
                    self.backend = "opencv_haar"
                    logger.info(
                        "MediaPipe FaceDetection unavailable locally; using OpenCV Haar fallback."
                    )
        except Exception:
            pass

    def detect_centers(self, frame_bgr: Any) -> list[tuple[float, float, float]]:
        """Return list of (center_x, center_y, bbox_area) in pixel space."""
        height, width = frame_bgr.shape[:2]
        if self.backend == "mediapipe" and self._mp_detector is not None:
            import cv2  # type: ignore[import-untyped]

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = self._mp_detector.process(rgb)
            detections = getattr(result, "detections", None) or []
            boxes: list[tuple[float, float, float]] = []
            for det in detections:
                bb = det.location_data.relative_bounding_box
                bw = max(0.0, bb.width * width)
                bh = max(0.0, bb.height * height)
                cx = (bb.xmin * width) + bw / 2.0
                cy = (bb.ymin * height) + bh / 2.0
                if bw > 20 and bh > 20:
                    boxes.append((cx, cy, bw * bh))
            return boxes

        if self.backend == "opencv_haar" and self._haar is not None:
            import cv2  # type: ignore[import-untyped]

            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            # Downscale large frames for fast detection while preserving accuracy
            scale = 1.0
            if width > 640:
                scale = 640.0 / width
                gray = cv2.resize(gray, (640, max(1, int(height * scale))))
            faces = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(28, 28),
            )
            boxes = []
            inv = 1.0 / scale
            for x, y, w, h in faces:
                cx = (x + w / 2.0) * inv
                cy = (y + h / 2.0) * inv
                boxes.append((cx, cy, (w * inv) * (h * inv)))
            return boxes

        return []

    def close(self) -> None:
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass


def detect_face_crop_keyframes(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    target_width: int = 1080,
    target_height: int = 1920,
    smoothing_window: float = 0.8,
    sample_fps: float = 4.0,
) -> list[CropKeyframe]:
    """Compute EMA-smoothed, deadzone-stabilized 9:16 crop keyframes for [start_sec, end_sec].

    Seeks directly to ``start_sec`` so long 3-hour source videos are never decoded
    in full. Falls back cleanly to center-crop when faces are absent.
    """
    import cv2  # type: ignore[import-untyped]

    if end_sec <= start_sec:
        raise ValueError("end_sec must be strictly greater than start_sec.")

    cap = cv2.VideoCapture(str(video_path.resolve()))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for reframing: {video_path}")

    detector = _FaceDetector()
    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if src_w <= 0 or src_h <= 0:
            raise RuntimeError(f"Invalid source video dimensions for {video_path}")

        crop_w, crop_h = compute_crop_dimensions(src_w, src_h, target_width, target_height)
        max_x = max(0, src_w - crop_w)
        max_y = max(0, src_h - crop_h)
        center_x = max_x / 2.0
        center_y = max_y / 2.0

        # Deadzone prevents subtle head micro-jitter from rocking the crop window.
        deadzone_x = max(12.0, src_w * 0.025)
        deadzone_y = max(10.0, src_h * 0.025)
        step_sec = 1.0 / max(1.0, sample_fps)
        duration = end_sec - start_sec

        # Smooth anchor state
        smooth_x = center_x
        smooth_y = center_y
        stable_x = center_x
        stable_y = center_y
        last_seen_face_t: float | None = None
        last_rel_t = 0.0

        keyframes: list[CropKeyframe] = []
        rel_t = 0.0
        while rel_t <= duration + 1e-6:
            abs_ms = (start_sec + min(rel_t, duration)) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
            ok, frame = cap.read()
            if not ok:
                break

            faces = detector.detect_centers(frame)
            speaker_detected = bool(faces)

            if faces:
                # Choose largest face biased toward continuity with previous anchor
                anchor_cx = smooth_x + crop_w / 2.0
                best = max(
                    faces,
                    key=lambda f: f[2] / (1.0 + abs(f[0] - anchor_cx) / max(1.0, src_w)),
                )
                target_cx, target_cy, _area = best
                raw_x = max(0.0, min(float(max_x), target_cx - crop_w / 2.0))
                raw_y = max(0.0, min(float(max_y), target_cy - crop_h / 2.0))
                last_seen_face_t = rel_t
            elif last_seen_face_t is not None and (rel_t - last_seen_face_t) <= 3.0:
                # Hold last stable anchor during brief turns/occlusions
                raw_x = stable_x
                raw_y = stable_y
            else:
                # Glide gracefully back to center crop when no face is present
                raw_x = center_x
                raw_y = center_y

            dt = max(step_sec, rel_t - last_rel_t) if keyframes else step_sec
            alpha = 1.0 - math.exp(-dt / max(0.1, smoothing_window))
            smooth_x = smooth_x + alpha * (raw_x - smooth_x)
            smooth_y = smooth_y + alpha * (raw_y - smooth_y)

            if abs(smooth_x - stable_x) >= deadzone_x or not keyframes:
                stable_x = smooth_x
            if abs(smooth_y - stable_y) >= deadzone_y or not keyframes:
                stable_y = smooth_y

            keyframes.append(
                CropKeyframe(
                    timestamp_sec=round(min(rel_t, duration), 3),
                    crop_x=int(round(max(0.0, min(float(max_x), stable_x)))),
                    crop_y=int(round(max(0.0, min(float(max_y), stable_y)))),
                    crop_w=crop_w,
                    crop_h=crop_h,
                    speaker_detected=speaker_detected,
                )
            )
            last_rel_t = rel_t
            if rel_t >= duration:
                break
            rel_t = min(duration, rel_t + step_sec)

        if not keyframes:
            keyframes.append(
                CropKeyframe(
                    timestamp_sec=0.0,
                    crop_x=int(round(center_x)),
                    crop_y=int(round(center_y)),
                    crop_w=crop_w,
                    crop_h=crop_h,
                    speaker_detected=False,
                )
            )
        return keyframes
    finally:
        detector.close()
        cap.release()


def _simplify_keyframes(
    keyframes: list[CropKeyframe],
    max_points: int = 16,
    min_delta_px: int = 14,
) -> list[CropKeyframe]:
    """Keep start/end + meaningful motion changes so FFmpeg crop expressions stay compact."""
    if len(keyframes) <= 2:
        return list(keyframes)

    kept: list[CropKeyframe] = [keyframes[0]]
    for kf in keyframes[1:-1]:
        prev = kept[-1]
        if (
            abs(kf.crop_x - prev.crop_x) >= min_delta_px
            or abs(kf.crop_y - prev.crop_y) >= min_delta_px
        ):
            kept.append(kf)
    kept.append(keyframes[-1])

    if len(kept) <= max_points:
        return kept

    # Evenly thin interior points while preserving exact endpoints
    stride = (len(kept) - 2) / float(max_points - 2)
    thinned = [kept[0]]
    for i in range(max_points - 2):
        thinned.append(kept[1 + int(round(i * stride))])
    thinned.append(kept[-1])
    return thinned


def _piecewise_expr(points: list[tuple[float, int]]) -> str:
    """Compile (timestamp, value) points into a clamped piecewise-linear FFmpeg expr."""
    if not points:
        return "0"
    if len(points) == 1 or all(val == points[0][1] for _, val in points):
        return str(points[0][1])

    expr = str(points[-1][1])
    for i in range(len(points) - 2, -1, -1):
        t0, v0 = points[i]
        t1, v1 = points[i + 1]
        dt = max(0.001, t1 - t0)
        if v0 == v1:
            seg = str(v0)
        else:
            dv = v1 - v0
            seg = f"({v0}+{dv}*((t-{t0:.3f})/{dt:.3f}))"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return expr


def build_reframe_filter(
    keyframes: list[CropKeyframe],
    source_width: int,
    source_height: int,
    target_width: int = 1080,
    target_height: int = 1920,
    duration_sec: float | None = None,
    fps: int = 30,
    enable_ken_burns: bool = True,
) -> str:
    """Compile smoothed crop keyframes into an FFmpeg crop + subtle Ken Burns filter."""
    if keyframes:
        crop_w = keyframes[0].crop_w
        crop_h = keyframes[0].crop_h
        simplified = _simplify_keyframes(keyframes)
        x_expr = _piecewise_expr([(k.timestamp_sec, k.crop_x) for k in simplified])
        y_expr = _piecewise_expr([(k.timestamp_sec, k.crop_y) for k in simplified])
        max_x = max(0, source_width - crop_w)
        max_y = max(0, source_height - crop_h)
        x_clamped = f"max(0,min({max_x},{x_expr}))"
        y_clamped = f"max(0,min({max_y},{y_expr}))"
        dur = duration_sec or max(0.5, keyframes[-1].timestamp_sec)
    else:
        crop_w, crop_h = compute_crop_dimensions(
            source_width, source_height, target_width, target_height
        )
        x_clamped = str(max(0, (source_width - crop_w) // 2))
        y_clamped = str(max(0, (source_height - crop_h) // 2))
        dur = duration_sec or 1.0

    # Escape commas inside FFmpeg crop expressions (',' separates filters)
    x_escaped = x_clamped.replace(",", r"\,")
    y_escaped = y_clamped.replace(",", r"\,")

    chain = [
        f"crop={crop_w}:{crop_h}:'{x_escaped}':'{y_escaped}'",
        f"scale={target_width}:{target_height}:flags=lanczos",
    ]
    if enable_ken_burns and dur > 0.5:
        chain.append(
            f"scale=w='trunc({target_width}*(1+0.05*min(t/{dur:.3f},1))/2)*2':"
            f"h='trunc({target_height}*(1+0.05*min(t/{dur:.3f},1))/2)*2':eval=frame"
        )
        chain.append(
            f"crop={target_width}:{target_height}:(iw-{target_width})/2:(ih-{target_height})/2"
        )
    chain.extend([f"fps={fps}", "setsar=1"])
    return ",".join(chain)
