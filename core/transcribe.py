"""Phase 2 GPU/CPU speech transcription with word-level timestamps and JSON caching."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from core.ingest import find_ffmpeg_binary


class WordTimestamp(BaseModel):
    """Single word timing emitted by faster-whisper for exact karaoke & cut snapping."""

    model_config = ConfigDict(populate_by_name=True)

    word: str
    start: float = Field(
        ...,
        ge=0.0,
        validation_alias=AliasChoices("start", "start_sec"),
    )
    end: float = Field(
        ...,
        ge=0.0,
        validation_alias=AliasChoices("end", "end_sec"),
    )
    probability: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ensure_order(self) -> WordTimestamp:
        if self.end < self.start:
            self.end = self.start
        return self

    @property
    def start_sec(self) -> float:
        return self.start

    @property
    def end_sec(self) -> float:
        return self.end


class TranscriptSegment(BaseModel):
    """Phrase or sentence segment containing aligned word timestamps."""

    model_config = ConfigDict(populate_by_name=True)

    id: int = Field(..., ge=0)
    start: float = Field(
        ...,
        ge=0.0,
        validation_alias=AliasChoices("start", "start_sec"),
    )
    end: float = Field(
        ...,
        ge=0.0,
        validation_alias=AliasChoices("end", "end_sec"),
    )
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_order(self) -> TranscriptSegment:
        if self.end < self.start:
            self.end = self.start
        return self

    @property
    def start_sec(self) -> float:
        return self.start

    @property
    def end_sec(self) -> float:
        return self.end


class TranscriptResult(BaseModel):
    """Cached transcription payload with both segments and flat word-level list."""

    language: str
    language_probability: float = Field(default=1.0, ge=0.0, le=1.0)
    duration_sec: float = Field(..., gt=0.0)
    model_used: str = ""
    device_used: str = ""
    compute_type_used: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_flat_words(self) -> TranscriptResult:
        if not self.words and self.segments:
            flat: list[WordTimestamp] = []
            for segment in self.segments:
                flat.extend(segment.words)
            self.words = flat
        return self


def detect_compute_device() -> str:
    """Detect whether CUDA GPU inference is available, otherwise return 'cpu'."""
    try:
        import ctranslate2  # type: ignore[import-untyped]

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass

    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    return "cpu"


def resolve_whisper_settings(
    model_size: Optional[str] = None,
    device: str = "auto",
    compute_type: Optional[str] = None,
) -> tuple[str, str, str]:
    """Resolve (device, compute_type, model_size) cleanly for T4 GPU or local CPU."""
    resolved_device = detect_compute_device() if device == "auto" else device.lower()
    env_model = os.getenv("WHISPER_MODEL", "").strip() or None

    if resolved_device == "cuda":
        resolved_compute = compute_type or "float16"
        resolved_model = model_size or env_model or "medium"
    else:
        resolved_device = "cpu"
        resolved_compute = compute_type or "int8"
        resolved_model = model_size or env_model or "base"

    return resolved_device, resolved_compute, resolved_model


def load_transcript_cache(cache_path: Path) -> TranscriptResult:
    """Load and validate a cached transcript JSON file."""
    return TranscriptResult.model_validate_json(cache_path.read_text(encoding="utf-8"))


def save_transcript_cache(transcript: TranscriptResult, cache_path: Path) -> Path:
    """Persist transcript JSON atomically with UTF-8 encoding (preserves Devanagari)."""
    resolved = cache_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.with_suffix(".tmp.json")
    tmp_path.write_text(
        json.dumps(transcript.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(resolved)
    return resolved


def _decode_pcm16_wav(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read an uncompressed PCM WAV into a mono float32 array normalized to [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if sampwidth != 2:
        raise wave.Error(f"Unsupported sample width {sampwidth} bytes; expected 16-bit PCM.")
    if not raw_frames:
        return np.empty(0, dtype=np.float32), sample_rate

    samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32), sample_rate


def load_wav_as_float32(audio_path: Path, target_sample_rate: int = 16000) -> np.ndarray:
    """Load audio into a 1D float32 array in [-1.0, 1.0], bypassing PyAV completely.

    Reads 16kHz mono PCM16 WAV directly via stdlib ``wave`` + ``numpy``. If the
    input sample rate, format, or sample width differs, transparently resamples
    via FFmpeg to a temporary 16kHz mono PCM16 WAV first.
    """
    resolved = audio_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    try:
        audio_array, sample_rate = _decode_pcm16_wav(resolved)
        if sample_rate == target_sample_rate and audio_array.size > 0:
            return audio_array
    except wave.Error:
        pass

    ffmpeg_exe = find_ffmpeg_binary()
    with tempfile.TemporaryDirectory(prefix="clipforge_wav_") as tmp_dir:
        resampled_wav = Path(tmp_dir) / "resampled_16k.wav"
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(resolved),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(target_sample_rate),
                "-c:a",
                "pcm_s16le",
                str(resampled_wav),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not resampled_wav.is_file():
            stderr_tail = (proc.stderr or "").strip()[-400:]
            raise RuntimeError(
                f"FFmpeg WAV resampling failed (exit {proc.returncode}): {stderr_tail}"
            )
        audio_array, _sr = _decode_pcm16_wav(resampled_wav)

    if audio_array.size == 0:
        raise ValueError(f"Loaded empty audio waveform from: {resolved}")
    return audio_array


def transcribe_audio(
    audio_path: Path,
    model_size: Optional[str] = None,
    device: str = "auto",
    compute_type: Optional[str] = None,
    language: Optional[str] = None,
    cache_path: Optional[Path] = None,
    use_cache: bool = True,
    force_recompute: bool = False,
) -> TranscriptResult:
    """Transcribe a 16kHz WAV file via faster-whisper with millisecond word timings.

    Automatically selects ``cuda`` + ``float16`` (``medium`` or ``WHISPER_MODEL``)
    when a GPU is present and falls back to ``cpu`` + ``int8`` (``base``) locally.
    Caches structured output to ``work/<job_id>/transcript.json`` so re-runs skip
    re-transcription.
    """
    audio_resolved = audio_path.resolve()
    resolved_cache = (
        cache_path.resolve()
        if cache_path is not None
        else audio_resolved.parent / "transcript.json"
    )

    if use_cache and not force_recompute and resolved_cache.is_file():
        return load_transcript_cache(resolved_cache)

    if not audio_resolved.is_file():
        raise FileNotFoundError(f"Audio WAV file not found: {audio_resolved}")

    try:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc

    resolved_device, resolved_compute, resolved_model = resolve_whisper_settings(
        model_size=model_size,
        device=device,
        compute_type=compute_type,
    )

    audio_array = load_wav_as_float32(audio_resolved, target_sample_rate=16000)

    model = WhisperModel(
        resolved_model,
        device=resolved_device,
        compute_type=resolved_compute,
    )
    # Pass raw 16kHz mono float32 waveform directly to bypass older PyAV metadata_errors bugs.
    segments_iter, info = model.transcribe(
        audio_array,
        language=language,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
    )

    parsed_segments: list[TranscriptSegment] = []
    flat_words: list[WordTimestamp] = []

    for idx, seg in enumerate(segments_iter):
        seg_words: list[WordTimestamp] = []
        raw_words = getattr(seg, "words", None) or []
        for raw_w in raw_words:
            token = (raw_w.word or "").strip()
            if not token:
                continue
            w_start = round(max(0.0, float(raw_w.start)), 3)
            w_end = round(max(w_start, float(raw_w.end)), 3)
            w_prob = min(1.0, max(0.0, round(float(getattr(raw_w, "probability", 1.0)), 4)))
            wt = WordTimestamp(word=token, start=w_start, end=w_end, probability=w_prob)
            seg_words.append(wt)
            flat_words.append(wt)

        seg_text = (seg.text or "").strip()
        if not seg_text and not seg_words:
            continue
        s_start = round(max(0.0, float(seg.start)), 3)
        s_end = round(max(s_start, float(seg.end)), 3)
        parsed_segments.append(
            TranscriptSegment(
                id=idx,
                start=s_start,
                end=s_end,
                text=seg_text,
                words=seg_words,
            )
        )

    duration_sec = float(getattr(info, "duration", 0.0) or 0.0)
    if duration_sec <= 0.0 and parsed_segments:
        duration_sec = parsed_segments[-1].end
    if duration_sec <= 0.0:
        raise RuntimeError(f"Transcription produced zero duration for: {audio_resolved}")

    result = TranscriptResult(
        language=str(getattr(info, "language", "unknown") or "unknown"),
        language_probability=min(
            1.0,
            max(0.0, round(float(getattr(info, "language_probability", 1.0) or 0.0), 4)),
        ),
        duration_sec=round(duration_sec, 3),
        model_used=resolved_model,
        device_used=resolved_device,
        compute_type_used=resolved_compute,
        segments=parsed_segments,
        words=flat_words,
    )

    if use_cache:
        save_transcript_cache(result, resolved_cache)
    return result
