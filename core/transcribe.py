"""Phase 2 speech transcription via Groq Whisper API with word-level timings and JSON cache."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from core.ingest import find_ffmpeg_binary, find_ffprobe_binary

logger = logging.getLogger(__name__)

GROQ_DEFAULT_MODEL = "whisper-large-v3-turbo"
GROQ_FALLBACK_MODEL = "whisper-large-v3"
GROQ_ALLOWED_MODELS = {
    "whisper-large-v3-turbo",
    "whisper-large-v3",
    "distil-whisper-large-v3-en",
}
GROQ_MAX_AUDIO_BYTES = 24 * 1024 * 1024  # Safely under Groq's 25 MB upload limit
MAX_AUDIO_SLICE_SEC = 1440  # 24 min/run max (leaves 360s headroom under Groq's 1800s/hr ASPH cap)
AUDIO_SLICE_OVERLAP_SEC = 30  # 30s overlap across sequential windows so jokes aren't split
GROQ_CHUNK_SECONDS = MAX_AUDIO_SLICE_SEC


class GroqQuotaExhaustedError(RuntimeError):
    """Raised when Groq returns 413/429 ASPH/rate-limit errors even after model fallback."""


def is_groq_quota_error(exc: Exception) -> bool:
    """Return True when an exception indicates Groq 413/429 rate-limit or ASPH exhaustion."""
    status_code = getattr(exc, "status_code", None)
    if status_code in (413, 429):
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in (413, 429):
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "413",
            "429",
            "rate_limit_exceeded",
            "rate limit",
            "asph",
            "audio seconds per hour",
            "too many requests",
            "seconds of audio per hour",
        )
    )


def compute_audio_windows(
    total_duration_sec: float,
    max_slice_sec: float = MAX_AUDIO_SLICE_SEC,
    overlap_sec: float = AUDIO_SLICE_OVERLAP_SEC,
) -> list[tuple[float, float]]:
    """Split a long video duration into sequential <=24-min windows with 30s overlap."""
    dur = max(0.0, float(total_duration_sec))
    if dur <= 0.0:
        return []
    slice_len = max(60.0, float(max_slice_sec))
    overlap = max(0.0, min(float(overlap_sec), slice_len * 0.25))
    if dur <= slice_len:
        return [(0.0, round(dur, 3))]

    step = slice_len - overlap
    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < dur:
        end = min(dur, start + slice_len)
        windows.append((round(start, 3), round(end, 3)))
        if end >= dur:
            break
        start += step
    return windows


class WordTimestamp(BaseModel):
    """Single word timing emitted by Groq Whisper for exact karaoke & cut snapping."""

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


def resolve_groq_whisper_model(model_size: Optional[str] = None) -> str:
    """Resolve Groq Whisper model, defaulting safely to ``whisper-large-v3-turbo``."""
    candidate = (model_size or os.getenv("WHISPER_MODEL", "")).strip()
    if candidate in GROQ_ALLOWED_MODELS:
        return candidate
    if candidate:
        logger.info(
            "Ignoring non-Groq WHISPER_MODEL '%s'; using '%s'.",
            candidate,
            GROQ_DEFAULT_MODEL,
        )
    return GROQ_DEFAULT_MODEL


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
    """Load audio into a 1D float32 array in [-1.0, 1.0] using stdlib wave + numpy."""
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


def extract_audio_slice_mp3_for_groq(
    input_path: Path,
    output_mp3: Path,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Path:
    """Extract a bounded 16kHz mono 32kbps MP3 slice optimized for Groq Whisper limits."""
    ffmpeg_exe = find_ffmpeg_binary()
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [ffmpeg_exe, "-y"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(input_path.resolve())])
    if duration_sec is not None and duration_sec > 0.0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "32k",
            str(output_mp3.resolve()),
        ]
    )
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not output_mp3.is_file() or output_mp3.stat().st_size == 0:
        stderr_tail = (proc.stderr or "").strip()[-400:]
        raise RuntimeError(
            f"FFmpeg MP3 slice extraction for Groq failed (exit {proc.returncode}): {stderr_tail}"
        )
    return output_mp3.resolve()


def extract_compressed_mp3_for_groq(input_path: Path, output_mp3: Path) -> Path:
    """Extract 16kHz mono 32kbps MP3 optimized for Groq Whisper's 25 MB upload limit."""
    return extract_audio_slice_mp3_for_groq(input_path, output_mp3, start_sec=0.0, duration_sec=None)


def _probe_audio_duration_sec(audio_path: Path) -> float:
    """Return exact duration in seconds using ffprobe, or 0.0 if unavailable."""
    ffprobe_exe = find_ffprobe_binary()
    if not ffprobe_exe:
        return 0.0
    try:
        proc = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path.resolve()),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return max(0.0, float(proc.stdout.strip()))
    except Exception:
        pass
    return 0.0


def split_audio_into_chunks(
    audio_mp3: Path,
    chunks_dir: Path,
    max_bytes: int = GROQ_MAX_AUDIO_BYTES,
    chunk_seconds: int = GROQ_CHUNK_SECONDS,
) -> list[Path]:
    """Return ``[audio_mp3]`` if <= ``max_bytes`` else split into ``chunk_seconds`` MP3 parts."""
    if audio_mp3.stat().st_size <= max_bytes:
        return [audio_mp3]

    ffmpeg_exe = find_ffmpeg_binary()
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pattern = str((chunks_dir / "chunk_%03d.mp3").resolve())
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(audio_mp3.resolve()),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-c",
        "copy",
        pattern,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    chunks = sorted(p for p in chunks_dir.glob("chunk_*.mp3") if p.stat().st_size > 0)
    if proc.returncode != 0 or not chunks:
        stderr_tail = (proc.stderr or "").strip()[-400:]
        raise RuntimeError(
            f"FFmpeg audio chunking failed (exit {proc.returncode}): {stderr_tail}"
        )
    return chunks


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_groq_verbose_response(
    response: Any,
    offset_sec: float = 0.0,
    next_segment_id: int = 0,
) -> tuple[list[TranscriptSegment], list[WordTimestamp], str, float]:
    """Map Groq ``verbose_json`` payload into our segment + word models with offset applied."""
    raw_language = str(_get_field(response, "language", "") or "unknown").strip() or "unknown"
    raw_duration = float(_get_field(response, "duration", 0.0) or 0.0)
    raw_segments = _get_field(response, "segments", None) or []
    raw_words = _get_field(response, "words", None) or []

    parsed_words: list[WordTimestamp] = []
    for rw in raw_words:
        token = str(_get_field(rw, "word", "") or "").strip()
        if not token:
            continue
        w_start = round(max(0.0, float(_get_field(rw, "start", 0.0) or 0.0) + offset_sec), 3)
        w_end = round(max(w_start, float(_get_field(rw, "end", w_start) or 0.0) + offset_sec), 3)
        parsed_words.append(WordTimestamp(word=token, start=w_start, end=w_end, probability=1.0))

    parsed_segments: list[TranscriptSegment] = []
    seg_id = next_segment_id
    for rs in raw_segments:
        text = str(_get_field(rs, "text", "") or "").strip()
        s_start = round(max(0.0, float(_get_field(rs, "start", 0.0) or 0.0) + offset_sec), 3)
        s_end = round(max(s_start, float(_get_field(rs, "end", s_start) or 0.0) + offset_sec), 3)
        if not text:
            continue
        parsed_segments.append(
            TranscriptSegment(
                id=seg_id,
                start=s_start,
                end=s_end,
                text=text,
                words=[],
            )
        )
        seg_id += 1

    # Fallback if API returned text/words without segments
    if not parsed_segments:
        full_text = str(_get_field(response, "text", "") or "").strip()
        if full_text or parsed_words:
            s_start = parsed_words[0].start if parsed_words else round(offset_sec, 3)
            s_end = (
                parsed_words[-1].end
                if parsed_words
                else round(offset_sec + max(0.0, raw_duration), 3)
            )
            parsed_segments.append(
                TranscriptSegment(
                    id=seg_id,
                    start=s_start,
                    end=max(s_start, s_end),
                    text=full_text or " ".join(w.word for w in parsed_words),
                    words=list(parsed_words),
                )
            )
    elif parsed_words:
        # Attach each top-level Groq word to its matching (or nearest) segment
        seg_idx = 0
        last_idx = len(parsed_segments) - 1
        for wt in parsed_words:
            w_mid = 0.5 * (wt.start + wt.end)
            while seg_idx < last_idx and w_mid > parsed_segments[seg_idx].end + 0.05:
                seg_idx += 1
            parsed_segments[seg_idx].words.append(wt)

    if raw_duration <= 0.0:
        if parsed_segments:
            raw_duration = max(0.0, parsed_segments[-1].end - offset_sec)
        elif parsed_words:
            raw_duration = max(0.0, parsed_words[-1].end - offset_sec)

    return parsed_segments, parsed_words, raw_language, raw_duration


def _call_groq_transcription_with_fallback(
    client: Any,
    chunk_path: Path,
    primary_model: str,
    language: Optional[str] = None,
) -> tuple[Any, str]:
    """Call Groq Whisper and retry once with ``whisper-large-v3`` on 413/429 quota errors."""
    model_candidates = [primary_model]
    if primary_model != GROQ_FALLBACK_MODEL:
        model_candidates.append(GROQ_FALLBACK_MODEL)

    audio_bytes = chunk_path.read_bytes()
    last_quota_exc: Exception | None = None
    for idx, model_name in enumerate(model_candidates):
        create_kwargs: dict[str, Any] = {
            "file": (chunk_path.name, audio_bytes),
            "model": model_name,
            "response_format": "verbose_json",
            "timestamp_granularities": ["word", "segment"],
        }
        if language:
            create_kwargs["language"] = language

        try:
            response = client.audio.transcriptions.create(**create_kwargs)
            return response, model_name
        except Exception as exc:
            if not is_groq_quota_error(exc):
                raise
            last_quota_exc = exc
            if idx + 1 < len(model_candidates):
                next_model = model_candidates[idx + 1]
                print(
                    f"  [GROQ][WARN] Model '{model_name}' hit 413/429 quota; "
                    f"retrying slice once with '{next_model}'..."
                )
                continue

    raise GroqQuotaExhaustedError(
        f"Groq hourly audio quota reached across models {model_candidates}: {last_quota_exc}"
    ) from last_quota_exc


def transcribe_audio(
    audio_path: Path,
    model_size: Optional[str] = None,
    device: str = "auto",  # Kept for signature compatibility; Groq API runs in cloud.
    compute_type: Optional[str] = None,  # Kept for signature compatibility.
    language: Optional[str] = None,
    cache_path: Optional[Path] = None,
    use_cache: bool = True,
    force_recompute: bool = False,
    api_key: Optional[str] = None,
    groq_client: Any = None,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    max_slice_sec: float = MAX_AUDIO_SLICE_SEC,
    enforce_duration_cap: bool = True,
) -> TranscriptResult:
    """Transcribe a <=24-minute audio slice via Groq Whisper API with word timings.

    Respects Groq's 1800s/hr ASPH free-tier limit by capping every single run at
    ``MAX_AUDIO_SLICE_SEC`` (1440s), applying absolute source timestamp offsets,
    retrying once with ``whisper-large-v3`` on 413/429, and caching UTF-8 JSON.
    """
    del device, compute_type
    audio_resolved = audio_path.resolve()
    resolved_cache = (
        cache_path.resolve()
        if cache_path is not None
        else audio_resolved.parent / "transcript.json"
    )

    if use_cache and not force_recompute and resolved_cache.is_file():
        return load_transcript_cache(resolved_cache)

    if not audio_resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_resolved}")

    resolved_model = resolve_groq_whisper_model(model_size)
    client = groq_client
    if client is None:
        resolved_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        if not resolved_key or "PASTE_YOUR_" in resolved_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing or still a placeholder. "
                "Add GROQ_API_KEY to .env or clipforge_env.txt."
            )
        try:
            from groq import Groq  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("groq SDK is not installed. Run: pip install -r requirements.txt") from exc
        client = Groq(api_key=resolved_key)

    win_start = max(0.0, float(start_sec))
    source_dur = _probe_audio_duration_sec(audio_resolved)
    target_end: Optional[float] = float(end_sec) if end_sec is not None else (source_dur if source_dur > 0.0 else None)
    if target_end is not None and source_dur > 0.0:
        target_end = min(target_end, source_dur)

    if enforce_duration_cap and target_end is not None and (target_end - win_start) > max_slice_sec:
        target_end = round(win_start + max_slice_sec, 3)
        print(
            f"  [GROQ][INFO] Duration cap active: slicing audio window "
            f"{win_start:.1f}s-{target_end:.1f}s (max {int(max_slice_sec)}s/run under 1800s/hr ASPH)."
        )

    slice_dur: Optional[float] = (
        round(max(0.0, target_end - win_start), 3) if target_end is not None else None
    )
    use_full_extract = win_start <= 0.0 and (
        target_end is None or source_dur <= 0.0 or target_end >= source_dur - 0.5
    )

    all_segments: list[TranscriptSegment] = []
    all_words: list[WordTimestamp] = []
    detected_language = language or "unknown"
    cumulative_offset = round(win_start, 3)
    active_model_used = resolved_model

    with tempfile.TemporaryDirectory(prefix="clipforge_groq_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        mp3_out = tmp_root / "audio.mp3"
        if use_full_extract:
            compressed_mp3 = extract_compressed_mp3_for_groq(audio_resolved, mp3_out)
        else:
            compressed_mp3 = extract_audio_slice_mp3_for_groq(
                audio_resolved,
                mp3_out,
                start_sec=win_start,
                duration_sec=slice_dur,
            )
        mp3_mb = compressed_mp3.stat().st_size / (1024 * 1024)
        chunks = split_audio_into_chunks(compressed_mp3, tmp_root / "chunks")
        win_label = (
            f"{win_start:.0f}s-{target_end:.0f}s"
            if target_end is not None
            else f"{win_start:.0f}s-end"
        )
        print(
            f"  [GROQ] Model={resolved_model} | Window={win_label} | "
            f"Audio={mp3_mb:.2f} MB | Chunks={len(chunks)}"
        )

        for idx, chunk_path in enumerate(chunks, start=1):
            response, model_used = _call_groq_transcription_with_fallback(
                client=client,
                chunk_path=chunk_path,
                primary_model=active_model_used,
                language=language,
            )
            active_model_used = model_used
            chunk_segs, chunk_words, chunk_lang, resp_dur = parse_groq_verbose_response(
                response=response,
                offset_sec=cumulative_offset,
                next_segment_id=len(all_segments),
            )
            all_segments.extend(chunk_segs)
            all_words.extend(chunk_words)
            if idx == 1 and chunk_lang != "unknown":
                detected_language = chunk_lang

            probed_dur = _probe_audio_duration_sec(chunk_path)
            chunk_dur = probed_dur if probed_dur > 0.0 else resp_dur
            cumulative_offset = round(cumulative_offset + max(0.0, chunk_dur), 3)

    if cumulative_offset <= win_start and all_segments:
        cumulative_offset = all_segments[-1].end
    if target_end is not None:
        cumulative_offset = max(cumulative_offset, round(target_end, 3))
    if cumulative_offset <= 0.0:
        raise RuntimeError(f"Groq transcription produced zero duration for: {audio_resolved}")

    result = TranscriptResult(
        language=detected_language,
        language_probability=1.0,
        duration_sec=round(cumulative_offset, 3),
        model_used=active_model_used,
        device_used="groq_api",
        compute_type_used="cloud",
        segments=all_segments,
        words=all_words,
    )

    if use_cache:
        save_transcript_cache(result, resolved_cache)
    return result
