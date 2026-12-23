"""Phase 2 Gemini AI Viral Clip Director with chunking, snapping, and strict validation."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError

from core.config import is_configured_value
from core.models import (
    MAX_CLIP_DURATION_SEC,
    MAX_HOOK_WORDS,
    MIN_CLIP_DURATION_SEC,
    BGMMood,
    BRollCut,
    BRollTransition,
    ClipManifest,
    ClipPlan,
    SFXCue,
    SFXType,
    TransformConfig,
)
from core.transcribe import TranscriptResult, TranscriptSegment, WordTimestamp

DIRECTOR_MIN_CLIP_SEC = 30.0
DEFAULT_CHUNK_DURATION_SEC = 1200.0  # ~20 minutes
DEFAULT_CHUNK_OVERLAP_SEC = 120.0  # 2-minute overlap avoids splitting viral moments
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)

_SENTENCE_END_CHARS = (".", "?", "!", "\u0964")  # Includes Devanagari danda


class TranscriptChunk(BaseModel):
    """Overlapping slice of a long transcript preserving absolute source timestamps."""

    index: int = Field(..., ge=0)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)

    def render_prompt_text(self) -> str:
        """Render timestamped transcript lines with exact seconds for Gemini."""
        lines: list[str] = []
        for seg in self.segments:
            text = " ".join(seg.text.split())
            if not text:
                continue
            lines.append(f"[{seg.start:.2f}s - {seg.end:.2f}s] {text}")
        return "\n".join(lines)


class _GeminiBRollCut(BaseModel):
    start_offset: float = Field(
        ...,
        description="Seconds from clip start when B-roll appears.",
    )
    duration: float = Field(
        ...,
        description="B-roll length between 2.0 and 3.5 seconds.",
    )
    search_query: str = Field(
        ...,
        description="Simple 2-4 word concrete English stock video search query for Pixabay.",
    )
    transition: BRollTransition = Field(
        default="crossfade",
        description="Visual transition into the B-roll clip.",
    )


class _GeminiSFXCue(BaseModel):
    timestamp_offset: float = Field(
        ...,
        description="Seconds from clip start when the sound effect plays.",
    )
    sfx_type: SFXType = Field(
        ...,
        description="whoosh=B-roll transition, pop=number/fact, riser/boom=reveal, glitch=interrupt.",
    )
    volume_db: float = Field(
        default=-9.0,
        description="Gain in dB between -18 and -4.",
    )


class _GeminiClipCandidate(BaseModel):
    start_sec: float = Field(..., description="Absolute start timestamp in seconds.")
    end_sec: float = Field(..., description="Absolute end timestamp in seconds.")
    virality_score: int = Field(..., description="Predicted virality score from 1 to 100.")
    hook_title: str = Field(..., description="Punchy top-banner hook headline, MAX 8 WORDS.")
    caption_text: str = Field(..., description="Engaging short-form social post caption.")
    hashtags: list[str] = Field(
        ...,
        description="3 to 6 relevant hashtags starting with #.",
    )
    bgm_mood: BGMMood = Field(..., description="Background music mood track selector.")
    broll_cuts: list[_GeminiBRollCut] = Field(
        ...,
        description="Frequent transformative B-roll cuts every 5-8 seconds (2.0-3.5s each).",
    )
    sfx_cues: list[_GeminiSFXCue] = Field(
        ...,
        description="Strategic non-spammy SFX cues synced to transitions and reveals.",
    )
    reasoning: str = Field(
        ...,
        description="Brief rationale for hook strength and retention potential.",
    )


class _GeminiDirectorResponse(BaseModel):
    clips: list[_GeminiClipCandidate]


_DIRECTOR_SYSTEM_PROMPT = """You are ClipForge-OS Viral Director, an expert short-form video editor specializing in high-retention, monetization-safe vertical clips (YouTube Shorts, Instagram Reels, Facebook Reels).

Analyze the timestamped transcript excerpt and identify the strongest self-contained viral clips.

STRICT RULES:
1. DURATION: Every clip MUST be strictly between 30 and 115 seconds (NEVER over 120 seconds).
   - Start with a scroll-stopping hook, contrarian claim, dramatic question, or intense curiosity gap.
   - End on a complete sentence, clear takeaway, or punchline. Never cut mid-thought.
   - Use exact absolute timestamps in seconds from the transcript lines provided.
2. HOOK TITLE (`hook_title`): Punchy, curiosity-driving headline for the top banner. MAXIMUM 8 WORDS.
3. TRANSFORMATIVE B-ROLL (`broll_cuts`):
   - Insert frequent B-roll interrupts EVERY 5 to 8 seconds throughout the clip.
   - Each B-roll cut MUST last between 2.0 and 3.5 seconds and MUST NOT overlap another cut.
   - `start_offset` is relative to clip start (`0.0` <= `start_offset`, `start_offset + duration <= clip_duration`).
   - CRITICAL: `search_query` MUST ALWAYS be simple, concrete ENGLISH keywords (2-4 words) for Pixabay Video API (e.g., "stock market chart", "person typing laptop", "city traffic night", "counting cash money"), EVEN IF the spoken transcript is in Hindi or Hinglish!
4. SOUND EFFECTS (`sfx_cues`):
   - Keep cues strategic and non-spammy (roughly 1 cue every 6-12 seconds).
   - Use `whoosh` on key B-roll transitions, `pop` on stats/numbers/facts, `riser` or `boom` on big reveals, and `glitch` on sharp pattern interrupts.
   - `timestamp_offset` is relative to clip start (`0.0 <= timestamp_offset < clip_duration`).
5. METADATA:
   - Assign `virality_score` (1-100) honestly based on hook, emotional charge, novelty, and payoff.
   - Choose `bgm_mood` from: intense, podcast, dark, chill, motivational.
   - Write an engaging `caption_text` and 3-6 relevant `hashtags` (with leading `#`).
6. Output STRICT JSON matching the requested schema only."""


def chunk_transcript(
    transcript: TranscriptResult,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    overlap_sec: float = DEFAULT_CHUNK_OVERLAP_SEC,
) -> list[TranscriptChunk]:
    """Split long transcripts (up to 3+ hours) into overlapping ~20-minute windows."""
    if chunk_duration_sec <= 0:
        raise ValueError("chunk_duration_sec must be > 0.")
    if overlap_sec < 0 or overlap_sec >= chunk_duration_sec:
        raise ValueError("overlap_sec must satisfy 0 <= overlap_sec < chunk_duration_sec.")

    total_duration = transcript.duration_sec
    if not transcript.segments:
        return []

    if total_duration <= chunk_duration_sec:
        return [
            TranscriptChunk(
                index=0,
                start_sec=0.0,
                end_sec=round(total_duration, 3),
                segments=list(transcript.segments),
            )
        ]

    step = chunk_duration_sec - overlap_sec
    chunks: list[TranscriptChunk] = []
    window_start = 0.0
    idx = 0

    while window_start < total_duration:
        window_end = min(total_duration, window_start + chunk_duration_sec)
        seg_slice = [
            seg
            for seg in transcript.segments
            if seg.end > window_start and seg.start < window_end
        ]
        if seg_slice:
            chunks.append(
                TranscriptChunk(
                    index=idx,
                    start_sec=round(window_start, 3),
                    end_sec=round(window_end, 3),
                    segments=seg_slice,
                )
            )
            idx += 1
        if window_end >= total_duration:
            break
        window_start += step

    return chunks


def _ends_sentence(word: str) -> bool:
    stripped = word.strip().rstrip("\"'”’)]}")
    return bool(stripped) and stripped.endswith(_SENTENCE_END_CHARS)


def snap_clip_to_word_boundaries(
    start_sec: float,
    end_sec: float,
    words: list[WordTimestamp],
    min_duration_sec: float = DIRECTOR_MIN_CLIP_SEC,
    max_duration_sec: float = MAX_CLIP_DURATION_SEC,
    source_duration_sec: Optional[float] = None,
) -> tuple[float, float]:
    """Snap clip boundaries to exact word timings so speech never cuts mid-word."""
    upper_bound = (
        float(source_duration_sec)
        if source_duration_sec is not None and source_duration_sec > 0
        else (words[-1].end if words else max(end_sec, min_duration_sec))
    )
    clamped_start = max(0.0, min(float(start_sec), upper_bound))
    clamped_end = max(clamped_start, min(float(end_sec), upper_bound))

    if not words:
        span = clamped_end - clamped_start
        if span < min_duration_sec and upper_bound >= min_duration_sec:
            clamped_end = min(upper_bound, clamped_start + min_duration_sec)
            if clamped_end - clamped_start < min_duration_sec:
                clamped_start = max(0.0, clamped_end - min_duration_sec)
        elif span > max_duration_sec:
            clamped_end = clamped_start + max_duration_sec
        return round(clamped_start, 3), round(clamped_end, 3)

    ordered = sorted(words, key=lambda w: (w.start, w.end))

    # Snap start to nearest word start.
    start_idx = min(
        range(len(ordered)),
        key=lambda i: abs(ordered[i].start - clamped_start),
    )
    snapped_start = ordered[start_idx].start

    # Snap end to nearest word end, gently favoring sentence punctuation within +/- 1.5s.
    def _end_cost(idx: int) -> float:
        dist = abs(ordered[idx].end - clamped_end)
        bonus = -0.6 if (_ends_sentence(ordered[idx].word) and dist <= 1.5) else 0.0
        return dist + bonus

    end_idx = min(
        range(start_idx, len(ordered)),
        key=_end_cost,
    )
    snapped_end = ordered[end_idx].end

    # Ensure snapped end never exceeds source duration when words exist slightly past probe.
    while end_idx > start_idx and snapped_end > upper_bound:
        end_idx -= 1
        snapped_end = ordered[end_idx].end

    # Enforce maximum clip duration by pulling end_idx backward.
    while end_idx > start_idx and (snapped_end - snapped_start) > max_duration_sec:
        end_idx -= 1
        snapped_end = ordered[end_idx].end

    # Prefer ending on sentence punctuation inside the tail window if still within bounds.
    if (snapped_end - snapped_start) > min_duration_sec:
        tail_candidates = [
            i
            for i in range(start_idx, end_idx + 1)
            if _ends_sentence(ordered[i].word)
            and min_duration_sec <= (ordered[i].end - snapped_start) <= max_duration_sec
            and (snapped_end - ordered[i].end) <= 4.0
        ]
        if tail_candidates:
            end_idx = tail_candidates[-1]
            snapped_end = ordered[end_idx].end

    # Enforce minimum duration by extending end_idx forward, then start_idx backward.
    while end_idx + 1 < len(ordered) and (snapped_end - snapped_start) < min_duration_sec:
        next_end = ordered[end_idx + 1].end
        if next_end > upper_bound or (next_end - snapped_start) > max_duration_sec:
            break
        end_idx += 1
        snapped_end = next_end

    while start_idx > 0 and (snapped_end - snapped_start) < min_duration_sec:
        prev_start = ordered[start_idx - 1].start
        if (snapped_end - prev_start) > max_duration_sec:
            break
        start_idx -= 1
        snapped_start = prev_start

    return round(max(0.0, snapped_start), 3), round(min(upper_bound, snapped_end), 3)


def _slug_clip_id(index: int, hook_title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", hook_title.lower()).strip("_")[:36]
    return f"clip_{index:02d}_{slug or 'segment'}"


def _align_cues_to_snapped_window(
    raw_broll: list[dict[str, Any]],
    raw_sfx: list[dict[str, Any]],
    orig_start: float,
    snapped_start: float,
    snapped_duration: float,
) -> tuple[list[BRollCut], list[SFXCue]]:
    """Shift B-roll/SFX offsets after snapping and enforce clean non-overlapping bounds."""
    shift = orig_start - snapped_start

    cleaned_broll: list[BRollCut] = []
    sorted_raw_broll = sorted(
        raw_broll,
        key=lambda item: float(item.get("start_offset", 0.0)),
    )
    prev_end = 0.0
    for item in sorted_raw_broll:
        query = " ".join(str(item.get("search_query", "")).split())
        if len(query) < 2:
            continue
        offset = round(float(item.get("start_offset", 0.0)) + shift, 3)
        dur = round(float(item.get("duration", 2.5)), 3)
        if offset < prev_end:
            offset = round(prev_end, 3)
        if offset >= snapped_duration - 0.5:
            continue
        dur = min(dur, round(snapped_duration - offset, 3), 15.0)
        if dur < 0.5:
            continue
        transition = str(item.get("transition", "crossfade")).strip()
        cleaned_broll.append(
            BRollCut(
                start_offset=max(0.0, offset),
                duration=dur,
                search_query=query[:120],
                transition=transition,  # type: ignore[arg-type]
            )
        )
        prev_end = offset + dur

    cleaned_sfx: list[SFXCue] = []
    for item in sorted(
        raw_sfx,
        key=lambda s: float(s.get("timestamp_offset", 0.0)),
    ):
        offset = round(float(item.get("timestamp_offset", 0.0)) + shift, 3)
        if offset < 0.0:
            offset = 0.0
        if offset >= snapped_duration - 0.05:
            continue
        vol = max(-40.0, min(6.0, float(item.get("volume_db", -9.0))))
        sfx_type = str(item.get("sfx_type", "whoosh")).strip()
        cleaned_sfx.append(
            SFXCue(
                timestamp_offset=offset,
                sfx_type=sfx_type,  # type: ignore[arg-type]
                volume_db=round(vol, 1),
            )
        )

    return cleaned_broll, cleaned_sfx


def deduplicate_and_rank_clips(
    candidates: list[ClipPlan],
    max_clips: int,
    overlap_threshold: float = 0.4,
) -> list[ClipPlan]:
    """Deduplicate overlapping candidates and select top ``max_clips`` by virality_score."""
    ranked = sorted(
        candidates,
        key=lambda c: (c.virality_score, len(c.broll_cuts), -(c.duration_sec or 0.0)),
        reverse=True,
    )

    selected: list[ClipPlan] = []
    for candidate in ranked:
        cand_dur = candidate.end_sec - candidate.start_sec
        is_duplicate = False
        for kept in selected:
            overlap = min(candidate.end_sec, kept.end_sec) - max(
                candidate.start_sec, kept.start_sec
            )
            if overlap > 0:
                min_dur = min(cand_dur, kept.end_sec - kept.start_sec)
                if min_dur > 0 and (overlap / min_dur) >= overlap_threshold:
                    is_duplicate = True
                    break
        if not is_duplicate:
            selected.append(candidate)
            if len(selected) >= max_clips:
                break

    final_clips: list[ClipPlan] = []
    for idx, clip in enumerate(selected, start=1):
        final_clips.append(
            clip.model_copy(update={"clip_id": _slug_clip_id(idx, clip.hook_title)})
        )
    return final_clips


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _normalize_candidate_to_clip_plan(
    raw_clip: dict[str, Any],
    words: list[WordTimestamp],
    source_duration_sec: float,
    min_clip_sec: float,
    clip_index: int,
) -> ClipPlan:
    """Snap timings, align cues, and strictly validate a candidate into ClipPlan."""
    orig_start = float(raw_clip["start_sec"])
    orig_end = float(raw_clip["end_sec"])

    snapped_start, snapped_end = snap_clip_to_word_boundaries(
        start_sec=orig_start,
        end_sec=orig_end,
        words=words,
        min_duration_sec=min_clip_sec,
        max_duration_sec=MAX_CLIP_DURATION_SEC,
        source_duration_sec=source_duration_sec,
    )
    snapped_duration = round(snapped_end - snapped_start, 3)

    broll_cuts, sfx_cues = _align_cues_to_snapped_window(
        raw_broll=list(raw_clip.get("broll_cuts") or []),
        raw_sfx=list(raw_clip.get("sfx_cues") or []),
        orig_start=orig_start,
        snapped_start=snapped_start,
        snapped_duration=snapped_duration,
    )

    hook_title = " ".join(str(raw_clip.get("hook_title", "")).split())
    score = int(raw_clip.get("virality_score", 70))
    score = max(1, min(100, score))

    return ClipPlan(
        clip_id=_slug_clip_id(clip_index, hook_title),
        start_sec=snapped_start,
        end_sec=snapped_end,
        duration_sec=snapped_duration,
        virality_score=score,
        hook_title=hook_title,
        caption_text=str(raw_clip.get("caption_text", "")).strip(),
        hashtags=list(raw_clip.get("hashtags") or []),
        bgm_mood=str(raw_clip.get("bgm_mood", "podcast")).strip(),  # type: ignore[arg-type]
        broll_cuts=broll_cuts,
        sfx_cues=sfx_cues,
        reasoning=str(raw_clip.get("reasoning", "")).strip()[:1000],
    )


def _is_transient_or_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "503",
            "429",
            "500",
            "504",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "OVERLOADED",
            "DEADLINE_EXCEEDED",
        )
    )


def _is_model_not_found_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg


def _call_gemini_structured(
    client: Any,
    model_name: str,
    prompt: str,
) -> str:
    """Invoke Gemini with strict structured JSON schema output, retry, and fallback."""
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=_DIRECTOR_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=_GeminiDirectorResponse,
        temperature=0.35,
    )

    candidate_models: list[str] = [model_name]
    for fallback in GEMINI_FALLBACK_MODELS:
        if fallback not in candidate_models:
            candidate_models.append(fallback)

    last_error: Exception | None = None
    for idx, candidate in enumerate(candidate_models):
        attempts = 2 if idx == 0 else 1
        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError(f"Gemini model '{candidate}' returned an empty body.")
                return str(text)
            except Exception as exc:
                last_error = exc
                if _is_model_not_found_error(exc):
                    break  # Skip immediately to next fallback model
                if _is_transient_or_unavailable_error(exc):
                    if attempt + 1 < attempts:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    break  # Move to next fallback model after transient retry
                raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("Gemini director failed before issuing a request.")


def _parse_and_validate_chunk_response(
    raw_text: str,
    chunk_words: list[WordTimestamp],
    source_duration_sec: float,
    min_clip_sec: float,
) -> list[ClipPlan]:
    cleaned = _strip_json_fences(raw_text)
    payload = json.loads(cleaned)
    raw_clips = payload.get("clips") if isinstance(payload, dict) else None
    if not isinstance(raw_clips, list) or not raw_clips:
        raise ValueError("Gemini JSON must contain a non-empty 'clips' list.")

    validated: list[ClipPlan] = []
    errors: list[str] = []
    for idx, raw_clip in enumerate(raw_clips, start=1):
        try:
            validated.append(
                _normalize_candidate_to_clip_plan(
                    raw_clip=raw_clip,
                    words=chunk_words,
                    source_duration_sec=source_duration_sec,
                    min_clip_sec=min_clip_sec,
                    clip_index=idx,
                )
            )
        except Exception as exc:
            errors.append(f"clips[{idx - 1}]: {exc}")

    if not validated:
        raise ValueError("No valid clips passed schema validation: " + "; ".join(errors))
    return validated


def _request_chunk_candidates(
    client: Any,
    model_name: str,
    chunk: TranscriptChunk,
    source_title: str,
    source_duration_sec: float,
    target_candidates: int,
    min_clip_sec: float,
    language: str,
) -> list[ClipPlan]:
    """Call Gemini for one chunk with 1 automatic JSON repair/retry pass."""
    chunk_span = chunk.end_sec - chunk.start_sec
    chunk_words: list[WordTimestamp] = []
    for seg in chunk.segments:
        chunk_words.extend(seg.words)

    prompt = (
        f"Source video title: {source_title}\n"
        f"Detected spoken language: {language}\n"
        f"Total video duration: {source_duration_sec:.2f}s\n"
        f"Analyzing chunk #{chunk.index + 1}: {chunk.start_sec:.2f}s to "
        f"{chunk.end_sec:.2f}s ({chunk_span:.1f}s)\n\n"
        f"Select up to {target_candidates} best non-overlapping viral clips within "
        f"this window (each strictly {int(min_clip_sec)}-{int(MAX_CLIP_DURATION_SEC)}s).\n"
        f"Remember: hook_title MUST be <= {MAX_HOOK_WORDS} words, and every "
        f"broll_cuts[].search_query MUST be simple concrete ENGLISH keywords "
        f"(2-4 words) for Pixabay Video API.\n\n"
        f"TIMESTAMPED TRANSCRIPT:\n{chunk.render_prompt_text()}"
    )

    raw_text = _call_gemini_structured(client=client, model_name=model_name, prompt=prompt)
    try:
        return _parse_and_validate_chunk_response(
            raw_text=raw_text,
            chunk_words=chunk_words,
            source_duration_sec=source_duration_sec,
            min_clip_sec=min_clip_sec,
        )
    except (json.JSONDecodeError, ValueError, KeyError, ValidationError) as first_err:
        repair_prompt = (
            "Your previous JSON output failed strict schema validation.\n"
            f"Validation error: {first_err}\n\n"
            f"Rules reminder:\n"
            f"- Return JSON object with key 'clips' containing 1-{target_candidates} clips.\n"
            f"- Each clip duration MUST be strictly {min_clip_sec:.0f}-{MAX_CLIP_DURATION_SEC:.0f}s.\n"
            f"- Each hook_title MUST have AT MOST {MAX_HOOK_WORDS} words.\n"
            f"- All broll_cuts must be non-overlapping English Pixabay queries (2.0-3.5s each).\n"
            f"- All sfx_cues timestamp_offset must be < clip duration.\n\n"
            f"Previous invalid output:\n{raw_text[:6000]}\n\n"
            "Return ONLY corrected valid JSON."
        )
        repaired_text = _call_gemini_structured(
            client=client,
            model_name=model_name,
            prompt=repair_prompt,
        )
        return _parse_and_validate_chunk_response(
            raw_text=repaired_text,
            chunk_words=chunk_words,
            source_duration_sec=source_duration_sec,
            min_clip_sec=min_clip_sec,
        )


def generate_clip_manifest(
    transcript: TranscriptResult,
    source_url: str,
    source_title: str,
    source_duration_sec: float,
    max_clips: int = 5,
    transform_config: Optional[TransformConfig] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    channel_name: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> ClipManifest:
    """Analyze transcript via Gemini (chunked for long videos) and save ClipManifest."""
    if max_clips < 1:
        raise ValueError("max_clips must be >= 1.")
    if source_duration_sec < MIN_CLIP_DURATION_SEC:
        raise ValueError(
            f"Source video duration ({source_duration_sec:.1f}s) is shorter than "
            f"the minimum allowed clip duration ({MIN_CLIP_DURATION_SEC:.0f}s)."
        )

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not is_configured_value(resolved_key):
        raise ValueError(
            "GEMINI_API_KEY is missing or still a placeholder. Configure .env or cloud secrets."
        )

    resolved_model = (
        (model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    )
    min_clip_sec = (
        DIRECTOR_MIN_CLIP_SEC
        if source_duration_sec >= DIRECTOR_MIN_CLIP_SEC
        else MIN_CLIP_DURATION_SEC
    )

    chunks = chunk_transcript(transcript)
    if not chunks:
        raise ValueError("Transcript contains no spoken segments to direct.")

    from google import genai

    client = genai.Client(api_key=resolved_key)
    candidates_per_chunk = (
        max_clips if len(chunks) == 1 else max(2, min(5, max_clips))
    )

    all_candidates: list[ClipPlan] = []
    chunk_errors: list[str] = []
    for chunk in chunks:
        if (chunk.end_sec - chunk.start_sec) < min_clip_sec:
            continue
        try:
            chunk_clips = _request_chunk_candidates(
                client=client,
                model_name=resolved_model,
                chunk=chunk,
                source_title=source_title,
                source_duration_sec=source_duration_sec,
                target_candidates=candidates_per_chunk,
                min_clip_sec=min_clip_sec,
                language=transcript.language,
            )
            all_candidates.extend(chunk_clips)
        except Exception as exc:
            chunk_errors.append(f"chunk[{chunk.index}]: {exc}")

    if not all_candidates:
        raise RuntimeError(
            "Gemini director failed to produce any valid clips: "
            + "; ".join(chunk_errors or ["no eligible chunks"])
        )

    selected_clips = deduplicate_and_rank_clips(all_candidates, max_clips=max_clips)
    manifest = ClipManifest(
        source_url=source_url,
        source_title=source_title,
        source_duration_sec=round(source_duration_sec, 3),
        channel_name=channel_name,
        transform_config=transform_config or TransformConfig(),
        clips=selected_clips,
    )

    if output_path is not None:
        resolved_out = output_path.resolve()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = resolved_out.with_suffix(".tmp.json")
        tmp_out.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_out.replace(resolved_out)

    return manifest
