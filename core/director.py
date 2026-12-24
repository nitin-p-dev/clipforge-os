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
    ClipMood,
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

# v2 Silence-Gap & Punchline-Safe Pacing Constants
START_SILENCE_GAP_SEC = 0.30
END_SILENCE_GAP_SEC = 0.35
START_PRE_ROLL_SEC = 0.12
END_TAIL_BUFFER_SEC = 0.25
END_GRACE_BEYOND_TARGET_SEC = 6.0

HOOK_SAFE_ZONE_SEC = 3.0
PUNCHLINE_SAFE_ZONE_SEC = 6.0
MAX_BROLL_CUTS_PER_CLIP = 3
MIN_BROLL_DURATION_SEC = 2.0
MAX_BROLL_DURATION_SEC = 3.0

_LEGACY_MOOD_MAP: dict[str, ClipMood] = {
    "comedy": "comedy",
    "energetic": "energetic",
    "dramatic": "dramatic",
    "podcast": "podcast",
    "intense": "energetic",
    "motivational": "energetic",
    "dark": "dramatic",
    "chill": "podcast",
}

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
        description="Seconds from clip start (>= 3.0s and <= clip_duration - 6.0s - duration).",
    )
    duration: float = Field(
        ...,
        description="Short cutaway length strictly between 2.0 and 3.0 seconds.",
    )
    search_query: str = Field(
        ...,
        description="2-3 concrete literal ENGLISH visual words for Pixabay (no abstract words).",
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
    mood: ClipMood = Field(
        ...,
        description="Primary clip mood: comedy, energetic, dramatic, or podcast.",
    )
    bgm_mood: ClipMood = Field(
        ...,
        description="Background music mood matching mood (comedy, energetic, dramatic, podcast).",
    )
    broll_cuts: list[_GeminiBRollCut] = Field(
        ...,
        description="Max 2-3 punchline-safe literal B-roll cuts (2.0-3.0s each, setup only).",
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
    exhausted: bool = Field(
        default=False,
        description=(
            "Set true ONLY if no strong unused non-overlapping moments remain "
            "outside excluded_ranges."
        ),
    )
    clips: list[_GeminiClipCandidate] = Field(default_factory=list)


_DIRECTOR_SYSTEM_PROMPT = """You are ClipForge-OS v2 Viral Director, an elite short-form editor specializing in Hindi, Hinglish, and English comedy, stand-up, roasting, and high-retention podcast clips (Instagram Reels, YouTube Shorts, Facebook Reels).

Analyze the timestamped transcript excerpt and select ONLY complete, laugh-out-loud or deeply engaging self-contained moments.

STRICT NARRATIVE & EDITING RULES:
1. COMPLETE NARRATIVE ARC (NON-NEGOTIABLE):
   - Every clip MUST deliver a complete arc: Hook -> Setup -> Punchline / Full Answer -> Natural Reaction/Pause.
   - NEVER start mid-thought, mid-sentence, or mid-answer.
   - NEVER end before the punchline, comeback, roast, or full answer lands completely.
   - Prioritize sharp comedic timing, witty comebacks, roasting, relatable Indian/global stories, and high-retention tension over filler chatter or slow intros.
2. DURATION: Strictly between 30 and 115 seconds (NEVER over 120 seconds).
   - Use exact absolute timestamps in seconds from the provided transcript lines.
3. HOOK TITLE (`hook_title`): Punchy, curiosity-driving headline for the top banner. MAXIMUM 8 WORDS.
4. MOOD (`mood` & `bgm_mood`): Choose EXACTLY ONE from:
   - "comedy" (stand-up, jokes, roasting, witty banter, funny stories)
   - "energetic" (high-energy motivation, hype moments, rapid insights)
   - "dramatic" (intense revelations, suspense, emotional stories, hot takes)
   - "podcast" (thoughtful conversation, calm Q&A, storytelling)
5. PUNCHLINE-SAFE, LITERAL B-ROLL (`broll_cuts`):
   - MAX 2 to 3 short cutaways per clip (2.0s to 3.0s each). Fewer literal cuts beat distracting filler!
   - Place B-roll ONLY during setup/explanation when a concrete visual noun or action is literally mentioned.
   - FORBIDDEN ZONES: NEVER place B-roll in the first 3.0 seconds (hook) OR the final 6.0 seconds (punchline/reaction). The speaker's facial expressions MUST stay visible!
   - `search_query` MUST be 2-3 concrete literal ENGLISH visual keywords for Pixabay (e.g., "traffic jam cars", "counting cash", "person typing laptop", "coffee cup pouring"), EVEN IF the spoken transcript is Hindi or Hinglish! Avoid abstract words like "success", "mindset", "funny", "viral", "life", "attitude".
6. SOUND EFFECTS (`sfx_cues`):
   - Strategic, light, non-spammy (roughly 1 cue every 8-14 seconds; never drown a punchline!).
   - `whoosh` on B-roll transitions, `pop` on key numbers/facts, `riser`/`boom` on big reveals, `glitch` on sharp pattern interrupts.
7. METADATA: Honest `virality_score` (1-100), engaging `caption_text`, and 3-6 relevant `hashtags` (leading `#`).
8. Output STRICT JSON matching the requested schema only."""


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


def _is_sentence_start(ordered: list[WordTimestamp], idx: int) -> bool:
    """True if word ``idx`` begins after punctuation or a >=0.30s silence pause."""
    if idx <= 0:
        return True
    prev_word = ordered[idx - 1]
    gap = ordered[idx].start - prev_word.end
    return _ends_sentence(prev_word.word) or gap >= START_SILENCE_GAP_SEC


def _is_sentence_end(ordered: list[WordTimestamp], idx: int) -> bool:
    """True if word ``idx`` ends on sentence punctuation or precedes a >=0.35s pause."""
    if idx >= len(ordered) - 1:
        return True
    curr_word = ordered[idx]
    gap = ordered[idx + 1].start - curr_word.end
    return _ends_sentence(curr_word.word) or gap >= END_SILENCE_GAP_SEC


def _apply_start_preroll(ordered: list[WordTimestamp], start_idx: int) -> float:
    """Apply -0.12s breathing pre-roll without clipping the previous word."""
    raw = ordered[start_idx].start - START_PRE_ROLL_SEC
    if start_idx > 0:
        prev_end = ordered[start_idx - 1].end
        if raw < prev_end + 0.01:
            return round(max(0.0, min(ordered[start_idx].start, prev_end + 0.01)), 3)
    return round(max(0.0, raw), 3)


def _apply_end_tail(
    ordered: list[WordTimestamp],
    end_idx: int,
    upper_bound: float,
) -> float:
    """Apply +0.25s tail buffer so punchlines/answers never clip abruptly."""
    raw = min(upper_bound, ordered[end_idx].end + END_TAIL_BUFFER_SEC)
    if end_idx + 1 < len(ordered):
        next_start = ordered[end_idx + 1].start
        if next_start > ordered[end_idx].end and raw > next_start - 0.02:
            raw = max(ordered[end_idx].end, next_start - 0.02)
    return round(min(upper_bound, raw), 3)


def snap_clip_to_word_boundaries(
    start_sec: float,
    end_sec: float,
    words: list[WordTimestamp],
    min_duration_sec: float = DIRECTOR_MIN_CLIP_SEC,
    max_duration_sec: float = MAX_CLIP_DURATION_SEC,
    source_duration_sec: Optional[float] = None,
) -> tuple[float, float]:
    """Snap clip boundaries to real silence-gap & punctuation sentence boundaries.

    - Start snap: nearest sentence start (after ``.?!।`` or silence >= 0.30s) with
      a ``-0.12s`` pre-roll breathing buffer.
    - End snap: extends up to ``+6.0s`` grace beyond target if mid-sentence so the
      speaker finishes the punchline/answer (``.?!।`` or silence >= 0.35s), adding
      a ``+0.25s`` tail buffer.
    """
    upper_bound = (
        float(source_duration_sec)
        if source_duration_sec is not None and source_duration_sec > 0
        else (words[-1].end + END_TAIL_BUFFER_SEC if words else max(end_sec, min_duration_sec))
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

    # --- Start Snap (sentence punctuation or silence gap >= 0.30s) ---
    sent_starts = [i for i in range(len(ordered)) if _is_sentence_start(ordered, i)]
    local_starts = [i for i in sent_starts if abs(ordered[i].start - clamped_start) <= 8.0]
    pool_starts = local_starts or sent_starts

    start_idx = min(
        pool_starts,
        key=lambda i: abs(ordered[i].start - clamped_start)
        + (0.25 if ordered[i].start > clamped_start else 0.0),
    )
    snapped_start = _apply_start_preroll(ordered, start_idx)

    # --- End Snap (extend up to +6.0s grace to complete punchline/answer) ---
    sent_ends = [i for i in range(start_idx, len(ordered)) if _is_sentence_end(ordered, i)]
    valid_sent_ends = [
        i
        for i in sent_ends
        if min_duration_sec
        <= (_apply_end_tail(ordered, i, upper_bound) - snapped_start)
        <= max_duration_sec
    ]

    # Prefer a complete sentence/pause ending AT or just AFTER clamped_end (<= +6.0s grace).
    forward_grace = [
        i
        for i in valid_sent_ends
        if (clamped_end - 0.35) <= ordered[i].end <= (clamped_end + END_GRACE_BEYOND_TARGET_SEC)
    ]
    if forward_grace:
        end_idx = forward_grace[0]
    elif valid_sent_ends:
        end_idx = min(valid_sent_ends, key=lambda i: abs(ordered[i].end - clamped_end))
    else:
        # Fallback if transcript has no valid sentence boundary inside [min, max]
        candidates = [
            i
            for i in range(start_idx, len(ordered))
            if min_duration_sec
            <= (_apply_end_tail(ordered, i, upper_bound) - snapped_start)
            <= max_duration_sec
        ]
        if candidates:
            end_idx = min(candidates, key=lambda i: abs(ordered[i].end - clamped_end))
        else:
            end_idx = min(
                range(start_idx, len(ordered)),
                key=lambda i: abs(ordered[i].end - clamped_end),
            )

    snapped_end = _apply_end_tail(ordered, end_idx, upper_bound)

    # Final safety guard on duration bounds along sentence boundaries first.
    while end_idx > start_idx and (snapped_end - snapped_start) > max_duration_sec:
        earlier_ends = [i for i in sent_ends if i < end_idx]
        end_idx = earlier_ends[-1] if earlier_ends else (end_idx - 1)
        snapped_end = _apply_end_tail(ordered, end_idx, upper_bound)

    if (snapped_end - snapped_start) < min_duration_sec:
        later_ends = [
            i
            for i in sent_ends
            if i > end_idx
            and (_apply_end_tail(ordered, i, upper_bound) - snapped_start) <= max_duration_sec
        ]
        for cand_end in later_ends:
            cand_val = _apply_end_tail(ordered, cand_end, upper_bound)
            end_idx = cand_end
            snapped_end = cand_val
            if (snapped_end - snapped_start) >= min_duration_sec:
                break

    while end_idx + 1 < len(ordered) and (snapped_end - snapped_start) < min_duration_sec:
        next_val = _apply_end_tail(ordered, end_idx + 1, upper_bound)
        if (next_val - snapped_start) > max_duration_sec:
            break
        end_idx += 1
        snapped_end = next_val

    while start_idx > 0 and (snapped_end - snapped_start) < min_duration_sec:
        earlier_starts = [i for i in sent_starts if i < start_idx]
        cand_start = earlier_starts[-1] if earlier_starts else (start_idx - 1)
        cand_val = _apply_start_preroll(ordered, cand_start)
        if (snapped_end - cand_val) > max_duration_sec:
            break
        start_idx = cand_start
        snapped_start = cand_val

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
    """Shift cues post-snap and enforce punchline-safe literal B-roll guardrails.

    v2 B-roll guardrails:
    - Duration strictly capped to [2.0s, 3.0s]
    - Forbidden in first 3.0s (hook) and final 6.0s (punchline/reaction)
    - Maximum 3 non-overlapping cutaways per clip
    """
    shift = orig_start - snapped_start
    latest_allowed_end = snapped_duration - PUNCHLINE_SAFE_ZONE_SEC

    cleaned_broll: list[BRollCut] = []
    sorted_raw_broll = sorted(
        raw_broll,
        key=lambda item: float(item.get("start_offset", 0.0)),
    )
    prev_end = HOOK_SAFE_ZONE_SEC
    for item in sorted_raw_broll:
        if len(cleaned_broll) >= MAX_BROLL_CUTS_PER_CLIP:
            break
        query = " ".join(str(item.get("search_query", "")).split())
        if len(query) < 2:
            continue
        offset = round(float(item.get("start_offset", 0.0)) + shift, 3)
        dur = max(
            MIN_BROLL_DURATION_SEC,
            min(MAX_BROLL_DURATION_SEC, round(float(item.get("duration", 2.5)), 3)),
        )
        # Never intrude on the first 3.0s hook or overlap previous cut
        if offset < HOOK_SAFE_ZONE_SEC:
            continue
        if offset < prev_end:
            offset = round(prev_end, 3)
        # Never intrude on the final 6.0s punchline / reaction zone
        if offset + dur > latest_allowed_end:
            continue
        transition = str(item.get("transition", "crossfade")).strip()
        cleaned_broll.append(
            BRollCut(
                start_offset=offset,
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

    raw_mood = str(raw_clip.get("mood") or raw_clip.get("bgm_mood") or "podcast").strip().lower()
    normalized_mood: ClipMood = _LEGACY_MOOD_MAP.get(raw_mood, "podcast")

    return ClipPlan(
        clip_id=_slug_clip_id(clip_index, hook_title),
        start_sec=snapped_start,
        end_sec=snapped_end,
        duration_sec=snapped_duration,
        virality_score=score,
        hook_title=hook_title,
        caption_text=str(raw_clip.get("caption_text", "")).strip(),
        hashtags=list(raw_clip.get("hashtags") or []),
        mood=normalized_mood,
        bgm_mood=normalized_mood,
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


def filter_overlapping_excluded_ranges(
    candidates: list[ClipPlan],
    excluded_ranges: Optional[list[list[float]]],
    max_overlap_sec: float = 5.0,
    max_overlap_ratio: float = 0.15,
) -> list[ClipPlan]:
    """Hard post-filter rejecting any clip overlapping excluded_ranges by >5s or >15%."""
    if not excluded_ranges:
        return list(candidates)

    parsed_ranges: list[tuple[float, float]] = []
    for rng in excluded_ranges:
        if len(rng) >= 2:
            lo, hi = float(rng[0]), float(rng[1])
            if hi > lo:
                parsed_ranges.append((lo, hi))
    if not parsed_ranges:
        return list(candidates)

    kept: list[ClipPlan] = []
    for clip in candidates:
        clip_dur = max(0.001, clip.end_sec - clip.start_sec)
        rejected = False
        for ex_start, ex_end in parsed_ranges:
            overlap = min(clip.end_sec, ex_end) - max(clip.start_sec, ex_start)
            if overlap > 0.0:
                if overlap > max_overlap_sec or (overlap / clip_dur) > max_overlap_ratio:
                    rejected = True
                    break
        if not rejected:
            kept.append(clip)
    return kept


def _format_excluded_ranges_prompt(excluded_ranges: Optional[list[list[float]]]) -> str:
    if not excluded_ranges:
        return ""
    valid = [f"[{float(r[0]):.1f}s - {float(r[1]):.1f}s]" for r in excluded_ranges if len(r) >= 2]
    if not valid:
        return ""
    return (
        "ALREADY USED / EXCLUDED RANGES (STRICTLY DO NOT REUSE OR OVERLAP THESE WINDOWS):\n"
        + ", ".join(valid)
        + "\nIf NO strong new unused arcs remain outside these windows, return "
        '{"exhausted": true, "clips": []}.\n\n'
    )


def _parse_and_validate_chunk_response(
    raw_text: str,
    chunk_words: list[WordTimestamp],
    source_duration_sec: float,
    min_clip_sec: float,
) -> tuple[list[ClipPlan], bool]:
    cleaned = _strip_json_fences(raw_text)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("Gemini JSON root must be an object.")
    exhausted_flag = bool(payload.get("exhausted", False))
    raw_clips = payload.get("clips")
    if not isinstance(raw_clips, list):
        raise ValueError("Gemini JSON must contain a 'clips' list.")
    if not raw_clips:
        if exhausted_flag:
            return [], True
        raise ValueError("Gemini JSON returned empty 'clips' without exhausted=true.")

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
        if exhausted_flag:
            return [], True
        raise ValueError("No valid clips passed schema validation: " + "; ".join(errors))
    return validated, exhausted_flag


def _request_chunk_candidates(
    client: Any,
    model_name: str,
    chunk: TranscriptChunk,
    source_title: str,
    source_duration_sec: float,
    target_candidates: int,
    min_clip_sec: float,
    language: str,
    excluded_ranges: Optional[list[list[float]]] = None,
) -> tuple[list[ClipPlan], bool]:
    """Call Gemini for one chunk with 1 automatic JSON repair/retry pass."""
    chunk_span = chunk.end_sec - chunk.start_sec
    chunk_words: list[WordTimestamp] = []
    for seg in chunk.segments:
        chunk_words.extend(seg.words)

    # Filter excluded ranges relevant to this chunk window for clarity
    chunk_excluded = [
        r
        for r in (excluded_ranges or [])
        if len(r) >= 2 and float(r[1]) > chunk.start_sec and float(r[0]) < chunk.end_sec
    ]
    excluded_block = _format_excluded_ranges_prompt(chunk_excluded)

    prompt = (
        f"Source video title: {source_title}\n"
        f"Detected spoken language: {language}\n"
        f"Total video duration: {source_duration_sec:.2f}s\n"
        f"Analyzing chunk #{chunk.index + 1}: {chunk.start_sec:.2f}s to "
        f"{chunk.end_sec:.2f}s ({chunk_span:.1f}s)\n\n"
        f"{excluded_block}"
        f"Select up to {target_candidates} best non-overlapping complete-arc viral clips "
        f"(Hook -> Setup -> Punchline/Full Answer -> Reaction) within this window "
        f"(each strictly {int(min_clip_sec)}-{int(MAX_CLIP_DURATION_SEC)}s).\n"
        f"Remember: hook_title <= {MAX_HOOK_WORDS} words, mood in "
        f"(comedy|energetic|dramatic|podcast), max 2-3 literal English broll_cuts "
        f"(2.0-3.0s each, NEVER in first 3s or final 6s).\n\n"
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
            f"- Return JSON object with keys 'exhausted' (bool) and 'clips' (list).\n"
            f"- Each clip duration MUST be strictly {min_clip_sec:.0f}-{MAX_CLIP_DURATION_SEC:.0f}s.\n"
            f"- Each hook_title MUST have AT MOST {MAX_HOOK_WORDS} words.\n"
            f"- All broll_cuts must be non-overlapping English Pixabay queries (2.0-3.0s each).\n"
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


def direct_clips_with_exhaustion(
    transcript: TranscriptResult,
    source_title: str,
    source_duration_sec: float,
    max_clips: int = 5,
    excluded_ranges: Optional[list[list[float]]] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> tuple[list[ClipPlan], bool]:
    """Select unused high-retention clips and return ``(clips, is_exhausted)``."""
    if max_clips < 1:
        raise ValueError("max_clips must be >= 1.")
    if source_duration_sec < MIN_CLIP_DURATION_SEC:
        return [], True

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
        return [], True

    from google import genai

    client = genai.Client(api_key=resolved_key)
    candidates_per_chunk = (
        max_clips if len(chunks) == 1 else max(2, min(5, max_clips))
    )

    all_candidates: list[ClipPlan] = []
    chunk_errors: list[str] = []
    any_exhausted_flag = False
    chunks_run = 0
    exhausted_chunks = 0

    for chunk in chunks:
        if (chunk.end_sec - chunk.start_sec) < min_clip_sec:
            continue
        chunks_run += 1
        try:
            chunk_clips, chunk_exhausted = _request_chunk_candidates(
                client=client,
                model_name=resolved_model,
                chunk=chunk,
                source_title=source_title,
                source_duration_sec=source_duration_sec,
                target_candidates=candidates_per_chunk,
                min_clip_sec=min_clip_sec,
                language=transcript.language,
                excluded_ranges=excluded_ranges,
            )
            if chunk_exhausted:
                exhausted_chunks += 1
                any_exhausted_flag = True
            all_candidates.extend(chunk_clips)
        except Exception as exc:
            chunk_errors.append(f"chunk[{chunk.index}]: {exc}")

    if not all_candidates and chunk_errors and not any_exhausted_flag:
        raise RuntimeError(
            "Gemini director failed to produce any valid clips: "
            + "; ".join(chunk_errors)
        )

    # Hard Python post-filter rejecting any overlap >5s or >15% with excluded_ranges
    unused_candidates = filter_overlapping_excluded_ranges(
        all_candidates,
        excluded_ranges=excluded_ranges,
    )
    selected_clips = deduplicate_and_rank_clips(unused_candidates, max_clips=max_clips)

    all_chunks_flagged = chunks_run > 0 and exhausted_chunks >= chunks_run
    is_exhausted = (len(selected_clips) == 0) or all_chunks_flagged or (
        any_exhausted_flag and len(selected_clips) < max_clips
    )
    return selected_clips, is_exhausted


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
    excluded_ranges: Optional[list[list[float]]] = None,
) -> ClipManifest:
    """Analyze transcript via Gemini (chunked for long videos) and save ClipManifest."""
    if source_duration_sec < MIN_CLIP_DURATION_SEC:
        raise ValueError(
            f"Source video duration ({source_duration_sec:.1f}s) is shorter than "
            f"the minimum allowed clip duration ({MIN_CLIP_DURATION_SEC:.0f}s)."
        )

    selected_clips, _is_exhausted = direct_clips_with_exhaustion(
        transcript=transcript,
        source_title=source_title,
        source_duration_sec=source_duration_sec,
        max_clips=max_clips,
        excluded_ranges=excluded_ranges,
        api_key=api_key,
        model_name=model_name,
    )
    if not selected_clips:
        raise RuntimeError(
            "Source video exhausted: no new unused clips remain outside excluded_ranges."
        )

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
