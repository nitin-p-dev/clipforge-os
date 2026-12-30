"""Strict Pydantic v2 data contracts for ClipForge-OS clipping manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MIN_CLIP_DURATION_SEC = 25.0
MAX_CLIP_DURATION_SEC = 115.0
MAX_HOOK_WORDS = 8

ClipMood = Literal["comedy", "energetic", "dramatic", "podcast"]
BGMMood = Literal[
    "comedy",
    "energetic",
    "dramatic",
    "podcast",
    # Legacy v1 moods preserved for backwards compatibility
    "intense",
    "dark",
    "chill",
    "motivational",
]
SFXType = Literal["whoosh", "riser", "pop", "boom", "glitch"]
BRollTransition = Literal[
    "cut",
    "crossfade",
    "zoom_in",
    "zoom_out",
    "slide_left",
    "slide_right",
    "whip_pan",
    "flash",
]


class BRollCut(BaseModel):
    """Scheduled stock B-roll cutaway inside a rendered short clip."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    start_offset: float = Field(
        ...,
        ge=0.0,
        description="Start timestamp relative to the clip start (seconds).",
    )
    duration: float = Field(
        ...,
        ge=0.5,
        le=15.0,
        description="B-roll cutaway duration in seconds.",
    )
    search_query: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Concise stock video search query for Pixabay/Pexels.",
    )
    transition: BRollTransition = Field(
        default="crossfade",
        description="Transition style applied when entering the B-roll segment.",
    )


class SFXCue(BaseModel):
    """Contextual sound effect cue synced to clip pacing."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    timestamp_offset: float = Field(
        ...,
        ge=0.0,
        description="Timestamp relative to the clip start (seconds).",
    )
    sfx_type: SFXType = Field(
        ...,
        description="Sound effect category matching assets/sfx/ library.",
    )
    volume_db: float = Field(
        default=-8.0,
        ge=-40.0,
        le=6.0,
        description="Relative mixing gain in decibels.",
    )


class CaptionStyle(BaseModel):
    """ASS karaoke caption styling tailored for 9:16 vertical short-form video."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    font_name: str = Field(default="Montserrat ExtraBold", min_length=1, max_length=80)
    font_size: int = Field(default=64, ge=24, le=140)
    primary_color: str = Field(
        default="&H00FFFFFF",
        description="ASS primary text color (&HAABBGGRR).",
    )
    highlight_color: str = Field(
        default="&H0000FFFF",
        description="ASS active-word karaoke highlight color (&HAABBGGRR).",
    )
    outline_color: str = Field(
        default="&H00000000",
        description="ASS outline border color (&HAABBGGRR).",
    )
    outline_width: float = Field(default=4.0, ge=0.0, le=12.0)
    shadow_depth: float = Field(default=2.0, ge=0.0, le=10.0)
    max_words_per_line: int = Field(default=3, ge=1, le=6)
    alignment: int = Field(
        default=2,
        ge=1,
        le=9,
        description="ASS numpad alignment (2=bottom-center, 5=middle-center).",
    )
    margin_v: int = Field(
        default=380,
        ge=40,
        le=900,
        description="Vertical margin in pixels on a 1080x1920 canvas.",
    )
    uppercase: bool = Field(default=True)
    karaoke_mode: bool = Field(
        default=True,
        description="Enable word-by-word karaoke timing tags in generated .ass file.",
    )


class TransformConfig(BaseModel):
    """Configuration governing monetization-safe transformative rendering."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    target_width: int = Field(default=1080, ge=480, le=2160)
    target_height: int = Field(default=1920, ge=854, le=3840)
    fps: int = Field(default=30, ge=24, le=60)
    face_tracking_enabled: bool = Field(default=True)
    face_smoothing_window: float = Field(
        default=0.8,
        ge=0.1,
        le=5.0,
        description="Temporal smoothing window (seconds) for steady 9:16 panning.",
    )
    min_broll_coverage_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=0.85,
        description="Target minimum share of clip runtime covered by B-roll interrupts.",
    )
    bgm_ducking_threshold_db: float = Field(default=-26.0, ge=-60.0, le=-5.0)
    bgm_ducking_ratio: float = Field(default=6.0, ge=1.5, le=20.0)
    bgm_base_volume_db: float = Field(default=-16.0, ge=-40.0, le=0.0)
    allow_synthetic_bgm: bool = Field(
        default=False,
        description=(
            "Allow synthetic ambient fallback BGM on comedy/podcast clips when "
            "no real track exists in assets/bgm/."
        ),
    )
    hook_banner_enabled: bool = Field(default=True)
    hook_banner_duration_sec: float = Field(
        default=5.0,
        ge=0.0,
        le=120.0,
        description="Duration in seconds for top hook banner (0 keeps it persistent).",
    )
    watermark_text: str = Field(default="", max_length=60)
    caption_style: CaptionStyle = Field(default_factory=CaptionStyle)
    prefer_nvenc: bool = Field(
        default=False,
        description="Deprecated GPU flag kept for manifest compatibility (renderer uses CPU libx264).",
    )


class ClipPlan(BaseModel):
    """Single AI-directed short-form clip plan extracted from a long-form video."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    clip_id: str = Field(..., min_length=1, max_length=80)
    start_sec: float = Field(..., ge=0.0, description="Source video start timestamp (s).")
    end_sec: float = Field(..., gt=0.0, description="Source video end timestamp (s).")
    duration_sec: Optional[float] = Field(
        default=None,
        ge=MIN_CLIP_DURATION_SEC,
        le=MAX_CLIP_DURATION_SEC,
        description="Clip duration in seconds (strictly enforced between 25s and 115s).",
    )
    virality_score: int = Field(
        ...,
        ge=1,
        le=100,
        description="Predicted short-form retention/virality score (1-100).",
    )
    hook_title: str = Field(
        ...,
        min_length=3,
        max_length=100,
        description="Punchy top-banner hook headline (maximum 8 words).",
    )
    caption_text: str = Field(
        ...,
        min_length=5,
        max_length=2200,
        description="Social post caption body.",
    )
    hashtags: list[str] = Field(
        default_factory=list,
        max_length=15,
        description="Normalized hashtags starting with '#'.",
    )
    mood: ClipMood = Field(
        default="podcast",
        description="Content mood category for mood-matched BGM selection.",
    )
    bgm_mood: BGMMood = Field(
        default="podcast",
        description="Background music mood category (mirrors mood in v2).",
    )
    broll_cuts: list[BRollCut] = Field(
        default_factory=list,
        description="Non-overlapping transformative B-roll cutaways.",
    )
    sfx_cues: list[SFXCue] = Field(
        default_factory=list,
        description="Contextual sound effect cues synced to transitions/hooks.",
    )
    reasoning: str = Field(
        default="",
        max_length=1000,
        description="Director rationale for why this segment converts well.",
    )

    @field_validator("hook_title")
    @classmethod
    def validate_hook_word_count(cls, value: str) -> str:
        """Ensure hook_title is concise enough for a mobile top banner (<= 8 words)."""
        normalized = " ".join(value.split())
        words = normalized.split(" ")
        if not words or words == [""]:
            raise ValueError("hook_title cannot be empty.")
        if len(words) > MAX_HOOK_WORDS:
            raise ValueError(
                f"hook_title must have at most {MAX_HOOK_WORDS} words (got {len(words)})."
            )
        return normalized

    @field_validator("hashtags")
    @classmethod
    def normalize_hashtags(cls, tags: list[str]) -> list[str]:
        """Normalize hashtags to compact '#tag' tokens with no internal whitespace."""
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_tag in tags:
            cleaned = raw_tag.strip().lstrip("#").replace(" ", "")
            if not cleaned:
                raise ValueError("hashtags cannot contain empty entries.")
            token = f"#{cleaned}"
            lowered = token.lower()
            if lowered not in seen:
                seen.add(lowered)
                normalized.append(token)
        return normalized

    @model_validator(mode="after")
    def validate_timing_and_cues(self) -> ClipPlan:
        """Enforce 25-115s clip bounds and validate all relative B-roll and SFX offsets."""
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be strictly greater than start_sec.")

        computed_duration = round(self.end_sec - self.start_sec, 3)
        if not (MIN_CLIP_DURATION_SEC <= computed_duration <= MAX_CLIP_DURATION_SEC):
            raise ValueError(
                f"Clip duration must be between {MIN_CLIP_DURATION_SEC}s and "
                f"{MAX_CLIP_DURATION_SEC}s (never > 120s); got {computed_duration}s."
            )

        if self.duration_sec is None:
            self.duration_sec = computed_duration
        elif abs(self.duration_sec - computed_duration) > 0.5:
            raise ValueError(
                f"duration_sec ({self.duration_sec}s) does not match "
                f"end_sec - start_sec ({computed_duration}s)."
            )

        ordered_broll = sorted(self.broll_cuts, key=lambda cut: cut.start_offset)
        prev_end = 0.0
        for index, cut in enumerate(ordered_broll):
            cut_end = cut.start_offset + cut.duration
            if cut.start_offset >= computed_duration:
                raise ValueError(
                    f"broll_cuts[{index}].start_offset ({cut.start_offset}s) exceeds "
                    f"clip duration ({computed_duration}s)."
                )
            if cut_end > computed_duration + 0.05:
                raise ValueError(
                    f"broll_cuts[{index}] ends at {cut_end:.2f}s, exceeding clip "
                    f"duration ({computed_duration}s)."
                )
            if index > 0 and cut.start_offset < prev_end - 1e-6:
                raise ValueError(
                    f"broll_cuts[{index}] overlaps previous cutaway "
                    f"({cut.start_offset}s < {prev_end}s)."
                )
            prev_end = cut_end
        self.broll_cuts = ordered_broll

        for index, cue in enumerate(self.sfx_cues):
            if cue.timestamp_offset >= computed_duration:
                raise ValueError(
                    f"sfx_cues[{index}].timestamp_offset ({cue.timestamp_offset}s) "
                    f"exceeds clip duration ({computed_duration}s)."
                )
        self.sfx_cues = sorted(self.sfx_cues, key=lambda cue: cue.timestamp_offset)

        return self


class ClipManifest(BaseModel):
    """Top-level manifest emitted by core.director and consumed by renderer/publisher."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: str = Field(default="1.0.0", min_length=1, max_length=20)
    source_url: str = Field(..., min_length=5, max_length=2048)
    source_title: str = Field(..., min_length=1, max_length=300)
    source_duration_sec: float = Field(..., gt=0.0)
    channel_name: Optional[str] = Field(default=None, max_length=120)
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    transform_config: TransformConfig = Field(default_factory=TransformConfig)
    clips: list[ClipPlan] = Field(..., min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_clips_within_source(self) -> ClipManifest:
        """Ensure every planned clip fits inside the source video timeline."""
        for index, clip in enumerate(self.clips):
            if clip.end_sec > self.source_duration_sec + 0.5:
                raise ValueError(
                    f"clips[{index}].end_sec ({clip.end_sec}s) exceeds "
                    f"source_duration_sec ({self.source_duration_sec}s)."
                )
        return self
