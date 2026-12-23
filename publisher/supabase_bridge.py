"""Phase 4 Supabase Storage & PostgreSQL queue bridge for clips_queue."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from core.config import Settings
from core.models import ClipPlan

PlatformName = Literal["youtube", "instagram", "facebook"]
PlatformStatus = Literal["PENDING", "SKIPPED", "PUBLISHED", "FAILED"]


class QueueRecord(BaseModel):
    """Row representation mirroring public.clips_queue in supabase/schema.sql."""

    id: str
    source_url: str
    title: str
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    virality_score: int = Field(..., ge=1, le=100)
    duration_sec: float = Field(..., ge=25.0, le=115.0)
    storage_path: str
    public_video_url: str
    scheduled_at: datetime
    yt_status: PlatformStatus = "PENDING"
    ig_status: PlatformStatus = "PENDING"
    fb_status: PlatformStatus = "PENDING"
    yt_video_id: Optional[str] = None
    ig_media_id: Optional[str] = None
    fb_video_id: Optional[str] = None
    retry_count: int = Field(default=0, ge=0)
    error_log: Optional[str] = None
    created_at: datetime
    published_at: Optional[datetime] = None


class SupabaseBridge:
    """Client wrapper managing clip storage uploads and multi-platform queue state."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bucket = settings.supabase_bucket
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily initialize the Supabase service-role client.

        Phase 4 implementation details:
        - Instantiates ``supabase.create_client(supabase_url, supabase_service_key)``.
        - Validates both ``SUPABASE_URL`` and ``SUPABASE_SERVICE_KEY`` are populated.
        """
        raise NotImplementedError("Implemented in Phase 4")

    def upload_clip_video(self, local_path: Path, storage_path: str) -> str:
        """Upload a rendered MP4 clip to the public Supabase ``clips`` bucket.

        Phase 4 implementation details:
        - Reads ``local_path`` via ``pathlib.Path.read_bytes()`` and uploads with
          ``content-type: video/mp4`` and ``upsert: true``.
        - Resolves and returns the public HTTPS URL required by Instagram Reels
          and Facebook Reels Graph API pull-based ingestion.
        """
        raise NotImplementedError("Implemented in Phase 4")

    def enqueue_clip(
        self,
        plan: ClipPlan,
        source_url: str,
        storage_path: str,
        public_video_url: str,
        scheduled_at: datetime,
    ) -> QueueRecord:
        """Insert a rendered clip into ``public.clips_queue`` with staggered timing.

        Phase 4 implementation details:
        - Sets ``yt_status``, ``ig_status``, and ``fb_status`` to ``'PENDING'`` for
          platforms enabled in ``self.settings`` and ``'SKIPPED'`` for disabled ones.
        - Persists hook title, social caption, hashtags, virality_score, duration_sec,
          storage_path, and public_video_url.
        """
        raise NotImplementedError("Implemented in Phase 4")

    def fetch_due_clips(
        self,
        platform: PlatformName,
        limit: int = 4,
        max_retries: int = 3,
    ) -> list[QueueRecord]:
        """Query ``clips_queue`` for clips ready to publish on ``platform``.

        Phase 4 implementation details:
        - Filters ``scheduled_at <= now()``, ``<platform>_status = 'PENDING'``, and
          ``retry_count < max_retries``, ordered oldest ``scheduled_at`` first.
        """
        raise NotImplementedError("Implemented in Phase 4")

    def count_published_today(self, platform: PlatformName) -> int:
        """Count clips published today (UTC) on ``platform`` to enforce daily caps.

        Phase 4 implementation details:
        - Enforces ``settings.max_daily_posts_per_platform`` anti-spam limits across
          YouTube Shorts, Instagram Reels, and Facebook Reels.
        """
        raise NotImplementedError("Implemented in Phase 4")

    def mark_platform_result(
        self,
        clip_id: str,
        platform: PlatformName,
        status: PlatformStatus,
        remote_id: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Update platform delivery status, remote media ID, and retry counters.

        Phase 4 implementation details:
        - Updates ``<platform>_status`` and ``<platform>_video_id`` / ``ig_media_id``.
        - Increments ``retry_count`` and appends structured errors to ``error_log``
          when ``status == 'FAILED'``.
        - Sets ``published_at = now()`` once at least one platform succeeds.
        """
        raise NotImplementedError("Implemented in Phase 4")

    def cleanup_completed_clip_storage(self, clip_id: str) -> bool:
        """Delete the MP4 from Supabase Storage ONLY once all enabled platforms finish.

        Phase 4 implementation details:
        - Fetches the row for ``clip_id`` and verifies that every enabled platform
          (per ``self.settings``) is either ``'PUBLISHED'`` or ``'SKIPPED'``.
        - Never deletes the file while any enabled platform remains ``'PENDING'`` or
          eligible for retry after ``'FAILED'``.
        - Calls ``storage.from_(self.bucket).remove([record.storage_path])`` to keep
          within Supabase's 1GB free storage tier and returns ``True`` if removed.
        """
        raise NotImplementedError("Implemented in Phase 4")
