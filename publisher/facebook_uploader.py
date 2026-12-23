"""Phase 4 Facebook Page Reels publisher via Meta Graph API."""

from __future__ import annotations

from pathlib import Path

from core.config import Settings


def publish_facebook_reel(
    video_source: str | Path,
    description: str,
    hashtags: list[str],
    settings: Settings,
) -> str:
    """Publish a Reel to a Facebook Page using the Graph API Reels endpoints.

    Phase 4 implementation details:
    - Step 1: ``POST /{FB_PAGE_ID}/video_reels`` with ``upload_phase=start`` to
      obtain a ``video_id`` and upload session.
    - Step 2: Uploads either a remote ``file_url`` (Supabase ``public_video_url``)
      or binary MP4 stream from ``pathlib.Path`` to ``rupload.facebook.com``.
    - Step 3: ``POST /{FB_PAGE_ID}/video_reels`` with ``upload_phase=finish``,
      ``video_state=PUBLISHED``, and formatted description, returning ``fb_video_id``.
    """
    raise NotImplementedError("Implemented in Phase 4")
