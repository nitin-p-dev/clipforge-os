"""Phase 4 Instagram Reels publisher via Meta Graph API."""

from __future__ import annotations

from core.config import Settings


def publish_instagram_reel(
    public_video_url: str,
    caption: str,
    hashtags: list[str],
    settings: Settings,
    share_to_feed: bool = True,
    poll_timeout_sec: int = 180,
) -> str:
    """Publish a Reel to Instagram using a public Supabase video URL.

    Phase 4 implementation details:
    - Step 1: ``POST /{IG_USER_ID}/media`` with ``media_type=REELS``,
      ``video_url=public_video_url``, formatted ``caption`` + ``hashtags``, and
      ``share_to_feed=true``.
    - Step 2: Polls ``GET /{creation_id}?fields=status_code`` with exponential
      backoff until ``FINISHED`` (or raises on ``ERROR`` / timeout).
    - Step 3: Calls ``POST /{IG_USER_ID}/media_publish`` and returns ``ig_media_id``.
    """
    raise NotImplementedError("Implemented in Phase 4")
