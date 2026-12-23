"""Phase 4 scheduled multi-platform publishing worker for GitHub Actions Cron."""

from __future__ import annotations

import argparse
from typing import Any, Optional

from core.config import Settings, get_settings


def run_scheduler_cycle(
    settings: Optional[Settings] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one 24/7 cron publishing pass across all enabled platforms.

    Phase 4 implementation details:
    - Loads ``Settings`` from GitHub Secrets / ``.env`` and validates credentials
      for every enabled platform (``ENABLE_YOUTUBE``, ``ENABLE_INSTAGRAM``,
      ``ENABLE_FACEBOOK``).
    - Checks ``SupabaseBridge.count_published_today(platform)`` against
      ``settings.max_daily_posts_per_platform`` before fetching due queue items.
    - For each due clip where ``scheduled_at <= now()``:
      - Instagram Reels: passes ``public_video_url`` directly to Meta Graph API.
      - YouTube Shorts / Facebook Reels: downloads temporary MP4 to a ``pathlib.Path``
        temp directory only when needed and deletes the local temp file afterward.
      - Updates ``yt_status`` / ``ig_status`` / ``fb_status`` via
        ``SupabaseBridge.mark_platform_result``.
    - Calls ``SupabaseBridge.cleanup_completed_clip_storage(clip_id)`` so the MP4
      is auto-deleted from Supabase ``clips`` storage ONLY after all enabled
      platforms have published (or been skipped).
    """
    raise NotImplementedError("Implemented in Phase 4")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m publisher.scheduler_worker",
        description="ClipForge-OS scheduled multi-platform auto-publisher.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate scheduler settings without publishing clips.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint invoked by .github/workflows/autopost.yml."""
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    run_scheduler_cycle(settings=settings, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
