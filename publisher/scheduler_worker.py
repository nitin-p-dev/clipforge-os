"""Phase 4 24/7 cron scheduler worker publishing due clips across IG, YT, and FB."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Optional

from core.config import Settings, get_settings
from publisher.facebook_uploader import publish_facebook_reel
from publisher.instagram_uploader import publish_instagram_reel
from publisher.supabase_bridge import (
    PLATFORM_COLUMN_MAP,
    PlatformName,
    QueueRecord,
    SupabaseBridge,
)
from publisher.youtube_uploader import upload_youtube_short

PublisherFn = Callable[[QueueRecord, Settings], str]


def _default_publishers() -> dict[PlatformName, PublisherFn]:
    return {
        "instagram": lambda rec, cfg: publish_instagram_reel(
            public_video_url=rec.public_video_url,
            caption=rec.caption,
            hashtags=rec.hashtags,
            settings=cfg,
        ),
        "youtube": lambda rec, cfg: upload_youtube_short(
            video_path=rec.public_video_url,
            title=rec.title,
            description=rec.caption,
            hashtags=rec.hashtags,
            settings=cfg,
        ),
        "facebook": lambda rec, cfg: publish_facebook_reel(
            video_source=rec.public_video_url,
            description=rec.caption,
            hashtags=rec.hashtags,
            settings=cfg,
        ),
    }


def _platform_status(record: QueueRecord, platform: PlatformName) -> str:
    status_col, _ = PLATFORM_COLUMN_MAP[platform]
    return str(getattr(record, status_col))


def run_scheduler_cycle(
    settings: Optional[Settings] = None,
    dry_run: bool = False,
    max_per_run: int = 1,
    max_retries: int = 3,
    bridge: Optional[SupabaseBridge] = None,
    publisher_overrides: Optional[dict[PlatformName, PublisherFn]] = None,
    target_clip_id: Optional[str] = None,
) -> dict[str, Any]:
    """Execute one scheduled publishing cycle with daily caps, retries, and cleanup."""
    cfg = settings or get_settings(reload=True)
    enabled_platforms = cfg.enabled_platforms()
    print("=" * 72)
    print("ClipForge-OS AutoPost Scheduler Worker")
    print(f"Mode              : {'DRY-RUN' if dry_run else 'LIVE'}")
    print(f"Enabled Platforms : {', '.join(enabled_platforms) or 'none'}")
    print(f"Max Per Run       : {max_per_run}")
    print(f"Daily Cap/Platform: {cfg.max_daily_posts_per_platform}")
    print("=" * 72)

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "enabled_platforms": enabled_platforms,
        "fetched": 0,
        "published": {},
        "failed": {},
        "skipped_daily_limit": [],
        "cleaned_up": [],
        "errors": [],
    }

    if not enabled_platforms:
        print("[SKIP] No platforms enabled (ENABLE_INSTAGRAM/YOUTUBE/FACEBOOK all false).")
        return summary

    if dry_run:
        missing = cfg.missing_publisher_keys()
        if missing:
            print(f"[WARN] Missing credentials for enabled platforms: {', '.join(missing)}")
        else:
            print("[PASS] All credentials present for enabled platforms.")
        return summary

    active_bridge = bridge or SupabaseBridge(cfg)
    publishers = _default_publishers()
    if publisher_overrides:
        publishers.update(publisher_overrides)

    if target_clip_id is not None:
        one = active_bridge.fetch_clip_by_id(target_clip_id)
        due_clips = [one] if one is not None else []
    else:
        due_clips = active_bridge.fetch_due_clips(limit=max_per_run, max_retries=max_retries)

    summary["fetched"] = len(due_clips)
    if not due_clips:
        print("[INFO] No due clips ready to publish right now.")
        return summary

    daily_counts: dict[str, int] = {}
    for platform in enabled_platforms:
        daily_counts[platform] = active_bridge.count_published_today(platform)  # type: ignore[arg-type]
        print(
            f"[INFO] {platform}: {daily_counts[platform]}/{cfg.max_daily_posts_per_platform} "
            "published in last 24h."
        )

    for clip in due_clips:
        print(f"\n[CLIP] {clip.id} | '{clip.title}' | retry_count={clip.retry_count}")
        current_row = clip
        # Capture whether storage is guaranteed live before platforms run in this cycle.
        clip_had_active_pending = any(
            getattr(clip, status_col) == "PENDING"
            for status_col, _ in PLATFORM_COLUMN_MAP.values()
        )

        for platform_raw in enabled_platforms:
            platform: PlatformName = platform_raw  # type: ignore[assignment]
            plat_status = _platform_status(current_row, platform)
            if plat_status == "PENDING":
                pass
            elif plat_status == "SKIPPED" and clip_had_active_pending:
                print(
                    f"  [INFO] {platform} is enabled; promoting previously SKIPPED clip {current_row.id}."
                )
            else:
                continue

            if daily_counts[platform] >= cfg.max_daily_posts_per_platform:
                msg = f"{platform} daily cap reached ({daily_counts[platform]}/{cfg.max_daily_posts_per_platform})"
                print(f"  [SKIP] {msg}")
                summary["skipped_daily_limit"].append(f"{clip.id}:{platform}")
                continue

            try:
                remote_id = publishers[platform](current_row, cfg)
                current_row = active_bridge.update_clip_status(
                    clip_id=current_row.id,
                    platform=platform,
                    status="PUBLISHED",
                    remote_id=remote_id,
                )
                daily_counts[platform] += 1
                summary["published"].setdefault(clip.id, {})[platform] = remote_id
                print(f"  [PASS] {platform} PUBLISHED (id={remote_id})")
            except Exception as exc:
                err_text = str(exc)
                next_retry = current_row.retry_count + 1
                # Keep PENDING until retries are exhausted so next cron wake-up retries cleanly.
                next_status = "FAILED" if next_retry >= max_retries else "PENDING"
                current_row = active_bridge.update_clip_status(
                    clip_id=current_row.id,
                    platform=platform,
                    status=next_status,
                    error_message=err_text,
                    increment_retry=True,
                )
                summary["failed"].setdefault(clip.id, {})[platform] = next_status
                summary["errors"].append(f"{clip.id}:{platform}: {err_text}")
                print(
                    f"  [FAIL] {platform} error (status={next_status}, retry={next_retry}/{max_retries}): "
                    f"{err_text}"
                )

        # Auto-delete MP4 from Supabase Storage once ALL active platforms complete.
        refreshed = active_bridge.fetch_clip_by_id(current_row.id) or current_row
        try:
            removed = active_bridge.cleanup_storage_if_complete(refreshed)
            if removed:
                summary["cleaned_up"].append(refreshed.storage_path)
                print(f"  [CLEANUP] Deleted {refreshed.storage_path} from Supabase Storage.")
            else:
                print(
                    f"  [KEEP] Storage retained (statuses: "
                    f"IG={refreshed.ig_status}, YT={refreshed.yt_status}, FB={refreshed.fb_status})."
                )
        except Exception as exc:
            summary["errors"].append(f"{refreshed.id}:cleanup: {exc}")
            print(f"  [WARN] Storage cleanup failed: {exc}")

    print("=" * 72)
    return summary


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
    parser.add_argument(
        "--max-per-run",
        type=int,
        default=1,
        help="Maximum number of due clips to process per cron run (default: 1).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts before marking a platform FAILED (default: 3).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint invoked by .github/workflows/autopost.yml."""
    args = _build_parser().parse_args(argv)
    if args.max_per_run < 1:
        print("[ERROR] --max-per-run must be >= 1.", file=sys.stderr)
        return 2

    settings = get_settings(reload=True)
    result = run_scheduler_cycle(
        settings=settings,
        dry_run=args.dry_run,
        max_per_run=args.max_per_run,
        max_retries=max(1, args.max_retries),
    )
    if result["errors"] and not result["published"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
