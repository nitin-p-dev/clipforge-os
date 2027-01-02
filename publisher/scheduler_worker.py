"""Phase 4+ scheduled multi-platform publisher (IST peak slots + head-of-line safe)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from core.config import Settings, get_settings
from publisher.facebook_uploader import publish_facebook_reel
from publisher.instagram_uploader import publish_instagram_reel
from publisher.supabase_bridge import (
    PLATFORM_COLUMN_MAP,
    PlatformName,
    QueueRecord,
    SupabaseBridge,
    get_ist_tz,
    ist_day_start_utc,
)
from publisher.youtube_uploader import upload_youtube_short

PublisherFn = Callable[[QueueRecord, Settings], str]
DEFAULT_FETCH_BATCH_SIZE = 25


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


def is_within_ist_publish_window(
    now_utc: datetime,
    start_hour_ist: int = 12,
    end_hour_ist: int = 23,
) -> bool:
    """Return True if ``now_utc`` falls inside [start_hour_ist:00, end_hour_ist:59] IST."""
    hour_ist = now_utc.astimezone(get_ist_tz()).hour
    if start_hour_ist <= end_hour_ist:
        return start_hour_ist <= hour_ist <= end_hour_ist
    return hour_ist >= start_hour_ist or hour_ist <= end_hour_ist


def _env_truthy(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _count_today_ist(bridge: Any, platform: PlatformName, now_utc: datetime) -> int:
    """Call bridge.count_published_today with optional now_utc (compatible with test fakes)."""
    try:
        return int(bridge.count_published_today(platform, now_utc=now_utc))
    except TypeError:
        return int(bridge.count_published_today(platform))


def _fmt_ist(dt: Optional[datetime]) -> str:
    if dt is None:
        return "none"
    return dt.astimezone(get_ist_tz()).strftime("%Y-%m-%d %H:%M IST")


def _print_no_due_diagnostics(
    bridge: Any,
    max_retries: int,
    grace_minutes: int,
    now_utc: datetime,
    override_reason: Optional[str] = None,
) -> None:
    if not hasattr(bridge, "get_publish_diagnostics"):
        if override_reason:
            print(f"[DIAG] grace_window=+{grace_minutes}m | reason={override_reason}")
        return
    try:
        diag = bridge.get_publish_diagnostics(
            max_retries=max_retries,
            grace_minutes=grace_minutes,
            now_utc=now_utc,
        )
        print(
            f"[DIAG] total_pending={diag['total_pending']} | "
            f"earliest_pending_id={diag['earliest_pending_id'] or 'none'} | "
            f"earliest_pending_at={_fmt_ist(diag['earliest_pending_at'])} | "
            f"last_published_at={_fmt_ist(diag['last_published_at'])} | "
            f"grace_window=+{diag['grace_minutes']}m | "
            f"reason={override_reason or diag['reason']}"
        )
    except Exception as exc:
        print(f"[DIAG][WARN] Could not fetch queue diagnostics: {exc}")


def run_scheduler_cycle(
    settings: Optional[Settings] = None,
    dry_run: bool = False,
    max_per_run: int = 1,
    max_retries: int = 3,
    bridge: Optional[SupabaseBridge] = None,
    publisher_overrides: Optional[dict[PlatformName, PublisherFn]] = None,
    target_clip_id: Optional[str] = None,
    force_outside_window: bool = False,
    now_utc: Optional[datetime] = None,
    fetch_batch_size: int = DEFAULT_FETCH_BATCH_SIZE,
    enforce_spacing: bool = True,
) -> dict[str, Any]:
    """Execute one scheduled publishing cycle with IST window guard, grace lookahead, spacing guard & FIFO scan."""
    cfg = settings or get_settings(reload=True)
    ref_now = now_utc or datetime.now(timezone.utc)
    now_ist = ref_now.astimezone(get_ist_tz())
    enabled_platforms = cfg.enabled_platforms()
    window_start = cfg.publish_window_start_ist
    window_end = cfg.publish_window_end_ist
    grace_minutes = max(0, int(cfg.due_grace_minutes))
    interval_hours = max(1, int(cfg.post_interval_hours or cfg.default_post_interval_hours or 2))
    min_spacing_minutes = max(0, interval_hours * 60 - grace_minutes)
    bypass_window = force_outside_window or _env_truthy("FORCE_PUBLISH_OUTSIDE_WINDOW")

    print("=" * 72)
    print("ClipForge-OS AutoPost Scheduler Worker")
    print(f"Mode              : {'DRY-RUN' if dry_run else 'LIVE'}")
    print(f"Current Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}")
    print(
        f"Publish Window    : {window_start:02d}:00-{window_end:02d}:59 IST "
        f"({'BYPASSED' if bypass_window else 'ENFORCED'})"
    )
    print(f"Due Grace Window  : +{grace_minutes}m | Min Spacing: {min_spacing_minutes}m")
    print(f"Enabled Platforms : {', '.join(enabled_platforms) or 'none'}")
    print(f"Max Per Run       : {max_per_run}")
    print(f"Daily Cap/Platform: {cfg.max_daily_posts_per_platform} (IST calendar day)")
    print("=" * 72)

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "enabled_platforms": enabled_platforms,
        "fetched": 0,
        "processed_eligible": 0,
        "deferred_clips": [],
        "window_deferred": False,
        "spacing_deferred": False,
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

    if not bypass_window and not is_within_ist_publish_window(
        ref_now, start_hour_ist=window_start, end_hour_ist=window_end
    ):
        summary["window_deferred"] = True
        print(
            f"[DEFER] Current time {now_ist.strftime('%H:%M IST')} is outside "
            f"publishing window ({window_start:02d}:00-{window_end:02d}:59 IST). "
            "Skipping publish (set FORCE_PUBLISH_OUTSIDE_WINDOW=true to override)."
        )
        return summary

    active_bridge = bridge or SupabaseBridge(cfg)
    publishers = _default_publishers()
    if publisher_overrides:
        publishers.update(publisher_overrides)

    if target_clip_id is not None:
        one = active_bridge.fetch_clip_by_id(target_clip_id)
        due_clips = [one] if one is not None else []
    else:
        if enforce_spacing and min_spacing_minutes > 0 and hasattr(active_bridge, "get_last_published_at"):
            last_pub = active_bridge.get_last_published_at()
            if last_pub is not None:
                elapsed_min = (ref_now - last_pub).total_seconds() / 60.0
                if elapsed_min < min_spacing_minutes:
                    summary["spacing_deferred"] = True
                    reason = (
                        f"last clip published {int(round(elapsed_min))}m ago "
                        f"(< min spacing {min_spacing_minutes}m)"
                    )
                    print("[INFO] No due clips ready to publish right now.")
                    _print_no_due_diagnostics(
                        active_bridge, max_retries, grace_minutes, ref_now, override_reason=reason
                    )
                    return summary

        scan_limit = max(fetch_batch_size, max_per_run * 5)
        try:
            due_clips = active_bridge.fetch_due_clips(
                limit=scan_limit,
                max_retries=max_retries,
                grace_minutes=grace_minutes,
                now_utc=ref_now,
            )
        except TypeError:
            try:
                due_clips = active_bridge.fetch_due_clips(
                    limit=scan_limit, max_retries=max_retries, now_utc=ref_now
                )
            except TypeError:
                due_clips = active_bridge.fetch_due_clips(limit=scan_limit, max_retries=max_retries)

    summary["fetched"] = len(due_clips)
    if not due_clips:
        print("[INFO] No due clips ready to publish right now.")
        _print_no_due_diagnostics(active_bridge, max_retries, grace_minutes, ref_now)
        return summary

    ist_reset_str = ist_day_start_utc(ref_now).astimezone(get_ist_tz()).strftime(
        "%Y-%m-%d %H:%M IST"
    )
    daily_counts: dict[str, int] = {}
    for platform in enabled_platforms:
        daily_counts[platform] = _count_today_ist(active_bridge, platform, ref_now)  # type: ignore[arg-type]
        print(
            f"[INFO] {platform}: {daily_counts[platform]}/{cfg.max_daily_posts_per_platform} "
            f"published since {ist_reset_str}."
        )

    processed_eligible = 0
    for clip in due_clips:
        if all(
            daily_counts[p] >= cfg.max_daily_posts_per_platform for p in enabled_platforms
        ):
            print("[INFO] All enabled platforms have reached their daily cap; stopping early.")
            break

        # Capture whether storage is guaranteed live before platforms run in this cycle.
        clip_had_active_pending = any(
            getattr(clip, status_col) == "PENDING"
            for status_col, _ in PLATFORM_COLUMN_MAP.values()
        )

        # Evaluate eligibility BEFORE counting against MAX_PER_RUN (prevents head-of-line blocking).
        pending_for_clip: list[tuple[PlatformName, bool]] = []
        for platform_raw in enabled_platforms:
            platform: PlatformName = platform_raw  # type: ignore[assignment]
            plat_status = _platform_status(clip, platform)
            if plat_status == "PENDING":
                pending_for_clip.append((platform, False))
            elif plat_status == "SKIPPED" and clip_had_active_pending:
                pending_for_clip.append((platform, True))

        eligible_platforms = [
            (plat, promoted)
            for plat, promoted in pending_for_clip
            if daily_counts[plat] < cfg.max_daily_posts_per_platform
        ]
        capped_platforms = [
            plat
            for plat, _ in pending_for_clip
            if daily_counts[plat] >= cfg.max_daily_posts_per_platform
        ]

        if not eligible_platforms:
            if capped_platforms:
                for plat in capped_platforms:
                    summary["skipped_daily_limit"].append(f"{clip.id}:{plat}")
                summary["deferred_clips"].append(clip.id)
                print(
                    f"\n[DEFER] {clip.id} | '{clip.title}' — remaining pending platform(s) "
                    f"[{', '.join(capped_platforms)}] at daily cap; continuing to next clip."
                )
            else:
                print(f"\n[SKIP] {clip.id} | '{clip.title}' — no enabled platforms pending.")
                if target_clip_id is not None:
                    refreshed = active_bridge.fetch_clip_by_id(clip.id) or clip
                    try:
                        removed = active_bridge.cleanup_storage_if_complete(refreshed)
                        if removed:
                            summary["cleaned_up"].append(refreshed.storage_path)
                            print(
                                f"  [CLEANUP] Deleted {refreshed.storage_path} from Supabase Storage."
                            )
                    except Exception as exc:
                        summary["errors"].append(f"{refreshed.id}:cleanup: {exc}")
                        print(f"  [WARN] Storage cleanup failed: {exc}")
            continue

        processed_eligible += 1
        summary["processed_eligible"] = processed_eligible
        print(f"\n[CLIP] {clip.id} | '{clip.title}' | retry_count={clip.retry_count}")
        current_row = clip

        for plat in capped_platforms:
            msg = f"{plat} daily cap reached ({daily_counts[plat]}/{cfg.max_daily_posts_per_platform})"
            print(f"  [SKIP] {msg}")
            summary["skipped_daily_limit"].append(f"{clip.id}:{plat}")

        for platform, promoted in eligible_platforms:
            if promoted:
                print(
                    f"  [INFO] {platform} is enabled; promoting previously SKIPPED clip {current_row.id}."
                )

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

        if processed_eligible >= max_per_run:
            break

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
        help="Maximum number of eligible due clips to attempt per run (default: 1).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts before marking a platform FAILED (default: 3).",
    )
    parser.add_argument(
        "--force-window",
        action="store_true",
        help="Bypass the IST publishing window guard (e.g. for manual testing).",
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
        force_outside_window=args.force_window,
    )
    if result["errors"] and not result["published"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
