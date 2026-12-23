"""ClipForge-OS CLI entrypoint for clipping, rendering, and queue ingestion."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.config import Settings, get_settings
from core.director import generate_clip_manifest
from core.ingest import download_source_video
from core.models import ClipManifest
from core.transcribe import transcribe_audio


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description=(
            "ClipForge-OS: Transform long-form videos into scheduled, "
            "monetization-safe vertical shorts."
        ),
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Source YouTube/video URL to download, clip, and enqueue.",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=3,
        help="Maximum number of high-virality clips to generate (default: 3).",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=None,
        help=(
            "Hours between staggered scheduled_at slots "
            "(defaults to DEFAULT_POST_INTERVAL_HOURS)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate configuration and preview clip scheduling using the sample "
            "manifest without downloading, rendering, or writing to Supabase."
        ),
    )
    return parser


def _run_dry_run(
    settings: Settings,
    source_url: str | None,
    max_clips: int,
    interval_hours: int,
) -> int:
    """Validate settings + example manifest and print a dry-run schedule preview."""
    sample_manifest_path: Path = settings.paths.schemas_dir / "clip_manifest.example.json"
    manifest = ClipManifest.model_validate_json(
        sample_manifest_path.read_text(encoding="utf-8")
    )

    selected_clips = manifest.clips[:max_clips]
    now_utc = datetime.now(timezone.utc)
    enabled = settings.enabled_platforms() or ["none"]

    print("=" * 72)
    print("ClipForge-OS Dry-Run Preview")
    print("=" * 72)
    print(f"Source URL        : {source_url or manifest.source_url}")
    print(f"Max Clips         : {max_clips} (previewing {len(selected_clips)})")
    print(f"Interval Hours    : {interval_hours}h")
    print(f"Enabled Platforms : {', '.join(enabled)}")
    print(f"B-Roll Priority   : {' -> '.join(settings.broll_provider_priority())}")
    print(f"Supabase Bucket   : {settings.supabase_bucket}")
    print("-" * 72)

    for idx, clip in enumerate(selected_clips):
        slot = now_utc + timedelta(hours=idx * interval_hours)
        print(
            f"[{idx + 1}] {clip.clip_id} | {clip.duration_sec:.1f}s | "
            f"Score {clip.virality_score}/100 | Mood: {clip.bgm_mood}"
        )
        print(f"    Hook      : {clip.hook_title}")
        print(
            f"    Assets    : {len(clip.broll_cuts)} B-roll cuts, "
            f"{len(clip.sfx_cues)} SFX cues"
        )
        print(f"    Scheduled : {slot.isoformat()}")

    print("=" * 72)
    print("Dry run complete. Phase 2-4 modules will execute live rendering/upload.")
    return 0


def _run_live_pipeline(
    settings: Settings,
    source_url: str,
    max_clips: int,
    interval_hours: int,
) -> int:
    """Orchestrate Phase 2 ingest -> transcribe -> direct -> render -> enqueue."""
    missing = settings.missing_pipeline_keys()
    if missing:
        print(
            f"[ERROR] Missing required pipeline environment keys: {', '.join(missing)}. "
            "Configure .env or cloud secrets before running live mode.",
            file=sys.stderr,
        )
        return 1

    settings.paths.ensure_runtime_dirs()

    # Phase 2 entrypoints (implemented incrementally in Phases 2-4)
    source = download_source_video(url=source_url, output_dir=settings.paths.work_dir)
    transcript = transcribe_audio(audio_path=source.audio_path)
    manifest = generate_clip_manifest(
        transcript=transcript,
        source_url=source_url,
        source_title=source.title,
        source_duration_sec=source.duration_sec,
        max_clips=max_clips,
        api_key=settings.gemini_api_key,
    )
    print(f"Generated manifest with {len(manifest.clips)} clips (interval={interval_hours}h).")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.max_clips < 1:
        print("[ERROR] --max-clips must be >= 1.", file=sys.stderr)
        return 2

    settings = get_settings()
    interval_hours = (
        args.interval_hours
        if args.interval_hours is not None
        else settings.default_post_interval_hours
    )
    if interval_hours < 1:
        print("[ERROR] --interval-hours must be >= 1.", file=sys.stderr)
        return 2

    if args.dry_run:
        return _run_dry_run(
            settings=settings,
            source_url=args.url,
            max_clips=args.max_clips,
            interval_hours=interval_hours,
        )

    if not args.url:
        print(
            "[ERROR] --url is required unless --dry-run is specified.",
            file=sys.stderr,
        )
        return 2

    try:
        return _run_live_pipeline(
            settings=settings,
            source_url=args.url,
            max_clips=args.max_clips,
            interval_hours=interval_hours,
        )
    except NotImplementedError as exc:
        print(
            f"[INFO] Live pipeline reached Phase 2-4 stub ({exc}). "
            "Use --dry-run during Phase 1.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
