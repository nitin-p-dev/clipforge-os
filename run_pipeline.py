"""ClipForge-OS CLI entrypoint wiring Phase 2 (ingest -> transcribe -> director)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from core.config import Settings, get_settings, is_configured_value
from core.director import direct_clips_with_exhaustion, generate_clip_manifest
from core.ingest import (
    PermanentSourceError,
    YouTubeAuthBotError,
    _extract_youtube_id,
    ingest_source,
    is_permanent_source_error,
    is_youtube_auth_bot_error,
)
from core.models import ClipManifest, TransformConfig
from core.notifier import send_alert
from core.renderer import render_job_clips
from core.transcribe import (
    AUDIO_SLICE_OVERLAP_SEC,
    MAX_AUDIO_SLICE_SEC,
    GroqQuotaExhaustedError,
    TranscriptResult,
    compute_audio_windows,
    save_transcript_cache,
    transcribe_audio,
)
from publisher.supabase_bridge import SupabaseBridge

STAGES = ("ingest", "transcribe", "director", "render", "publish")


def _window_progress_state_key(source_id: int) -> str:
    return f"source_window_progress_{source_id}"


def _build_transcript_storage_path(
    source_url: str,
    job_id: str,
    window_start: float,
    window_end: float,
) -> str:
    raw_id = _extract_youtube_id(source_url) or job_id
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_id).strip("_") or "video"
    return f"transcripts/{safe_id}/w_{int(round(window_start))}_{int(round(window_end))}.json"


def _load_remote_transcript_cache(
    bridge: SupabaseBridge,
    storage_path: str,
    local_cache_path: Path,
) -> TranscriptResult | None:
    if not hasattr(bridge, "download_transcript_cache"):
        return None
    try:
        raw_json = bridge.download_transcript_cache(storage_path)
        if not raw_json:
            return None
        parsed = TranscriptResult.model_validate_json(raw_json)
        save_transcript_cache(parsed, local_cache_path)
        return parsed
    except Exception as exc:
        print(f"  [CACHE][WARN] Could not load remote transcript cache ({storage_path}): {exc}")
        return None


def _save_remote_transcript_cache(
    bridge: SupabaseBridge,
    storage_path: str,
    transcript: TranscriptResult,
) -> None:
    if not hasattr(bridge, "upload_transcript_cache"):
        return
    try:
        payload_json = json.dumps(transcript.model_dump(mode="json"), ensure_ascii=False)
        bridge.upload_transcript_cache(storage_path, payload_json)
        print(f"  [CACHE] Saved window transcript to Supabase Storage: {storage_path}")
    except Exception as exc:
        print(f"  [CACHE][WARN] Could not upload remote transcript cache ({storage_path}): {exc}")


def _make_console() -> Console:
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    use_utf8 = "utf" in enc
    return Console(no_color=False, legacy_windows=not use_utf8, highlight=False)


def _table_box() -> box.Box:
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return box.SIMPLE_HEAVY if "utf" in enc else box.ASCII


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description=(
            "ClipForge-OS: Transform long-form videos into scheduled, "
            "monetization-safe vertical shorts."
        ),
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--url",
        type=str,
        default=None,
        help="Source YouTube/Twitch/video URL to download and process.",
    )
    source_group.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to a local MP4/MKV/MOV source video file.",
    )
    source_group.add_argument(
        "--auto-source",
        action="store_true",
        help="Autonomous FIFO mode: pull ACTIVE or oldest QUEUED URL from Supabase source_videos.",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=5,
        help="Maximum number of high-virality clips to generate (default: 5).",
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
        "--cookies",
        type=Path,
        default=None,
        help="Optional path to cookies.txt for yt-dlp (overrides YT_COOKIES_PATH).",
    )
    parser.add_argument(
        "--stop-after",
        choices=STAGES,
        default=None,
        help="Stop cleanly after the specified stage (e.g., --stop-after director).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate configuration and preview clip scheduling using the sample "
            "manifest without downloading, transcribing, rendering, or uploading."
        ),
    )
    return parser


def _print_manifest_table(
    console: Console,
    manifest: ClipManifest,
    interval_hours: int,
    title: str,
) -> None:
    now_utc = datetime.now(timezone.utc)
    table = Table(title=title, box=_table_box(), show_lines=False)
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Clip ID", style="white")
    table.add_column("Window", justify="right")
    table.add_column("Dur", justify="right")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Mood", style="magenta")
    table.add_column("Hook Title", style="bold")
    table.add_column("B-Roll", justify="right")
    table.add_column("SFX", justify="right")
    table.add_column("Scheduled (UTC)")

    for idx, clip in enumerate(manifest.clips, start=1):
        slot = now_utc + timedelta(hours=(idx - 1) * interval_hours)
        table.add_row(
            str(idx),
            clip.clip_id,
            f"{clip.start_sec:.1f}s-{clip.end_sec:.1f}s",
            f"{clip.duration_sec:.1f}s",
            f"{clip.virality_score}/100",
            clip.bgm_mood,
            clip.hook_title,
            str(len(clip.broll_cuts)),
            str(len(clip.sfx_cues)),
            slot.strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)


def _run_dry_run(
    console: Console,
    settings: Settings,
    source_label: str | None,
    max_clips: int,
    interval_hours: int,
) -> int:
    sample_manifest_path: Path = settings.paths.schemas_dir / "clip_manifest.example.json"
    manifest = ClipManifest.model_validate_json(
        sample_manifest_path.read_text(encoding="utf-8")
    )
    selected = manifest.model_copy(update={"clips": manifest.clips[:max_clips]})
    enabled = settings.enabled_platforms() or ["none"]

    console.print(f"[bold]ClipForge-OS Dry-Run Preview[/bold]")
    console.print(f"Source            : {source_label or manifest.source_url}")
    console.print(f"Max Clips         : {max_clips} (previewing {len(selected.clips)})")
    console.print(f"Interval Hours    : {interval_hours}h")
    console.print(f"Enabled Platforms : {', '.join(enabled)}")
    console.print(f"B-Roll Priority   : {' -> '.join(settings.broll_provider_priority())}")
    console.print(f"Gemini Model      : {settings.gemini_model}")
    console.print(f"Supabase Bucket   : {settings.supabase_bucket}")

    _print_manifest_table(
        console=console,
        manifest=selected,
        interval_hours=interval_hours,
        title="Sample Clip Manifest Preview",
    )
    console.print("Dry run complete. No files downloaded or uploaded.")
    return 0


def _run_live_pipeline(
    console: Console,
    settings: Settings,
    source: str | Path,
    max_clips: int,
    interval_hours: int,
    cookies_path: Path | None,
    stop_after: str | None,
) -> int:
    # Check only keys needed for the requested stage scope.
    if stop_after not in {"ingest"}:
        if not is_configured_value(settings.groq_api_key):
            console.print(
                "[ERROR] GROQ_API_KEY is missing or still a placeholder in .env / secrets.",
                style="bold red",
            )
            return 1
    if stop_after not in {"ingest", "transcribe"}:
        if not is_configured_value(settings.gemini_api_key):
            console.print(
                "[ERROR] GEMINI_API_KEY is missing or still a placeholder in .env / secrets.",
                style="bold red",
            )
            return 1

    settings.paths.ensure_runtime_dirs()
    effective_cookies = cookies_path if cookies_path is not None else settings.yt_cookies_path

    # Stage 1: Ingest
    console.print(f"[bold cyan][1/3 Ingest][/bold cyan] Processing source: {source}")
    ingested = ingest_source(
        source=source,
        work_root=settings.paths.work_dir,
        cookies_path=effective_cookies,
    )
    console.print(
        f"  Job ID: {ingested.job_id} | Title: {ingested.title} | "
        f"{ingested.width}x{ingested.height} @ {ingested.fps}fps | "
        f"{ingested.duration_sec:.1f}s"
    )
    console.print(f"  Audio : {ingested.audio_path}")
    if stop_after == "ingest":
        console.print("[green]Stopped cleanly after ingest.[/green]")
        return 0

    # Stage 2: Word-Level Transcription
    transcript_cache = ingested.job_dir / "transcript.json"
    cache_label = "loading cache" if transcript_cache.is_file() else "calling Groq Whisper API"
    console.print(
        f"[bold cyan][2/3 Transcribe][/bold cyan] {cache_label} -> {transcript_cache}"
    )
    try:
        transcript = transcribe_audio(
            audio_path=ingested.audio_path,
            model_size=settings.whisper_model,
            cache_path=transcript_cache,
            api_key=settings.groq_api_key,
            start_sec=0.0,
            max_slice_sec=MAX_AUDIO_SLICE_SEC,
            enforce_duration_cap=True,
        )
    except GroqQuotaExhaustedError as exc:
        console.print(
            f"[yellow][WARN] Groq hourly audio quota reached — will retry next cycle. ({exc})[/yellow]"
        )
        return 1
    console.print(
        f"  Language: {transcript.language} ({transcript.language_probability:.2f}) | "
        f"Segments: {len(transcript.segments)} | Words: {len(transcript.words)}"
    )
    if stop_after == "transcribe":
        console.print("[green]Stopped cleanly after transcribe.[/green]")
        return 0

    # Stage 3: Gemini Viral Director
    manifest_path = ingested.job_dir / "clip_manifest.json"
    console.print(
        f"[bold cyan][3/3 Director][/bold cyan] Directing up to {max_clips} viral clips "
        f"with model '{settings.gemini_model}'..."
    )
    transform_cfg = TransformConfig(
        watermark_text=settings.channel_watermark_text,
        allow_synthetic_bgm=settings.allow_synthetic_bgm,
    )
    manifest = generate_clip_manifest(
        transcript=transcript,
        source_url=ingested.source_url,
        source_title=ingested.title,
        source_duration_sec=ingested.duration_sec,
        max_clips=max_clips,
        transform_config=transform_cfg,
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_model,
        channel_name=ingested.channel_name,
        output_path=manifest_path,
        audio_path=ingested.audio_path,
    )
    console.print(f"  Saved manifest: {manifest_path}")
    _print_manifest_table(
        console=console,
        manifest=manifest,
        interval_hours=interval_hours,
        title=f"Generated Clips ({ingested.job_id})",
    )

    if stop_after == "director":
        console.print("[green]Stopped cleanly after director.[/green]")
        return 0

    # Stage 4: Phase 3 Transformative Video & Audio Rendering
    console.print(
        f"[bold cyan][4/4 Render][/bold cyan] Rendering {len(manifest.clips)} vertical "
        f"1080x1920 clip(s) (B-roll -> Reframe -> Sidechain Audio -> Karaoke ASS)..."
    )
    rendered_clips, report_path = render_job_clips(
        job_id=ingested.job_id,
        source_video_path=ingested.video_path,
        source_audio_path=ingested.audio_path,
        source_width=ingested.width,
        source_height=ingested.height,
        transcript=transcript,
        manifest=manifest,
        work_root=settings.paths.work_dir,
        output_root=settings.paths.output_dir,
        bgm_dir=settings.paths.bgm_dir,
        sfx_dir=settings.paths.sfx_dir,
        fonts_dir=settings.paths.fonts_dir,
        pixabay_api_key=settings.pixabay_api_key,
        pexels_api_key=settings.pexels_api_key,
    )
    render_table = Table(title=f"Rendered Reels ({ingested.job_id})", box=_table_box())
    render_table.add_column("#", justify="right", style="cyan")
    render_table.add_column("File", style="white")
    render_table.add_column("Duration", justify="right")
    render_table.add_column("Size (MB)", justify="right")
    render_table.add_column("Encoder", style="green")
    render_table.add_column("B-Roll", justify="right")
    render_table.add_column("SFX", justify="right")
    for idx, rc in enumerate(rendered_clips, start=1):
        render_table.add_row(
            str(idx),
            rc.output_path.name,
            f"{rc.duration_sec:.1f}s",
            f"{rc.file_size_bytes / (1024 * 1024):.2f}",
            rc.encoder_used,
            str(rc.broll_count),
            str(rc.sfx_count),
        )
    console.print(render_table)
    console.print(f"  Render report : {report_path}")

    if stop_after == "render":
        console.print("[green]Stopped cleanly after render.[/green]")
        return 0

    # Stage 5: Upload to Supabase Storage & Enqueue into clips_queue
    if not is_configured_value(settings.supabase_url) or not is_configured_value(
        settings.supabase_service_key
    ):
        console.print(
            "[ERROR] SUPABASE_URL and SUPABASE_SERVICE_KEY must be configured to enqueue clips.",
            style="bold red",
        )
        return 1

    console.print(
        f"[bold cyan][5/5 Publish Queue][/bold cyan] Uploading {len(rendered_clips)} clip(s) "
        f"to Supabase bucket '{settings.supabase_bucket}' and scheduling..."
    )
    bridge = SupabaseBridge(settings)
    enqueued_rows = bridge.enqueue_rendered_clips(
        manifest=manifest,
        render_report=report_path,
        interval_hours=interval_hours,
    )
    queue_table = Table(title=f"Enqueued in clips_queue ({ingested.job_id})", box=_table_box())
    queue_table.add_column("#", justify="right", style="cyan")
    queue_table.add_column("Row ID")
    queue_table.add_column("Title", style="bold")
    queue_table.add_column("IG")
    queue_table.add_column("YT")
    queue_table.add_column("FB")
    queue_table.add_column("Scheduled (UTC)")
    for idx, row in enumerate(enqueued_rows, start=1):
        queue_table.add_row(
            str(idx),
            row.id[:8],
            row.title,
            row.ig_status,
            row.yt_status,
            row.fb_status,
            row.scheduled_at.strftime("%Y-%m-%d %H:%M"),
        )
    console.print(queue_table)
    console.print("[green]Pipeline complete! GitHub Actions cron will auto-publish due clips.[/green]")
    return 0


def _run_auto_source_pipeline(
    console: Console,
    settings: Settings,
    max_clips: int,
    interval_hours: int,
    cookies_path: Path | None,
    stop_after: str | None,
) -> int:
    """Strict FIFO autonomous mode: exhaustion memory, max 1 switch/run, alerts, lock cleanup."""
    if not is_configured_value(settings.supabase_url) or not is_configured_value(
        settings.supabase_service_key
    ):
        console.print(
            "[ERROR] SUPABASE_URL and SUPABASE_SERVICE_KEY are required for --auto-source.",
            style="bold red",
        )
        return 1

    bridge = SupabaseBridge(settings)
    max_switches = 1
    switches_used = 0
    max_permanent_skips = 5
    permanent_skips_used = 0
    active_source = None

    try:
        while True:
            active_source = bridge.select_next_fifo_source_video()
            if active_source is None:
                msg = "No ACTIVE or QUEUED source videos found in source_videos."
                console.print(f"[yellow]{msg}[/yellow]")
                send_alert("No Source Videos Left", msg, level="WARN", settings=settings)
                return 0

            console.print(
                f"[bold cyan][AUTO-SOURCE][/bold cyan] id={active_source.id} | "
                f"status={active_source.status} | used_ranges={len(active_source.used_ranges)} | "
                f"url={active_source.youtube_url}"
            )
            settings.paths.ensure_runtime_dirs()
            effective_cookies = cookies_path if cookies_path is not None else settings.yt_cookies_path

            # 1. Ingest (auto-skip permanent YouTube errors -> mark FAILED & advance FIFO)
            try:
                ingested = ingest_source(
                    source=active_source.youtube_url,
                    work_root=settings.paths.work_dir,
                    cookies_path=effective_cookies,
                )
            except Exception as exc:
                err_brief = " ".join(str(exc).splitlines()).strip()[:500]
                if isinstance(exc, YouTubeAuthBotError) or is_youtube_auth_bot_error(exc):
                    try:
                        bridge.update_source_video_progress(
                            source_id=active_source.id,
                            last_error=f"YouTube cookies/bot auth error: {err_brief[:300]}",
                        )
                    except Exception:
                        pass
                    alert_msg = (
                        "[WARN] YouTube cookies expired — upload a fresh cookies.txt "
                        "to Kaggle yt-cookies dataset"
                    )
                    send_alert(
                        alert_msg,
                        f"Video id={active_source.id} ({active_source.youtube_url}) hit a "
                        f"YouTube cookie/bot auth block.\n"
                        f"Status kept as {active_source.status} (NOT marked FAILED).\n"
                        f"Error: {err_brief[:300]}",
                        level="WARN",
                        settings=settings,
                    )
                    console.print(
                        f"[yellow]{alert_msg}. Keeping video id={active_source.id} "
                        f"as {active_source.status}.[/yellow]"
                    )
                    return 0
                if isinstance(exc, PermanentSourceError) or is_permanent_source_error(exc):
                    bridge.update_source_video_progress(
                        source_id=active_source.id,
                        status="FAILED",
                        last_error=err_brief,
                    )
                    send_alert(
                        "Source Video Skipped (Permanent Error)",
                        f"Video id={active_source.id} ({active_source.youtube_url}) hit a permanent error "
                        f"and was marked FAILED.\nError: {err_brief[:300]}",
                        level="WARN",
                        settings=settings,
                    )
                    console.print(
                        f"[yellow]Video id={active_source.id} hit permanent error; "
                        "marked FAILED and checking next QUEUED video...[/yellow]"
                    )
                    permanent_skips_used += 1
                    if permanent_skips_used <= max_permanent_skips:
                        continue
                    console.print(
                        f"[red]Reached permanent-skip safety limit ({max_permanent_skips}). Stopping run.[/red]"
                    )
                    return 0
                raise

            console.print(
                f"  Job ID: {ingested.job_id} | Title: {ingested.title} | "
                f"{ingested.width}x{ingested.height} @ {ingested.fps}fps | "
                f"{ingested.duration_sec:.1f}s"
            )
            if stop_after == "ingest":
                return 0

            # 2. Compute sequential <=24-minute window (30s overlap) to stay under Groq 1800s/hr ASPH
            windows = compute_audio_windows(
                ingested.duration_sec,
                max_slice_sec=MAX_AUDIO_SLICE_SEC,
                overlap_sec=AUDIO_SLICE_OVERLAP_SEC,
            ) or [(0.0, round(ingested.duration_sec, 3))]
            progress_key = _window_progress_state_key(active_source.id)
            progress_state = bridge.get_system_state(progress_key) or {}
            win_idx = int(progress_state.get("next_window_index", 0) or 0)
            completed_windows: list[list[float]] = [
                list(w) for w in (progress_state.get("completed_windows") or []) if len(w) >= 2
            ]

            if win_idx >= len(windows):
                bridge.update_source_video_progress(
                    source_id=active_source.id,
                    status="EXHAUSTED",
                    title=ingested.title,
                )
                send_alert(
                    "Source Video Exhausted",
                    f"Video id={active_source.id} ({ingested.title}) finished all {len(windows)} window(s). "
                    "Marked EXHAUSTED.",
                    level="INFO",
                    settings=settings,
                )
                if switches_used < max_switches:
                    remaining = bridge.get_active_or_queued_source_videos()
                    if any(s.status == "QUEUED" for s in remaining):
                        switches_used += 1
                        continue
                return 0

            win_start, win_end = windows[win_idx]
            is_final_window = (win_idx + 1) >= len(windows)
            cache_storage_path = _build_transcript_storage_path(
                source_url=active_source.youtube_url,
                job_id=ingested.job_id,
                window_start=win_start,
                window_end=win_end,
            )
            console.print(
                f"  [cyan]Window {win_idx + 1}/{len(windows)}[/cyan]: "
                f"{win_start:.0f}s-{win_end:.0f}s ({win_end - win_start:.0f}s, "
                f"final={is_final_window})"
            )

            # 3. Transcribe window via Supabase cache or Groq Whisper API (<=1440s/run)
            transcript_cache = ingested.job_dir / f"transcript_w{win_idx:02d}.json"
            transcript = _load_remote_transcript_cache(
                bridge=bridge,
                storage_path=cache_storage_path,
                local_cache_path=transcript_cache,
            )
            if transcript is not None:
                console.print(
                    f"  [green][CACHE HIT][/green] Loaded window transcript from Supabase Storage: "
                    f"{cache_storage_path} (0s Groq ASPH used)"
                )
            else:
                try:
                    transcript = transcribe_audio(
                        audio_path=ingested.audio_path,
                        model_size=settings.whisper_model,
                        cache_path=transcript_cache,
                        api_key=settings.groq_api_key,
                        start_sec=win_start,
                        end_sec=win_end,
                        max_slice_sec=MAX_AUDIO_SLICE_SEC,
                        enforce_duration_cap=True,
                    )
                except GroqQuotaExhaustedError as exc:
                    err_brief = "Groq hourly audio quota reached — will retry next cycle"
                    try:
                        bridge.update_source_video_progress(
                            source_id=active_source.id,
                            last_error=f"{err_brief}: {str(exc)[:300]}",
                        )
                    except Exception:
                        pass
                    send_alert(
                        "[WARN] Groq hourly audio quota reached — will retry next cycle",
                        f"Video id={active_source.id} ({ingested.title}) | "
                        f"Window {win_idx + 1}/{len(windows)} ({win_start:.0f}s-{win_end:.0f}s)\n"
                        f"Status kept as {active_source.status} (NOT marked FAILED/EXHAUSTED).\n"
                        f"Detail: {str(exc)[:300]}",
                        level="WARN",
                        settings=settings,
                    )
                    console.print(
                        f"[yellow][WARN] Groq hourly audio quota reached — will retry next cycle. "
                        f"Keeping video id={active_source.id} as {active_source.status}.[/yellow]"
                    )
                    return 0
                _save_remote_transcript_cache(
                    bridge=bridge,
                    storage_path=cache_storage_path,
                    transcript=transcript,
                )

            console.print(
                f"  Language: {transcript.language} | Segments: {len(transcript.segments)} | "
                f"Words: {len(transcript.words)}"
            )
            if stop_after == "transcribe":
                return 0

            # 4. Director with exhaustion memory (excluded_ranges)
            selected_clips, is_exhausted = direct_clips_with_exhaustion(
                transcript=transcript,
                source_title=ingested.title,
                source_duration_sec=ingested.duration_sec,
                max_clips=max_clips,
                excluded_ranges=active_source.used_ranges,
                api_key=settings.gemini_api_key,
                model_name=settings.gemini_model,
                audio_path=ingested.audio_path,
            )

            if not selected_clips:
                if not is_final_window:
                    completed_windows.append([round(win_start, 2), round(win_end, 2)])
                    bridge.set_system_state(
                        progress_key,
                        {
                            "source_id": active_source.id,
                            "total_duration_sec": round(ingested.duration_sec, 2),
                            "window_size_sec": MAX_AUDIO_SLICE_SEC,
                            "overlap_sec": AUDIO_SLICE_OVERLAP_SEC,
                            "next_window_index": win_idx + 1,
                            "completed_windows": completed_windows,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    bridge.update_source_video_progress(
                        source_id=active_source.id,
                        status="ACTIVE",
                        title=ingested.title,
                    )
                    msg = (
                        f"Video id={active_source.id} ({ingested.title}) window "
                        f"{win_idx + 1}/{len(windows)} ({win_start:.0f}s-{win_end:.0f}s) "
                        "yielded 0 new clips; advancing to next window for next cycle."
                    )
                    console.print(f"[yellow]{msg}[/yellow]")
                    send_alert("Window Advanced (More Windows Left)", msg, level="INFO", settings=settings)
                    return 0

                bridge.update_source_video_progress(
                    source_id=active_source.id,
                    status="EXHAUSTED",
                    title=ingested.title,
                )
                send_alert(
                    "Source Video Exhausted",
                    f"Video id={active_source.id} ({ingested.title}) has no more unused viral clips. "
                    "Marked EXHAUSTED.",
                    level="INFO",
                    settings=settings,
                )
                console.print(
                    f"[yellow]Video id={active_source.id} exhausted (0 new clips).[/yellow]"
                )
                if switches_used < max_switches:
                    remaining = bridge.get_active_or_queued_source_videos()
                    if any(s.status == "QUEUED" for s in remaining):
                        switches_used += 1
                        console.print(
                            "[cyan]Promoting next oldest QUEUED video in the same run...[/cyan]"
                        )
                        continue
                return 0

            transform_cfg = TransformConfig(
                watermark_text=settings.channel_watermark_text,
                allow_synthetic_bgm=settings.allow_synthetic_bgm,
            )
            manifest = ClipManifest(
                source_url=ingested.source_url,
                source_title=ingested.title,
                source_duration_sec=round(ingested.duration_sec, 3),
                channel_name=ingested.channel_name,
                transform_config=transform_cfg,
                clips=selected_clips,
            )
            manifest_path = ingested.job_dir / "clip_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            _print_manifest_table(
                console=console,
                manifest=manifest,
                interval_hours=interval_hours,
                title=f"Generated Clips ({ingested.job_id})",
            )
            if stop_after == "director":
                return 0

            # 4. Render
            rendered_clips, report_path = render_job_clips(
                job_id=ingested.job_id,
                source_video_path=ingested.video_path,
                source_audio_path=ingested.audio_path,
                source_width=ingested.width,
                source_height=ingested.height,
                transcript=transcript,
                manifest=manifest,
                work_root=settings.paths.work_dir,
                output_root=settings.paths.output_dir,
                bgm_dir=settings.paths.bgm_dir,
                sfx_dir=settings.paths.sfx_dir,
                fonts_dir=settings.paths.fonts_dir,
                pixabay_api_key=settings.pixabay_api_key,
                pexels_api_key=settings.pexels_api_key,
                file_prefix=f"w{win_idx:02d}_",
                window_index=win_idx,
            )
            if stop_after == "render":
                return 0

            # 5. Enqueue rendered clips to Supabase (window-scoped unique storage paths)
            enqueued_rows = bridge.enqueue_rendered_clips(
                manifest=manifest,
                render_report=report_path,
                interval_hours=interval_hours,
                window_index=win_idx,
            )
            new_ranges = [
                [round(c.start_sec, 2), round(c.end_sec, 2)] for c in manifest.clips
            ]
            merged_ranges = list(active_source.used_ranges) + new_ranges
            if len(windows) > 1:
                completed_windows.append([round(win_start, 2), round(win_end, 2)])
                bridge.set_system_state(
                    progress_key,
                    {
                        "source_id": active_source.id,
                        "total_duration_sec": round(ingested.duration_sec, 2),
                        "window_size_sec": MAX_AUDIO_SLICE_SEC,
                        "overlap_sec": AUDIO_SLICE_OVERLAP_SEC,
                        "next_window_index": win_idx + 1,
                        "completed_windows": completed_windows,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
                next_status = "EXHAUSTED" if is_final_window else "ACTIVE"
            else:
                next_status = "EXHAUSTED" if is_exhausted else "ACTIVE"
            total_gen = active_source.total_clips_generated + len(enqueued_rows)
            bridge.update_source_video_progress(
                source_id=active_source.id,
                used_ranges=merged_ranges,
                total_clips_generated=total_gen,
                status=next_status,
                title=ingested.title,
            )
            send_alert(
                "Autonomous Batch Published to Queue",
                f"Video: {ingested.title} (id={active_source.id})\n"
                f"Window: {win_idx + 1}/{len(windows)} ({win_start:.0f}s-{win_end:.0f}s)\n"
                f"New clips enqueued: {len(enqueued_rows)}\n"
                f"Total clips from video: {total_gen}\n"
                f"Video status: {next_status}",
                level="INFO",
                settings=settings,
            )
            console.print(
                f"[green]Auto-source complete: window {win_idx + 1}/{len(windows)}, "
                f"{len(enqueued_rows)} clip(s) queued, video status={next_status}.[/green]"
            )
            return 0
    except Exception as exc:
        if active_source is not None:
            try:
                bridge.update_source_video_progress(
                    source_id=active_source.id,
                    last_error=str(exc),
                )
            except Exception:
                pass
        send_alert(
            "ClipForge-OS Auto-Source Run Failed",
            f"Source: {active_source.youtube_url if active_source else 'unknown'}\nError: {exc}",
            level="ERROR",
            settings=settings,
        )
        raise
    finally:
        try:
            bridge.clear_kaggle_run_lock()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    console = _make_console()
    args = _build_parser().parse_args(argv)
    if args.max_clips < 1:
        console.print("[ERROR] --max-clips must be >= 1.", style="bold red")
        return 2

    settings = get_settings()
    interval_hours = (
        args.interval_hours
        if args.interval_hours is not None
        else (settings.post_interval_hours or settings.default_post_interval_hours)
    )
    if interval_hours < 1:
        console.print("[ERROR] --interval-hours must be >= 1.", style="bold red")
        return 2

    source_arg: str | Path | None = args.url if args.url else args.file
    if args.dry_run:
        source_label = "AUTO (FIFO source_videos)" if args.auto_source else (
            str(source_arg) if source_arg is not None else None
        )
        return _run_dry_run(
            console=console,
            settings=settings,
            source_label=source_label,
            max_clips=args.max_clips,
            interval_hours=interval_hours,
        )

    if args.auto_source:
        try:
            return _run_auto_source_pipeline(
                console=console,
                settings=settings,
                max_clips=args.max_clips,
                interval_hours=interval_hours,
                cookies_path=args.cookies,
                stop_after=args.stop_after,
            )
        except Exception as exc:
            console.print(f"[ERROR] Auto-source pipeline failed: {exc}", style="bold red")
            return 1

    if source_arg is None:
        console.print(
            "[ERROR] Provide --url, --file, or --auto-source (unless --dry-run is specified).",
            style="bold red",
        )
        return 2

    try:
        return _run_live_pipeline(
            console=console,
            settings=settings,
            source=source_arg,
            max_clips=args.max_clips,
            interval_hours=interval_hours,
            cookies_path=args.cookies,
            stop_after=args.stop_after,
        )
    except NotImplementedError as exc:
        console.print(
            f"[INFO] Reached unimplemented stub ({exc}). Use --stop-after director during Phase 2.",
            style="yellow",
        )
        return 1
    except Exception as exc:
        console.print(f"[ERROR] Pipeline failed: {exc}", style="bold red")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
