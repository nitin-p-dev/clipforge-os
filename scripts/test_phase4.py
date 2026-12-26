"""Phase 4 verification: imports, lightweight CI deps, workflow YAML, live Supabase round-trip."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings, is_configured_value  # noqa: E402
from publisher.scheduler_worker import run_scheduler_cycle  # noqa: E402
from publisher.supabase_bridge import SupabaseBridge  # noqa: E402


def test_imports_and_deps() -> None:
    import publisher.facebook_uploader  # noqa: F401
    import publisher.instagram_uploader  # noqa: F401
    import publisher.scheduler_worker  # noqa: F401
    import publisher.supabase_bridge  # noqa: F401
    import publisher.youtube_uploader  # noqa: F401
    import run_pipeline  # noqa: F401
    import scripts.auth_youtube  # noqa: F401

    req_pub = (PROJECT_ROOT / "requirements-publisher.txt").read_text(encoding="utf-8").lower()
    for pkg in ("pydantic", "python-dotenv", "httpx", "google-auth", "google-api-python-client"):
        assert pkg in req_pub, f"Missing '{pkg}' in requirements-publisher.txt"
    for heavy in ("torch", "faster-whisper", "mediapipe", "opencv", "yt-dlp"):
        assert heavy not in req_pub, f"Heavy dep '{heavy}' must not be in requirements-publisher.txt"
    print("[PASS] Phase 4 imports and lightweight requirements-publisher.txt verified.")


def test_workflow_yaml() -> None:
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "autopost.yml"
    raw = wf_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict), "Invalid autopost.yml structure"
    triggers = parsed.get("on") or parsed.get(True)  # PyYAML may parse 'on' as True in YAML 1.1
    assert isinstance(triggers, dict) and "schedule" in triggers and "workflow_dispatch" in triggers
    crons = [entry["cron"] for entry in triggers["schedule"]]
    assert "30 5 * * *" in crons, f"Missing 11:00 AM IST pre-warm cron in {crons}"
    assert "30 6,8,10,12,14,16 * * *" in crons, f"Missing IST peak cron in {crons}"

    for secret_name in (
        "SUPABASE_URL",
        "SUPABASE_SERVICE_KEY",
        "ENABLE_INSTAGRAM",
        "ENABLE_YOUTUBE",
        "ENABLE_FACEBOOK",
        "IG_ACCESS_TOKEN",
        "IG_USER_ID",
        "YT_CLIENT_ID",
        "YT_CLIENT_SECRET",
        "YT_REFRESH_TOKEN",
        "FB_PAGE_ID",
        "FB_PAGE_ACCESS_TOKEN",
        "MAX_DAILY_POSTS_PER_PLATFORM",
    ):
        assert f"secrets.{secret_name}" in raw, f"Missing secret {secret_name} in autopost.yml"
    print("[PASS] .github/workflows/autopost.yml YAML and secret bindings verified.")


def test_live_supabase_roundtrip() -> None:
    settings = get_settings(reload=True)
    if not is_configured_value(settings.supabase_url) or not is_configured_value(
        settings.supabase_service_key
    ):
        print("[SKIP] Live Supabase round-trip skipped (credentials not configured).")
        return

    bridge = SupabaseBridge(settings)
    test_video = settings.paths.output_dir / "phase3_test" / "test_reel_1080x1920.mp4"
    temp_created_file: Path | None = None
    if not test_video.is_file():
        temp_created_file = settings.paths.work_dir / "phase4_test_stub.mp4"
        temp_created_file.parent.mkdir(parents=True, exist_ok=True)
        temp_created_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 1024)
        test_video = temp_created_file

    test_id = uuid.uuid4().hex[:10]
    storage_path = f"tests/phase4_smoke_{test_id}.mp4"
    row_id: str | None = None
    uploaded = False

    # Force Instagram-only test configuration in memory (never mutating .env)
    test_settings = settings.model_copy(
        update={
            "enable_instagram": True,
            "enable_youtube": False,
            "enable_facebook": False,
            "max_daily_posts_per_platform": 10,
        }
    )

    try:
        # 1. Upload test MP4 to public 'clips' bucket
        public_url = bridge.upload_clip_video(test_video, storage_path)
        uploaded = True
        with httpx.Client(timeout=20.0) as client:
            head_resp = client.get(public_url, headers={"Range": "bytes=0-1023"})
        assert head_resp.status_code in (200, 206), (
            f"Expected public URL HTTP 200/206, got {head_resp.status_code}"
        )
        print(
            f"[PASS] Uploaded MP4 & verified public URL (HTTP {head_resp.status_code}) "
            f"at {storage_path}."
        )

        # 2. Insert due row into clips_queue (duration_sec=30 satisfies schema CHECK)
        due_time = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
        row = bridge.insert_queue_row(
            {
                "source_url": f"https://example.com/phase4-smoke-{test_id}",
                "title": "Phase 4 Smoke Test Reel",
                "caption": "Automated round-trip verification row (auto-deleted).",
                "hashtags": ["#clipforge", "#test"],
                "virality_score": 90,
                "duration_sec": 30.0,
                "storage_path": storage_path,
                "public_video_url": public_url,
                "scheduled_at": due_time,
                "ig_status": "PENDING",
                "yt_status": "SKIPPED",
                "fb_status": "SKIPPED",
                "retry_count": 0,
            }
        )
        row_id = row.id
        print(f"[PASS] Inserted due test row into clips_queue (id={row_id}).")

        # Confirm fetch_due_clips finds it
        due_rows = bridge.fetch_due_clips(limit=10)
        assert any(r.id == row_id for r in due_rows), "fetch_due_clips did not return test row"
        print("[PASS] fetch_due_clips returned the scheduled test row.")

        # 3. Run real scheduler_worker in mock-publish mode (never touches real IG/YT/FB APIs)
        mock_media_id = f"mock_ig_{test_id}"
        cycle_summary = run_scheduler_cycle(
            settings=test_settings,
            dry_run=False,
            max_per_run=1,
            bridge=bridge,
            publisher_overrides={"instagram": lambda _rec, _cfg: mock_media_id},
            target_clip_id=row_id,
            force_outside_window=True,
        )
        assert cycle_summary["published"].get(row_id, {}).get("instagram") == mock_media_id
        assert storage_path in cycle_summary["cleaned_up"], (
            f"Expected storage auto-cleanup for {storage_path}, got {cycle_summary['cleaned_up']}"
        )
        uploaded = False  # Already cleaned up by scheduler_worker!

        # 4. Verify DB state updated cleanly
        updated = bridge.fetch_clip_by_id(row_id)
        assert updated is not None
        assert updated.ig_status == "PUBLISHED"
        assert updated.ig_media_id == mock_media_id
        assert updated.published_at is not None
        print(
            f"[PASS] Scheduler updated row (ig_status=PUBLISHED, ig_media_id={mock_media_id}) "
            "and triggered auto-cleanup."
        )

        # 5. Confirm file is gone from Supabase Storage origin (uncached list check)
        assert not bridge.object_exists(storage_path), (
            f"Expected {storage_path} to be deleted from Supabase Storage origin."
        )
        print(
            f"[PASS] Confirmed MP4 deleted from Supabase Storage origin "
            f"({storage_path} absent)."
        )
    finally:
        if row_id is not None:
            bridge.delete_queue_row(row_id)
            print(f"[PASS] Cleaned up test DB row (id={row_id}) from clips_queue.")
        if uploaded:
            bridge.delete_storage_object(storage_path)
            print(f"[INFO] Cleaned up leftover storage object ({storage_path}).")
        if temp_created_file is not None and temp_created_file.exists():
            temp_created_file.unlink(missing_ok=True)


def main() -> int:
    print("=" * 72)
    print("ClipForge-OS Phase 4 Verification Suite")
    print("=" * 72)
    test_imports_and_deps()
    test_workflow_yaml()
    test_live_supabase_roundtrip()
    print("=" * 72)
    print("All Phase 4 checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
