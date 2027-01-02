"""Unit tests for ClipForge-OS v2 Autonomous Factory."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings  # noqa: E402
from core.director import filter_overlapping_excluded_ranges  # noqa: E402
from core.ingest import IngestResult  # noqa: E402
from core.models import ClipPlan  # noqa: E402
from core.notifier import extract_youtube_url  # noqa: E402
from core.renderer import RenderedClip  # noqa: E402
from core.transcribe import TranscriptResult, TranscriptSegment, WordTimestamp  # noqa: E402
from publisher.facebook_uploader import publish_facebook_reel  # noqa: E402
from publisher.instagram_uploader import IG_GRAPH_BASE, publish_instagram_reel  # noqa: E402
from publisher.scheduler_worker import is_within_ist_publish_window, run_scheduler_cycle  # noqa: E402
from publisher.supabase_bridge import (  # noqa: E402
    PLATFORM_COLUMN_MAP,
    QueueRecord,
    SourceVideoRecord,
    get_ist_tz,
    ist_day_start_utc,
    next_ist_peak_slot,
)
from run_pipeline import _run_auto_source_pipeline, _make_console  # noqa: E402
from scripts.autonomous_controller import compute_runway_hours, run_controller_cycle  # noqa: E402


class _FakeAutonomousBridge:
    """In-memory fake mirroring SupabaseBridge FIFO source_videos & system_state APIs."""

    def __init__(self, pending_clips: int = 0) -> None:
        self._next_id = 1
        self.sources: dict[int, SourceVideoRecord] = {}
        self.state: dict[str, dict[str, Any]] = {}
        self.pending_clips = pending_clips
        self.lock_cleared_count = 0
        self.enqueued_calls = 0

    def enqueue_source_video(
        self, youtube_url: str, title: Optional[str] = None
    ) -> tuple[SourceVideoRecord, bool, int]:
        for s in self.sources.values():
            if s.youtube_url == youtube_url:
                return s, False, self._fifo_pos(s.id)
        rec = SourceVideoRecord(
            id=self._next_id,
            youtube_url=youtube_url,
            title=title,
            status="QUEUED",
            used_ranges=[],
            total_clips_generated=0,
        )
        self.sources[self._next_id] = rec
        self._next_id += 1
        return rec, True, self._fifo_pos(rec.id)

    def _fifo_pos(self, sid: int) -> int:
        return sum(1 for s in self.sources.values() if s.status == "QUEUED" and s.id <= sid)

    def select_next_fifo_source_video(self) -> Optional[SourceVideoRecord]:
        actives = sorted(
            (s for s in self.sources.values() if s.status == "ACTIVE"),
            key=lambda s: s.id,
        )
        if actives:
            return actives[0]
        queued = sorted(
            (s for s in self.sources.values() if s.status == "QUEUED"),
            key=lambda s: s.id,
        )
        if not queued:
            return None
        chosen = queued[0].model_copy(update={"status": "ACTIVE"})
        self.sources[chosen.id] = chosen
        return chosen

    def get_active_or_queued_source_videos(self) -> list[SourceVideoRecord]:
        return sorted(
            (s for s in self.sources.values() if s.status in ("ACTIVE", "QUEUED")),
            key=lambda s: s.id,
        )

    def update_source_video_progress(
        self,
        source_id: int,
        used_ranges: Optional[list[list[float]]] = None,
        total_clips_generated: Optional[int] = None,
        status: Optional[str] = None,
        title: Optional[str] = None,
        last_error: Optional[str] = None,
    ) -> SourceVideoRecord:
        cur = self.sources[source_id]
        updates: dict[str, Any] = {}
        if used_ranges is not None:
            updates["used_ranges"] = used_ranges
        if total_clips_generated is not None:
            updates["total_clips_generated"] = total_clips_generated
        if status is not None:
            updates["status"] = status
        if title is not None:
            updates["title"] = title
        if last_error is not None:
            updates["last_error"] = last_error
        updated = cur.model_copy(update=updates)
        self.sources[source_id] = updated
        return updated

    def count_pending_queue_clips(self) -> int:
        return self.pending_clips

    def get_system_state(self, key: str) -> Optional[dict[str, Any]]:
        return self.state.get(key)

    def set_system_state(self, key: str, value: dict[str, Any]) -> None:
        self.state[key] = value

    def is_kaggle_lock_active(self, stale_minutes: int = 90) -> bool:
        st = self.state.get("kaggle_run_lock")
        if not st or not st.get("locked"):
            return False
        started = datetime.fromisoformat(st["started_at"])
        return (datetime.now(timezone.utc) - started) < timedelta(minutes=stale_minutes)

    def set_kaggle_run_lock(self, meta: Optional[dict[str, Any]] = None) -> None:
        payload = {"locked": True, "started_at": datetime.now(timezone.utc).isoformat()}
        if meta:
            payload.update(meta)
        self.state["kaggle_run_lock"] = payload

    def clear_kaggle_run_lock(self) -> None:
        self.lock_cleared_count += 1
        self.state["kaggle_run_lock"] = {"locked": False}

    def enqueue_rendered_clips(
        self,
        manifest: Any,
        render_report: Any,
        interval_hours: Any = None,
        window_index: Any = None,
    ) -> list[Any]:
        self.enqueued_calls += 1
        return list(manifest.clips)


def _make_clip(cid: str, start: float, end: float, score: int = 90) -> ClipPlan:
    return ClipPlan(
        clip_id=cid,
        start_sec=start,
        end_sec=end,
        virality_score=score,
        hook_title="Sharp Comedy Comeback Moment Here",
        caption_text="Testing autonomous factory clip.",
        hashtags=["#comedy", "#shorts"],
        mood="comedy",
        bgm_mood="comedy",
    )


def test_strict_fifo_selection() -> None:
    bridge = _FakeAutonomousBridge()
    v1, c1, p1 = bridge.enqueue_source_video("https://youtube.com/watch?v=first111111")
    v2, c2, p2 = bridge.enqueue_source_video("https://youtube.com/watch?v=second22222")
    dup, c_dup, p_dup = bridge.enqueue_source_video("https://youtube.com/watch?v=first111111")
    assert c1 and p1 == 1 and c2 and p2 == 2
    assert not c_dup and dup.id == v1.id and p_dup == 1

    # First selection promotes oldest QUEUED (v1) -> ACTIVE
    picked1 = bridge.select_next_fifo_source_video()
    assert picked1 is not None and picked1.id == v1.id and picked1.status == "ACTIVE"

    # Adding a brand-new link while v1 is ACTIVE must NOT hijack v1!
    v3, c3, p3 = bridge.enqueue_source_video("https://youtube.com/watch?v=third333333")
    assert c3 and p3 == 2  # Behind v2
    picked_again = bridge.select_next_fifo_source_video()
    assert picked_again is not None and picked_again.id == v1.id

    # Only after v1 is EXHAUSTED does v2 promote to ACTIVE
    bridge.update_source_video_progress(v1.id, status="EXHAUSTED")
    picked2 = bridge.select_next_fifo_source_video()
    assert picked2 is not None and picked2.id == v2.id and picked2.status == "ACTIVE"
    assert bridge.sources[v3.id].status == "QUEUED"
    print("[PASS] (a) Strict FIFO selection verified (new QUEUED links never hijack ACTIVE).")


def test_overlap_rejection_against_used_ranges() -> None:
    excluded = [[100.0, 160.0], [300.0, 355.0]]
    candidates = [
        _make_clip("exact_dup", 100.0, 155.0),       # 55s overlap -> REJECT
        _make_clip("partial_over_5s", 150.0, 195.0), # 10s overlap (>5s & >15%) -> REJECT
        _make_clip("touch_tiny", 157.0, 197.0),      # 3s overlap (7.5% <= 15% & <=5s) -> KEEP
        _make_clip("completely_new", 400.0, 448.0),  # 0s overlap -> KEEP
    ]
    kept = filter_overlapping_excluded_ranges(candidates, excluded)
    kept_ids = [c.clip_id for c in kept]
    assert kept_ids == ["touch_tiny", "completely_new"], f"Unexpected kept: {kept_ids}"
    print(f"[PASS] (b) Overlap rejection against used_ranges verified (kept={kept_ids}).")


def test_exhaustion_transition_to_next_video() -> None:
    bridge = _FakeAutonomousBridge()
    v1, _, _ = bridge.enqueue_source_video("https://youtube.com/watch?v=exhaust1111")
    v2, _, _ = bridge.enqueue_source_video("https://youtube.com/watch?v=next2222222")
    alerts: list[tuple[str, str]] = []

    settings = get_settings(reload=True).model_copy(
        update={
            "supabase_url": "https://example.supabase.co",
            "supabase_service_key": "fake-service-key-for-unit-test",
            "gemini_api_key": "fake-gemini-key-for-unit-test",
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dummy_video = tmp_path / "source.mp4"
        dummy_audio = tmp_path / "audio.wav"
        dummy_video.write_bytes(b"mp4")
        dummy_audio.write_bytes(b"wav")
        fake_tx = TranscriptResult(
            language="hi",
            duration_sec=600.0,
            segments=[TranscriptSegment(id=0, start=0.0, end=5.0, text="Test", words=[WordTimestamp(word="Test", start=0.0, end=0.5)])],
        )
        new_clip = _make_clip("v2_clip_01", 10.0, 52.0, score=94)

        def fake_ingest(source, work_root, cookies_path=None):
            return IngestResult(
                job_id="job_fake",
                job_dir=tmp_path,
                source_url=str(source),
                title="Video 1" if "exhaust1111" in str(source) else "Video 2",
                video_path=dummy_video,
                audio_path=dummy_audio,
                duration_sec=600.0,
                width=1280,
                height=720,
                fps=30.0,
            )

        def fake_direct(transcript, source_title, **kwargs):
            if source_title == "Video 1":
                return [], True  # Exhausted!
            return [new_clip], False  # Still has more clips later!

        def fake_render(**kwargs):
            rc = RenderedClip(
                clip_id=new_clip.clip_id,
                output_path=dummy_video,
                duration_sec=42.0,
                file_size_bytes=2_000_000,
                encoder_used="libx264",
                plan=new_clip,
            )
            rep = tmp_path / "render_report.json"
            rep.write_text("{}", encoding="utf-8")
            return [rc], rep

        with (
            patch("run_pipeline.SupabaseBridge", return_value=bridge),
            patch("run_pipeline.ingest_source", side_effect=fake_ingest),
            patch("run_pipeline.transcribe_audio", return_value=fake_tx),
            patch("run_pipeline.direct_clips_with_exhaustion", side_effect=fake_direct),
            patch("run_pipeline.render_job_clips", side_effect=fake_render),
            patch("run_pipeline.send_alert", side_effect=lambda t, m, **kw: alerts.append((t, m))),
        ):
            code = _run_auto_source_pipeline(
                console=_make_console(),
                settings=settings,
                max_clips=6,
                interval_hours=2,
                cookies_path=None,
                stop_after="publish",
            )

    assert code == 0
    assert bridge.sources[v1.id].status == "EXHAUSTED"
    assert bridge.sources[v2.id].status == "ACTIVE"
    assert bridge.sources[v2.id].used_ranges == [[10.0, 52.0]]
    assert bridge.sources[v2.id].total_clips_generated == 1
    assert bridge.lock_cleared_count == 1
    assert any("Exhausted" in title for title, _ in alerts)
    print("[PASS] (c) Exhaustion transition -> next QUEUED video + lock cleanup verified.")


def test_runway_alert_calculation_and_throttling() -> None:
    assert compute_runway_hours(pending_count=2, post_interval_hours=2) == 4
    assert compute_runway_hours(pending_count=0, post_interval_hours=4) == 0

    bridge = _FakeAutonomousBridge(pending_clips=2)
    alerts: list[tuple[str, str]] = []
    settings = get_settings(reload=True).model_copy(
        update={
            "supabase_url": "https://example.supabase.co",
            "supabase_service_key": "fake-service-key-for-unit-test",
            "low_queue_threshold": 2,
            "post_interval_hours": 2,
            "telegram_bot_token": None,
            "telegram_chat_id": None,
        }
    )

    with patch("scripts.autonomous_controller.send_alert", side_effect=lambda t, m, **kw: alerts.append((t, m))):
        res1 = run_controller_cycle(settings=settings, bridge=bridge, dry_run=False)
        res2 = run_controller_cycle(settings=settings, bridge=bridge, dry_run=False)

    assert res1["low_queue"] and res1["runway_hours"] == 4 and res1["low_queue_alert_sent"]
    assert "~4h left" in alerts[0][1] and "/add <youtube_url>" in alerts[0][1]
    assert not res2["low_queue_alert_sent"] and res2["skipped_reason"] == "low_queue_alert_throttled"

    # Also test lock prevents duplicate Kaggle trigger when sources exist
    bridge.enqueue_source_video("https://youtube.com/watch?v=queued99999")
    bridge.set_kaggle_run_lock()
    res3 = run_controller_cycle(settings=settings, bridge=bridge, dry_run=False)
    assert res3["skipped_reason"] == "kaggle_lock_active" and not res3["kaggle_triggered"]
    print("[PASS] (d) Runway hours alert (~4h), 6h throttle, and 90m lock guard verified.")


def test_stale_kaggle_lock_auto_recovery() -> None:
    alerts: list[tuple[str, str]] = []
    settings = get_settings(reload=True).model_copy(
        update={
            "supabase_url": "https://example.supabase.co",
            "supabase_service_key": "fake-service-key-for-unit-test",
            "low_queue_threshold": 2,
            "post_interval_hours": 2,
            "kaggle_username": "testuser",
            "kaggle_key": "testkey",
            "telegram_bot_token": None,
            "telegram_chat_id": None,
        }
    )

    for terminal_status in (
        'itsonetieal/notebookcea612d7e9 has status "error"',
        'itsonetieal/notebookcea612d7e9 has status "complete"',
        'itsonetieal/notebookcea612d7e9 has status "cancelAcknowledged"',
    ):
        bridge = _FakeAutonomousBridge(pending_clips=1)
        bridge.enqueue_source_video("https://youtube.com/watch?v=recover1111")
        bridge.set_kaggle_run_lock()

        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=terminal_status, stderr="")
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="Kernel version pushed", stderr="")
            raise AssertionError(f"Unexpected subprocess call: {cmd}")

        with (
            patch("scripts.autonomous_controller.subprocess.run", side_effect=fake_run),
            patch("scripts.autonomous_controller.send_alert", side_effect=lambda t, m, **kw: alerts.append((t, m))),
        ):
            res = run_controller_cycle(settings=settings, bridge=bridge, dry_run=False)

        assert res["kaggle_triggered"] is True
        assert bridge.lock_cleared_count == 1
        assert len(calls) == 2  # status checked once, then push

    for busy_status in (
        'itsonetieal/notebookcea612d7e9 has status "running"',
        'itsonetieal/notebookcea612d7e9 has status "queued"',
    ):
        bridge = _FakeAutonomousBridge(pending_clips=1)
        bridge.enqueue_source_video("https://youtube.com/watch?v=busy1111111")
        bridge.set_kaggle_run_lock()

        def fake_busy(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=busy_status, stderr="")
            raise AssertionError(f"Should not push while busy: {cmd}")

        with patch("scripts.autonomous_controller.subprocess.run", side_effect=fake_busy):
            res = run_controller_cycle(settings=settings, bridge=bridge, dry_run=False)

        assert res["skipped_reason"] == "kaggle_already_running"
        assert res["kaggle_triggered"] is False
        assert bridge.lock_cleared_count == 0

    print("[PASS] (f) Stale lock auto-recovery (error/complete/cancelAcknowledged) & busy guard verified.")


def test_metadata_notebooks_workflow_and_url_parser() -> None:
    meta = json.loads((PROJECT_ROOT / "kaggle_kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "itsonetieal/notebookcea612d7e9"
    assert str(meta["is_private"]).lower() == "true"
    assert str(meta["enable_gpu"]).lower() == "false"
    assert str(meta["enable_internet"]).lower() == "true"
    assert meta["dataset_sources"] == ["itsonetieal/clipforge-secrets", "itsonetieal/yt-cookies"]

    nb_kaggle_path = PROJECT_ROOT / "kaggle_kernel" / "clipforge_kaggle.ipynb"
    nb_copy_path = PROJECT_ROOT / "notebooks" / "clipforge_kaggle.ipynb"
    assert nb_kaggle_path.read_text(encoding="utf-8") == nb_copy_path.read_text(encoding="utf-8")

    for nb_path in (nb_kaggle_path, nb_copy_path):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) == 4
        for idx, cell in enumerate(code_cells, start=1):
            compile("".join(cell["source"]), filename=f"{nb_path.name}:cell_{idx}", mode="exec")

    # Smoke-test Cell 3's KEY=VALUE dataset parser without touching real secrets
    cell3_src = "".join(
        [c for c in json.loads(nb_kaggle_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"][2]["source"]
    )
    prefix = cell3_src.split("env_file = _find_secrets_env_file", 1)[0]
    ns: dict[str, Any] = {"Path": Path, "os": os}
    exec(compile(prefix, filename="cell3_helpers", mode="exec"), ns)
    with tempfile.TemporaryDirectory() as tmp:
        ds_dir = Path(tmp)
        sample_env = ds_dir / "clipforge_env.txt"
        sample_env.write_text(
            "\n".join(
                [
                    "# comment line",
                    "",
                    "TEST_CF_A=alpha",
                    'TEST_CF_B="quoted value"',
                    "export TEST_CF_C='single=eq'",
                    "TEST_CF_EMPTY=",
                ]
            ),
            encoding="utf-8",
        )
        found = ns["_find_secrets_env_file"](ds_dir)
        assert found == sample_env
        try:
            loaded = ns["_load_env_file"](found)
            assert loaded == ["TEST_CF_A", "TEST_CF_B", "TEST_CF_C"]
            assert os.environ["TEST_CF_A"] == "alpha"
            assert os.environ["TEST_CF_B"] == "quoted value"
            assert os.environ["TEST_CF_C"] == "single=eq"
            assert "TEST_CF_EMPTY" not in os.environ
        finally:
            for k in ("TEST_CF_A", "TEST_CF_B", "TEST_CF_C"):
                os.environ.pop(k, None)

        # Fallback to *.env when clipforge_env.txt is absent
        sample_env.unlink()
        alt_env = ds_dir / "secrets.env"
        alt_env.write_text("TEST_CF_ALT=ok\n", encoding="utf-8")
        assert ns["_find_secrets_env_file"](ds_dir) == alt_env

    wf = yaml.safe_load((PROJECT_ROOT / ".github" / "workflows" / "autopost.yml").read_text(encoding="utf-8"))
    triggers = wf.get("on") or wf.get(True)
    assert "schedule" not in triggers and "workflow_dispatch" in triggers
    assert "prewarm_only" in triggers["workflow_dispatch"]["inputs"]
    pub_step = next(s for s in wf["jobs"]["autopost"]["steps"] if s.get("id") == "publish_due_clips")
    assert "30 5 * * *" in pub_step["if"] and "inputs.prewarm_only" in pub_step["if"]

    assert extract_youtube_url("/add https://youtu.be/abc123") == "https://youtu.be/abc123"
    assert extract_youtube_url("Check https://www.youtube.com/watch?v=xyz999.") == "https://www.youtube.com/watch?v=xyz999"
    assert extract_youtube_url("hello world") is None
    print("[PASS] (e) Kaggle metadata, dataset secrets parser, synced notebooks, workflow cron, and URL parser verified.")


def test_meta_endpoints_token_normalization_and_skipped_promotion() -> None:
    import httpx

    assert IG_GRAPH_BASE == "https://graph.facebook.com/v21.0"

    # 1. Verify IG uses graph.facebook.com/v21.0 & strips whitespace/newlines/quotes
    seen_ig_urls: list[str] = []
    seen_ig_tokens: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, data: Optional[dict[str, Any]] = None, headers: Optional[dict[str, Any]] = None, **kwargs: Any) -> _FakeResp:
            seen_ig_urls.append(url)
            if data and "access_token" in data:
                seen_ig_tokens.append(str(data["access_token"]))
            if url.endswith("/media"):
                return _FakeResp(200, {"id": "creation_123"})
            if url.endswith("/media_publish"):
                return _FakeResp(200, {"id": "media_999"})
            if url.endswith("/video_reels") and data and data.get("upload_phase") == "start":
                return _FakeResp(200, {"video_id": "fbvid_1", "upload_url": "https://rupload.facebook.com/video-upload/v22.0/fbvid_1"})
            if "rupload.facebook.com" in url:
                assert headers is not None and headers.get("Authorization") == "OAuth EAA_FB_CLEAN"
                return _FakeResp(200, {"success": True})
            if url.endswith("/video_reels") and data and data.get("upload_phase") == "finish":
                return _FakeResp(200, {"success": True})
            return _FakeResp(400, {"error": {"message": "unexpected"}})

        def get(self, url: str, params: Optional[dict[str, Any]] = None, **kwargs: Any) -> _FakeResp:
            seen_ig_urls.append(url)
            if params and "access_token" in params:
                seen_ig_tokens.append(str(params["access_token"]))
            return _FakeResp(200, {"status_code": "FINISHED"})

    fake_ig_token = '  "EAA_IG_SECRET\n_TOKEN"  '
    fake_fb_token = " 'EAA_FB\n_CLEAN' "
    cfg = get_settings(reload=True).model_copy(
        update={
            "ig_user_id": ' "17841400000000000" ',
            "ig_access_token": fake_ig_token,
            "fb_page_id": " '1234567890' ",
            "fb_page_access_token": fake_fb_token,
            "enable_instagram": True,
            "enable_facebook": True,
            "enable_youtube": False,
        }
    )
    with patch.object(httpx, "Client", _FakeClient):
        media_id = publish_instagram_reel("https://example.com/v.mp4", "cap", ["#tag"], cfg)
        fb_id = publish_facebook_reel("https://example.com/v.mp4", "cap", ["#tag"], cfg)

    assert media_id == "media_999" and fb_id == "fbvid_1"
    assert seen_ig_urls[0] == "https://graph.facebook.com/v21.0/17841400000000000/media"
    assert seen_ig_urls[1] == "https://graph.facebook.com/v21.0/creation_123"
    assert seen_ig_urls[2] == "https://graph.facebook.com/v21.0/17841400000000000/media_publish"
    assert all("graph.instagram.com" not in u for u in seen_ig_urls)
    assert seen_ig_tokens[:3] == ["EAA_IG_SECRET_TOKEN"] * 3

    # 2. Verify code 190 safe diagnostics never leak the token
    class _FakeOAuthErrorClient(_FakeClient):
        def post(self, url: str, data: Optional[dict[str, Any]] = None, headers: Optional[dict[str, Any]] = None, **kwargs: Any) -> _FakeResp:
            return _FakeResp(
                400,
                {
                    "error": {
                        "message": "Invalid OAuth access token - Cannot parse access token",
                        "type": "OAuthException",
                        "code": 190,
                    }
                },
            )

    with patch.object(httpx, "Client", _FakeOAuthErrorClient):
        try:
            publish_instagram_reel("https://example.com/v.mp4", "cap", ["#tag"], cfg)
            raise AssertionError("Expected RuntimeError on code 190")
        except RuntimeError as exc:
            err_msg = str(exc)
            assert "AUTH_DIAG host=graph.facebook.com" in err_msg
            assert "token_len=19" in err_msg
            assert "starts_with_EAA=True" in err_msg
            assert "has_whitespace_or_quotes=True" in err_msg
            assert "EAA_IG_SECRET_TOKEN" not in err_msg

    # 3. Verify scheduler promotes previously FB=SKIPPED clip when ENABLE_FACEBOOK=true
    now = datetime.now(timezone.utc)
    rec = QueueRecord(
        id="clip-row-1",
        source_url="https://youtube.com/watch?v=test",
        title="Test Reel",
        caption="desc",
        hashtags=["#test"],
        virality_score=90,
        duration_sec=35.0,
        storage_path="jobs/j1/clip_01.mp4",
        public_video_url="https://example.com/clip_01.mp4",
        scheduled_at=now - timedelta(minutes=5),
        ig_status="PENDING",
        yt_status="SKIPPED",
        fb_status="SKIPPED",
        retry_count=0,
        created_at=now - timedelta(hours=1),
    )

    class _FakeSchedulerBridge:
        def __init__(self, row: QueueRecord) -> None:
            self.row = row
            self.cleaned = False

        def fetch_due_clips(self, limit: int = 1, max_retries: int = 3) -> list[QueueRecord]:
            return [self.row]

        def fetch_clip_by_id(self, clip_id: str) -> Optional[QueueRecord]:
            return self.row

        def count_published_today(self, platform: str) -> int:
            return 0

        def update_clip_status(
            self,
            clip_id: str,
            platform: str,
            status: str,
            remote_id: Optional[str] = None,
            error_message: Optional[str] = None,
            increment_retry: bool = False,
        ) -> QueueRecord:
            status_col, id_col = PLATFORM_COLUMN_MAP[platform]  # type: ignore[index]
            updates: dict[str, Any] = {status_col: status}
            if remote_id:
                updates[id_col] = remote_id
            if increment_retry:
                updates["retry_count"] = self.row.retry_count + 1
            self.row = self.row.model_copy(update=updates)
            return self.row

        def cleanup_storage_if_complete(self, clip_row: QueueRecord) -> bool:
            if any(s == "PENDING" for s in (clip_row.ig_status, clip_row.yt_status, clip_row.fb_status)):
                return False
            self.cleaned = True
            return True

    fake_bridge = _FakeSchedulerBridge(rec)
    summary = run_scheduler_cycle(
        settings=cfg,
        dry_run=False,
        max_per_run=1,
        bridge=fake_bridge,  # type: ignore[arg-type]
        force_outside_window=True,
        publisher_overrides={
            "instagram": lambda _r, _c: "ig_101",
            "facebook": lambda _r, _c: "fb_202",
        },
    )
    assert summary["published"]["clip-row-1"] == {"instagram": "ig_101", "facebook": "fb_202"}
    assert fake_bridge.row.ig_status == "PUBLISHED"
    assert fake_bridge.row.fb_status == "PUBLISHED"
    assert fake_bridge.cleaned is True

    # Completed row (no PENDING columns) must NOT re-promote SKIPPED platforms
    done_row = rec.model_copy(update={"ig_status": "PUBLISHED", "yt_status": "SKIPPED", "fb_status": "SKIPPED"})
    done_bridge = _FakeSchedulerBridge(done_row)
    summary_done = run_scheduler_cycle(
        settings=cfg,
        dry_run=False,
        max_per_run=1,
        bridge=done_bridge,  # type: ignore[arg-type]
        target_clip_id="clip-row-1",
        force_outside_window=True,
        publisher_overrides={
            "instagram": lambda _r, _c: (_ for _ in ()).throw(AssertionError("Should not re-post IG")),
            "facebook": lambda _r, _c: (_ for _ in ()).throw(AssertionError("Should not reopen completed row")),
        },
    )
    assert summary_done["published"] == {}
    print("[PASS] (g) Meta v21.0 endpoint, token normalization, safe code 190 diag, and SKIPPED promotion verified.")


def test_head_of_line_unblocking_and_ist_window_cap() -> None:
    ist_tz = get_ist_tz()
    # 1. Head-of-line queue blocking fix:
    # Clip #1: IG=PUBLISHED, FB=PUBLISHED, YT=PENDING (YT at daily cap 6/6)
    # Clip #2: IG=PENDING, FB=PENDING, YT=PENDING (IG=2/6, FB=3/6)
    now_ist_inside = datetime(2026, 12, 26, 16, 5, 0, tzinfo=ist_tz)
    now_utc_inside = now_ist_inside.astimezone(timezone.utc)
    clip1 = QueueRecord(
        id="clip-1-yt-capped",
        source_url="https://youtube.com/watch?v=c1",
        title="Clip One",
        caption="c1",
        hashtags=["#shorts"],
        virality_score=90,
        duration_sec=35.0,
        storage_path="jobs/j1/clip_01.mp4",
        public_video_url="https://example.com/clip_01.mp4",
        scheduled_at=now_utc_inside - timedelta(hours=4),
        ig_status="PUBLISHED",
        fb_status="PUBLISHED",
        yt_status="PENDING",
        retry_count=0,
        created_at=now_utc_inside - timedelta(hours=6),
    )
    clip2 = clip1.model_copy(
        update={
            "id": "clip-2-eligible",
            "title": "Clip Two",
            "storage_path": "jobs/j1/clip_02.mp4",
            "public_video_url": "https://example.com/clip_02.mp4",
            "scheduled_at": now_utc_inside - timedelta(hours=2),
            "ig_status": "PENDING",
            "fb_status": "PENDING",
            "yt_status": "PENDING",
        }
    )

    class _FakeMultiClipBridge:
        def __init__(self, rows: list[QueueRecord], counts: dict[str, int]) -> None:
            self.rows = {r.id: r for r in rows}
            self.order = [r.id for r in rows]
            self.counts = dict(counts)
            self.cleaned: list[str] = []
            self.seen_fetch_limit = 0

        def fetch_due_clips(
            self, limit: int = 25, max_retries: int = 3, now_utc: Optional[datetime] = None
        ) -> list[QueueRecord]:
            self.seen_fetch_limit = limit
            return [self.rows[cid] for cid in self.order][:limit]

        def fetch_clip_by_id(self, clip_id: str) -> Optional[QueueRecord]:
            return self.rows.get(clip_id)

        def count_published_today(self, platform: str, now_utc: Optional[datetime] = None) -> int:
            return self.counts[platform]

        def update_clip_status(
            self,
            clip_id: str,
            platform: str,
            status: str,
            remote_id: Optional[str] = None,
            error_message: Optional[str] = None,
            increment_retry: bool = False,
        ) -> QueueRecord:
            status_col, id_col = PLATFORM_COLUMN_MAP[platform]  # type: ignore[index]
            updates: dict[str, Any] = {status_col: status}
            if remote_id:
                updates[id_col] = remote_id
            if status == "PUBLISHED":
                self.counts[platform] += 1
            if increment_retry:
                updates["retry_count"] = self.rows[clip_id].retry_count + 1
            self.rows[clip_id] = self.rows[clip_id].model_copy(update=updates)
            return self.rows[clip_id]

        def cleanup_storage_if_complete(self, clip_row: QueueRecord) -> bool:
            if any(s == "PENDING" for s in (clip_row.ig_status, clip_row.yt_status, clip_row.fb_status)):
                return False
            self.cleaned.append(clip_row.storage_path)
            return True

    cfg = get_settings(reload=True).model_copy(
        update={
            "enable_youtube": True,
            "enable_instagram": True,
            "enable_facebook": True,
            "max_daily_posts_per_platform": 6,
            "publish_window_start_ist": 12,
            "publish_window_end_ist": 23,
        }
    )
    multi_bridge = _FakeMultiClipBridge(
        [clip1, clip2],
        {"youtube": 6, "instagram": 2, "facebook": 3},
    )
    res = run_scheduler_cycle(
        settings=cfg,
        dry_run=False,
        max_per_run=1,
        bridge=multi_bridge,  # type: ignore[arg-type]
        now_utc=now_utc_inside,
        publisher_overrides={
            "youtube": lambda _r, _c: (_ for _ in ()).throw(AssertionError("YT is capped")),
            "instagram": lambda _r, _c: "ig_clip2",
            "facebook": lambda _r, _c: "fb_clip2",
        },
    )
    assert multi_bridge.seen_fetch_limit >= 25
    assert res["deferred_clips"] == ["clip-1-yt-capped"]
    assert res["processed_eligible"] == 1
    assert res["published"] == {"clip-2-eligible": {"instagram": "ig_clip2", "facebook": "fb_clip2"}}
    # Clip #1 must remain untouched and retained for YouTube; Clip #2 also retains MP4 for YouTube.
    assert multi_bridge.rows["clip-1-yt-capped"].yt_status == "PENDING"
    assert multi_bridge.rows["clip-2-eligible"].ig_status == "PUBLISHED"
    assert multi_bridge.rows["clip-2-eligible"].fb_status == "PUBLISHED"
    assert multi_bridge.rows["clip-2-eligible"].yt_status == "PENDING"
    assert multi_bridge.cleaned == []

    # 2. IST publishing window guard (11:59 IST deferred, 12:00 & 23:59 allowed, override bypasses)
    t_before = datetime(2026, 12, 26, 11, 59, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_start = datetime(2026, 12, 26, 12, 0, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_end = datetime(2026, 12, 26, 23, 59, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_night = datetime(2026, 12, 27, 0, 1, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    assert not is_within_ist_publish_window(t_before, 12, 23)
    assert is_within_ist_publish_window(t_start, 12, 23)
    assert is_within_ist_publish_window(t_end, 12, 23)
    assert not is_within_ist_publish_window(t_night, 12, 23)

    res_deferred = run_scheduler_cycle(
        settings=cfg,
        dry_run=False,
        max_per_run=1,
        bridge=multi_bridge,  # type: ignore[arg-type]
        now_utc=t_before,
        force_outside_window=False,
    )
    assert res_deferred["window_deferred"] is True and res_deferred["published"] == {}

    # Manual override bypasses window cleanly
    res_forced = run_scheduler_cycle(
        settings=cfg,
        dry_run=False,
        max_per_run=1,
        bridge=_FakeMultiClipBridge([clip2], {"youtube": 0, "instagram": 0, "facebook": 0}),  # type: ignore[arg-type]
        now_utc=t_night,
        force_outside_window=True,
        publisher_overrides={
            "youtube": lambda _r, _c: "yt_forced",
            "instagram": lambda _r, _c: "ig_forced",
            "facebook": lambda _r, _c: "fb_forced",
        },
    )
    assert res_forced["window_deferred"] is False
    assert res_forced["published"]["clip-2-eligible"] == {
        "youtube": "yt_forced",
        "instagram": "ig_forced",
        "facebook": "fb_forced",
    }

    # 3. IST calendar-day boundary resets cleanly at 00:00 IST (prevents cron-jitter stalls)
    cutoff_utc = ist_day_start_utc(datetime(2026, 12, 26, 12, 0, 0, tzinfo=ist_tz).astimezone(timezone.utc))
    assert cutoff_utc == datetime(2026, 12, 25, 18, 30, 0, tzinfo=timezone.utc)
    yesterday_jitter_pub = datetime(2026, 12, 25, 12, 18, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    today_pub = datetime(2026, 12, 26, 12, 0, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    assert yesterday_jitter_pub < cutoff_utc <= today_pub

    # Peak slot snapping check
    slot_morning = next_ist_peak_slot(datetime(2026, 12, 26, 11, 15, 0, tzinfo=ist_tz).astimezone(timezone.utc))
    assert slot_morning.astimezone(ist_tz).hour == 12 and slot_morning.astimezone(ist_tz).minute == 0
    slot_next_day = next_ist_peak_slot(datetime(2026, 12, 26, 22, 0, 0, tzinfo=ist_tz).astimezone(timezone.utc), inclusive=False)
    assert slot_next_day.astimezone(ist_tz).day == 27 and slot_next_day.astimezone(ist_tz).hour == 12
    print("[PASS] (h) Head-of-line queue unblocking, IST window guard, 00:00 IST reset & peak slot snap verified.")


def test_ytdlp_drm_false_positive_fallback() -> None:
    import types
    import core.ingest as ing

    dummy_token = "FAKE_COOKIE_NEVER_LEAK_999"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        job_dir = tmp_path / "job_drm"
        job_dir.mkdir()
        cookie_src = tmp_path / "cookies.txt"
        cookie_src.write_text(
            f"# Netscape HTTP Cookie File\n.example.com\tTRUE\t/\tTRUE\t0\tSID\t{dummy_token}\n",
            encoding="utf-8",
        )

        # Case 1: DRM on client #1 (cookies) + format unavailable on #2 (cookies) -> succeeds on #3 (cookie-less default)
        calls: list[tuple[Any, bool]] = []

        class _FakeYDLRecover:
            def __init__(self, opts: dict[str, Any]) -> None:
                self.opts = opts
                calls.append((opts.get("extractor_args"), "cookiefile" in opts))

            def __enter__(self) -> "_FakeYDLRecover":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
                if len(calls) == 1:
                    raise RuntimeError("ERROR: [youtube] j6ylwlS3QKk: This video is DRM protected")
                if len(calls) == 2:
                    raise RuntimeError("ERROR: Requested format is not available. Use --list-formats")
                (job_dir / "source.mp4").write_bytes(b"mp4")
                return {"title": "Recovered Video", "uploader": "Channel"}

        with patch.dict(sys.modules, {"yt_dlp": types.SimpleNamespace(YoutubeDL=_FakeYDLRecover)}):
            vpath, title, _ = ing._download_url_with_ytdlp(
                "https://youtu.be/j6ylwlS3QKk", job_dir, cookie_src, 1080, True
            )

        assert vpath.name == "source.mp4" and title == "Recovered Video"
        assert calls == [
            (None, True),
            ({"youtube": {"player_client": ["tv", "web_embedded"]}}, True),
            (None, False),
        ], f"Unexpected fallback sequence: {calls}"
        assert not ing._tmp_cookies_path().exists()

        # Case 2: All 5 clients fail -> concise summary of all attempted clients, zero cookie leak
        all_calls: list[bool] = []

        class _FakeYDLAllFail:
            def __init__(self, opts: dict[str, Any]) -> None:
                all_calls.append("cookiefile" in opts)

            def __enter__(self) -> "_FakeYDLAllFail":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
                raise RuntimeError("ERROR: [youtube] j6ylwlS3QKk: This video is DRM protected")

        with patch.dict(sys.modules, {"yt_dlp": types.SimpleNamespace(YoutubeDL=_FakeYDLAllFail)}):
            try:
                ing._download_url_with_ytdlp(
                    "https://youtu.be/j6ylwlS3QKk", job_dir, cookie_src, 1080, True
                )
                raise AssertionError("Expected RuntimeError when all clients fail")
            except RuntimeError as exc:
                msg = str(exc)
                assert "5 attempt(s)" in msg
                for label in ("default(cookies=on)", "tv,web_embedded(cookies=on)", "default_nocookies(cookies=off)", "tv_simply,mweb(cookies=off)", "android,ios(cookies=off)"):
                    assert label in msg, f"Missing {label} in summary: {msg}"
                assert dummy_token not in msg
        assert all_calls == [True, True, False, False, False]
        assert not ing._tmp_cookies_path().exists()

    print("[PASS] (i) False-positive DRM fallback to cookie-less client & 5-client error summary verified.")


def test_cpu_groq_whisper_and_permanent_skip() -> None:
    import types
    from core.ingest import PermanentSourceError
    from core.renderer import _encoder_args, detect_nvenc_support
    from core.transcribe import parse_groq_verbose_response, transcribe_audio

    # 1. Verify CPU libx264 encoder args (no NVENC/CUDA flags)
    assert detect_nvenc_support() is False
    enc = _encoder_args("h264_nvenc", fps=30, max_video_kbps=3500)
    assert enc[0:2] == ["-c:v", "libx264"]
    assert "-preset" in enc and enc[enc.index("-preset") + 1] == "veryfast"
    assert "-crf" in enc and enc[enc.index("-crf") + 1] == "23"
    assert "-pix_fmt" in enc and enc[enc.index("-pix_fmt") + 1] == "yuv420p"
    assert "-threads" in enc and enc[enc.index("-threads") + 1] == "0"
    assert all(bad not in enc for bad in ("h264_nvenc", "-cq", "-rc", "cuda"))

    # 2. Verify Groq chunked verbose_json mapping + cumulative timestamp offset
    fake_chunk1 = types.SimpleNamespace(
        language="hindi",
        duration=1800.0,
        text="Hello world",
        segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": "Hello world"}],
        words=[
            {"word": "Hello", "start": 0.1, "end": 0.6},
            {"word": "world", "start": 0.7, "end": 1.3},
        ],
    )
    fake_chunk2 = types.SimpleNamespace(
        language="hindi",
        duration=120.0,
        text="Second chunk",
        segments=[{"id": 0, "start": 0.5, "end": 3.0, "text": "Second chunk"}],
        words=[
            {"word": "Second", "start": 0.5, "end": 1.2},
            {"word": "chunk", "start": 1.4, "end": 2.4},
        ],
    )
    segs1, words1, lang1, dur1 = parse_groq_verbose_response(fake_chunk1, offset_sec=0.0, next_segment_id=0)
    segs2, words2, _lang2, _dur2 = parse_groq_verbose_response(fake_chunk2, offset_sec=dur1, next_segment_id=len(segs1))
    assert lang1 == "hindi" and len(segs1) == 1 and len(segs2) == 1
    assert segs2[0].id == 1
    assert segs2[0].start == 1800.5 and segs2[0].end == 1803.0
    assert words2[0].start == 1800.5 and words2[1].end == 1802.4
    assert len(segs1[0].words) == 2 and len(segs2[0].words) == 2

    # 2b. Mock transcribe_audio with 2 chunks verifying API call args + cache write
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dummy_audio = tmp_path / "audio.wav"
        dummy_audio.write_bytes(b"RIFF")
        c1 = tmp_path / "chunk_000.mp3"
        c2 = tmp_path / "chunk_001.mp3"
        c1.write_bytes(b"ID31")
        c2.write_bytes(b"ID32")
        seen_kwargs: list[dict[str, Any]] = []
        responses = [fake_chunk1, fake_chunk2]

        class _FakeTranscriptions:
            def create(self, **kw: Any) -> Any:
                seen_kwargs.append(kw)
                return responses[len(seen_kwargs) - 1]

        fake_client = types.SimpleNamespace(
            audio=types.SimpleNamespace(transcriptions=_FakeTranscriptions())
        )
        with (
            patch("core.transcribe.extract_compressed_mp3_for_groq", return_value=c1),
            patch("core.transcribe.split_audio_into_chunks", return_value=[c1, c2]),
            patch("core.transcribe._probe_audio_duration_sec", side_effect=[0.0, 1800.0, 120.0]),
        ):
            tx = transcribe_audio(
                audio_path=dummy_audio,
                cache_path=tmp_path / "transcript.json",
                groq_client=fake_client,
                model_size="medium",  # Old local model name should safely fall back to Groq turbo
            )
        assert tx.model_used == "whisper-large-v3-turbo"
        assert tx.device_used == "groq_api"
        assert tx.duration_sec == 1920.0
        assert len(tx.segments) == 2 and len(tx.words) == 4
        assert tx.words[2].start == 1800.5
        assert seen_kwargs[0]["response_format"] == "verbose_json"
        assert seen_kwargs[0]["timestamp_granularities"] == ["word", "segment"]
        assert (tmp_path / "transcript.json").is_file()

    # 3. Verify PermanentSourceError marks source FAILED, alerts Telegram, skips to next FIFO video, and clears lock
    bridge = _FakeAutonomousBridge()
    v1, _, _ = bridge.enqueue_source_video("https://youtube.com/watch?v=drmdead1111")
    v2, _, _ = bridge.enqueue_source_video("https://youtube.com/watch?v=goodvid2222")
    alerts: list[tuple[str, str]] = []
    settings = get_settings(reload=True).model_copy(
        update={
            "supabase_url": "https://example.supabase.co",
            "supabase_service_key": "fake-service-key-for-unit-test",
            "gemini_api_key": "fake-gemini-key-for-unit-test",
            "groq_api_key": "fake-groq-key-for-unit-test",
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dummy_video = tmp_path / "source.mp4"
        dummy_audio = tmp_path / "audio.wav"
        dummy_video.write_bytes(b"mp4")
        dummy_audio.write_bytes(b"wav")
        fake_tx = TranscriptResult(
            language="hi",
            duration_sec=300.0,
            segments=[TranscriptSegment(id=0, start=0.0, end=5.0, text="Test", words=[WordTimestamp(word="Test", start=0.0, end=0.5)])],
        )
        new_clip = _make_clip("good_clip_01", 10.0, 52.0, score=93)

        def fake_ingest(source: Any, work_root: Path, cookies_path: Any = None) -> IngestResult:
            if "drmdead1111" in str(source):
                raise PermanentSourceError("ERROR: [youtube] drmdead1111: This video is DRM protected")
            return IngestResult(
                job_id="job_good",
                job_dir=tmp_path,
                source_url=str(source),
                title="Good Video",
                video_path=dummy_video,
                audio_path=dummy_audio,
                duration_sec=300.0,
                width=1280,
                height=720,
                fps=30.0,
            )

        def fake_render(**kwargs: Any) -> tuple[list[RenderedClip], Path]:
            rc = RenderedClip(
                clip_id=new_clip.clip_id,
                output_path=dummy_video,
                duration_sec=42.0,
                file_size_bytes=2_000_000,
                encoder_used="libx264",
                plan=new_clip,
            )
            rep = tmp_path / "render_report.json"
            rep.write_text("{}", encoding="utf-8")
            return [rc], rep

        with (
            patch("run_pipeline.SupabaseBridge", return_value=bridge),
            patch("run_pipeline.ingest_source", side_effect=fake_ingest),
            patch("run_pipeline.transcribe_audio", return_value=fake_tx),
            patch("run_pipeline.direct_clips_with_exhaustion", return_value=([new_clip], False)),
            patch("run_pipeline.render_job_clips", side_effect=fake_render),
            patch("run_pipeline.send_alert", side_effect=lambda t, m, **kw: alerts.append((t, m))),
        ):
            code = _run_auto_source_pipeline(
                console=_make_console(),
                settings=settings,
                max_clips=6,
                interval_hours=2,
                cookies_path=None,
                stop_after="publish",
            )

    assert code == 0
    assert bridge.sources[v1.id].status == "FAILED"
    assert "DRM protected" in (bridge.sources[v1.id].last_error or "")
    assert bridge.sources[v2.id].status == "ACTIVE"
    assert bridge.sources[v2.id].total_clips_generated == 1
    assert bridge.lock_cleared_count == 1
    assert any("Skipped" in title for title, _ in alerts)

    # 4. Verify YouTube bot/cookie errors are NOT treated as permanent FAILED errors
    from core.ingest import YouTubeAuthBotError, is_permanent_source_error, is_youtube_auth_bot_error

    bot_err = YouTubeAuthBotError("Sign in to confirm you're not a bot")
    ip_err = RuntimeError("YouTube blocked datacenter IP after all fallback clients")
    drm_err = RuntimeError("ERROR: [youtube] xyz: This video is DRM protected")
    assert is_youtube_auth_bot_error(bot_err) and not is_permanent_source_error(bot_err)
    assert is_youtube_auth_bot_error(ip_err) and not is_permanent_source_error(ip_err)
    assert is_permanent_source_error(drm_err) and not is_youtube_auth_bot_error(drm_err)

    bot_bridge = _FakeAutonomousBridge()
    bv, _, _ = bot_bridge.enqueue_source_video("https://youtube.com/watch?v=botblock999")
    bot_alerts: list[tuple[str, str]] = []
    with (
        patch("run_pipeline.SupabaseBridge", return_value=bot_bridge),
        patch("run_pipeline.ingest_source", side_effect=bot_err),
        patch("run_pipeline.send_alert", side_effect=lambda t, m, **kw: bot_alerts.append((t, m))),
    ):
        bot_code = _run_auto_source_pipeline(
            console=_make_console(),
            settings=settings,
            max_clips=6,
            interval_hours=2,
            cookies_path=None,
            stop_after="publish",
        )
    assert bot_code == 0
    assert bot_bridge.sources[bv.id].status == "ACTIVE"
    assert bot_bridge.lock_cleared_count == 1
    assert any("YouTube cookies expired" in title for title, _ in bot_alerts)
    print("[PASS] (j) CPU libx264 flags, Groq chunked offset mapping, permanent error auto-skip, and bot/cookie ACTIVE hold + alert verified.")


def test_groq_window_slicing_cache_and_quota_fallback() -> None:
    import types
    from core.transcribe import (
        AUDIO_SLICE_OVERLAP_SEC,
        MAX_AUDIO_SLICE_SEC,
        GroqQuotaExhaustedError,
        compute_audio_windows,
        transcribe_audio,
    )

    # 1. Exact 51-minute (3082s) sequential window plan (<=1440s each, 30s overlap)
    assert MAX_AUDIO_SLICE_SEC == 1440 and AUDIO_SLICE_OVERLAP_SEC == 30
    wins = compute_audio_windows(3082.0)
    assert wins == [(0.0, 1440.0), (1410.0, 2850.0), (2820.0, 3082.0)], f"Unexpected windows: {wins}"
    assert all((e - s) <= 1440.0 for s, e in wins)
    assert compute_audio_windows(900.0) == [(0.0, 900.0)]

    # 2. Duration clamp + 413/429 retry once with whisper-large-v3 + GroqQuotaExhaustedError
    class _QuotaErr(Exception):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(msg)
            self.status_code = code

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dummy_audio = tmp_path / "long_51m.wav"
        dummy_audio.write_bytes(b"RIFF")
        slice_mp3 = tmp_path / "slice.mp3"
        slice_mp3.write_bytes(b"ID3")

        seen_models: list[str] = []
        seen_extract_args: list[tuple[float, Optional[float]]] = []
        ok_resp = types.SimpleNamespace(
            language="hi",
            duration=1440.0,
            text="Joke line",
            segments=[{"id": 0, "start": 2.0, "end": 5.0, "text": "Joke line"}],
            words=[{"word": "Joke", "start": 2.0, "end": 2.6}],
        )

        class _RetryTranscriptions:
            def create(self, **kw: Any) -> Any:
                seen_models.append(kw["model"])
                if kw["model"] == "whisper-large-v3-turbo":
                    raise _QuotaErr(413, "413 rate_limit_exceeded ASPH limit 1800s")
                return ok_resp

        def _fake_extract(inp: Path, out: Path, start_sec: float = 0.0, duration_sec: Optional[float] = None) -> Path:
            seen_extract_args.append((start_sec, duration_sec))
            return slice_mp3

        fake_client = types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=_RetryTranscriptions()))
        with (
            patch("core.transcribe._probe_audio_duration_sec", side_effect=[3082.0, 1440.0]),
            patch("core.transcribe.extract_audio_slice_mp3_for_groq", side_effect=_fake_extract),
            patch("core.transcribe.split_audio_into_chunks", return_value=[slice_mp3]),
        ):
            tx = transcribe_audio(
                audio_path=dummy_audio,
                cache_path=tmp_path / "w1.json",
                groq_client=fake_client,
                start_sec=1410.0,
                end_sec=3082.0,  # Intentionally > 1440s to verify hard cap clamp!
            )
        assert seen_extract_args == [(1410.0, 1440.0)], f"Expected clamped 1440s slice, got {seen_extract_args}"
        assert seen_models == ["whisper-large-v3-turbo", "whisper-large-v3"]
        assert tx.model_used == "whisper-large-v3"
        assert tx.words[0].start == 1412.0  # 2.0s + 1410.0s absolute offset!

        # Both models exhausted -> raises GroqQuotaExhaustedError
        class _AlwaysQuota:
            def create(self, **kw: Any) -> Any:
                raise _QuotaErr(429, "Too many requests ASPH")

        fake_exhausted = types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=_AlwaysQuota()))
        try:
            with (
                patch("core.transcribe._probe_audio_duration_sec", side_effect=[3082.0, 1440.0]),
                patch("core.transcribe.extract_audio_slice_mp3_for_groq", side_effect=_fake_extract),
                patch("core.transcribe.split_audio_into_chunks", return_value=[slice_mp3]),
            ):
                transcribe_audio(
                    audio_path=dummy_audio,
                    cache_path=tmp_path / "w_fail.json",
                    groq_client=fake_exhausted,
                    start_sec=0.0,
                )
            raise AssertionError("Expected GroqQuotaExhaustedError")
        except GroqQuotaExhaustedError:
            pass

    # 3. Multi-run 51-min autonomous lifecycle: W0 -> quota warn (stays ACTIVE) -> W1 -> W2 cache hit (EXHAUSTED)
    class _CachingFakeBridge(_FakeAutonomousBridge):
        def __init__(self) -> None:
            super().__init__()
            self.cache_store: dict[str, str] = {}

        def upload_transcript_cache(self, storage_path: str, payload_json: str) -> str:
            self.cache_store[storage_path] = payload_json
            return storage_path

        def download_transcript_cache(self, storage_path: str) -> Optional[str]:
            return self.cache_store.get(storage_path)

    bridge = _CachingFakeBridge()
    src_url = "https://youtu.be/Ay4UvE4_hcU"
    vid, _, _ = bridge.enqueue_source_video(src_url)
    alerts: list[tuple[str, str]] = []
    settings = get_settings(reload=True).model_copy(
        update={
            "supabase_url": "https://example.supabase.co",
            "supabase_service_key": "fake-service-key-for-unit-test",
            "gemini_api_key": "fake-gemini-key-for-unit-test",
            "groq_api_key": "fake-groq-key-for-unit-test",
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dummy_video = tmp_path / "source.mp4"
        dummy_audio = tmp_path / "audio.wav"
        dummy_video.write_bytes(b"mp4")
        dummy_audio.write_bytes(b"wav")

        # Pre-seed Window 2 cache to verify Run 4 uses 0 Groq calls
        w2_tx = TranscriptResult(
            language="hi",
            duration_sec=3082.0,
            segments=[TranscriptSegment(id=0, start=2825.0, end=2830.0, text="Finale", words=[WordTimestamp(word="Finale", start=2825.0, end=2825.8)])],
        )
        bridge.upload_transcript_cache("transcripts/Ay4UvE4_hcU/w_2820_3082.json", json.dumps(w2_tx.model_dump(mode="json")))

        def _fake_ingest_51m(source: Any, work_root: Path, cookies_path: Any = None) -> IngestResult:
            return IngestResult(
                job_id="yt_ay4uve4_hcu_test",
                job_dir=tmp_path,
                source_url=src_url,
                title="51 Min Standup",
                video_path=dummy_video,
                audio_path=dummy_audio,
                duration_sec=3082.0,
                width=1280,
                height=720,
                fps=30.0,
            )

        transcribe_calls: list[tuple[float, Optional[float]]] = []
        tx_mode = {"fail_quota": False}

        def _fake_tx(audio_path: Path, **kw: Any) -> TranscriptResult:
            s = float(kw.get("start_sec", 0.0))
            e = kw.get("end_sec")
            transcribe_calls.append((s, e))
            if tx_mode["fail_quota"]:
                raise GroqQuotaExhaustedError("429 ASPH exhausted")
            return TranscriptResult(
                language="hi",
                duration_sec=float(e or 1440.0),
                segments=[TranscriptSegment(id=0, start=s + 10.0, end=s + 15.0, text="Bit", words=[WordTimestamp(word="Bit", start=s + 10.0, end=s + 10.5)])],
            )

        def _fake_direct(**kw: Any) -> tuple[list[ClipPlan], bool]:
            tx_in: TranscriptResult = kw["transcript"]
            base = tx_in.segments[0].start
            return [_make_clip(f"clip_{int(base)}", base, base + 42.0, score=90)], True

        def _fake_render(**kw: Any) -> tuple[list[RenderedClip], Path]:
            plan: ClipPlan = kw["manifest"].clips[0]
            rc = RenderedClip(
                clip_id=plan.clip_id,
                output_path=dummy_video,
                duration_sec=42.0,
                file_size_bytes=2_000_000,
                encoder_used="libx264",
                plan=plan,
            )
            rep = tmp_path / "render_report.json"
            rep.write_text("{}", encoding="utf-8")
            return [rc], rep

        with (
            patch("run_pipeline.SupabaseBridge", return_value=bridge),
            patch("run_pipeline.ingest_source", side_effect=_fake_ingest_51m),
            patch("run_pipeline.transcribe_audio", side_effect=_fake_tx),
            patch("run_pipeline.direct_clips_with_exhaustion", side_effect=_fake_direct),
            patch("run_pipeline.render_job_clips", side_effect=_fake_render),
            patch("run_pipeline.send_alert", side_effect=lambda t, m, **kw: alerts.append((t, m))),
        ):
            # Run 1: Window 0 (0-1440s) -> cached, next=1, stays ACTIVE
            assert _run_auto_source_pipeline(_make_console(), settings, 6, 2, None, "publish") == 0
            assert bridge.sources[vid.id].status == "ACTIVE"
            assert "transcripts/Ay4UvE4_hcU/w_0_1440.json" in bridge.cache_store
            assert bridge.state[f"source_window_progress_{vid.id}"]["next_window_index"] == 1

            # Run 2: Window 1 hits Groq 429 quota -> stays ACTIVE, alert sent, lock cleared, next stays 1
            tx_mode["fail_quota"] = True
            assert _run_auto_source_pipeline(_make_console(), settings, 6, 2, None, "publish") == 0
            assert bridge.sources[vid.id].status == "ACTIVE"
            assert bridge.state[f"source_window_progress_{vid.id}"]["next_window_index"] == 1
            assert any("Groq hourly audio quota reached" in title for title, _ in alerts)

            # Run 3: Window 1 succeeds -> cached, next=2, still ACTIVE
            tx_mode["fail_quota"] = False
            assert _run_auto_source_pipeline(_make_console(), settings, 6, 2, None, "publish") == 0
            assert bridge.sources[vid.id].status == "ACTIVE"
            assert "transcripts/Ay4UvE4_hcU/w_1410_2850.json" in bridge.cache_store
            assert bridge.state[f"source_window_progress_{vid.id}"]["next_window_index"] == 2

            # Run 4: Window 2 hits Supabase cache (0 extra transcribe calls!) -> EXHAUSTED
            calls_before = len(transcribe_calls)
            assert _run_auto_source_pipeline(_make_console(), settings, 6, 2, None, "publish") == 0
            assert len(transcribe_calls) == calls_before
            assert bridge.sources[vid.id].status == "EXHAUSTED"
            assert bridge.lock_cleared_count == 4

    print("[PASS] (k) 24-min window slicing, 30s overlap, Supabase transcript cache, 413/429 whisper-large-v3 fallback, and quota-safe ACTIVE hold verified.")


def test_multiwindow_unique_paths_grace_lookahead_and_spacing() -> None:
    from publisher.supabase_bridge import SupabaseBridge, _parse_iso_dt, build_unique_storage_path

    # 0. Python 3.10 safety on PostgreSQL 5-digit fractional seconds
    parsed_pg = _parse_iso_dt("2027-01-02T06:32:46.11841+00:00")
    assert parsed_pg.microsecond == 118410

    # 1. Multi-window unique paths never collide even when renderer emitted clip_01.mp4/clip_02.mp4
    p_w1_1 = _make_clip("w1_c1", 100.0, 142.0)
    p_w1_2 = _make_clip("w1_c2", 200.0, 242.0)
    p_w2_1 = _make_clip("w2_c1", 1410.0, 1452.0)
    p_w2_2 = _make_clip("w2_c2", 1510.0, 1552.0)
    paths = [
        build_unique_storage_path("yt_vid1", "clip_01.mp4", p_w1_1, window_index=1),
        build_unique_storage_path("yt_vid1", "clip_02.mp4", p_w1_2, window_index=1),
        build_unique_storage_path("yt_vid1", "clip_01.mp4", p_w2_1, window_index=2),
        build_unique_storage_path("yt_vid1", "clip_02.mp4", p_w2_2, window_index=2),
    ]
    assert len(set(paths)) == 4, f"Expected 4 unique paths, got {paths}"
    assert paths[0] == "jobs/yt_vid1/w01_clip_01_100-142.mp4"
    assert paths[2] == "jobs/yt_vid1/w02_clip_01_1410-1452.mp4"
    # Already-stamped renderer filename is preserved without double-suffixing
    assert (
        build_unique_storage_path("yt_vid1", "w03_clip_01_2820-2862.mp4", p_w2_1, window_index=3)
        == "jobs/yt_vid1/w03_clip_01_2820-2862.mp4"
    )

    # 2. Enqueue scheduling & non-destructive duplicate protection
    ist_tz = get_ist_tz()
    t_1600 = datetime(2027, 1, 2, 16, 0, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_1622 = datetime(2027, 1, 2, 16, 22, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_1800 = datetime(2027, 1, 2, 18, 0, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_1810 = datetime(2027, 1, 2, 18, 10, 0, tzinfo=ist_tz).astimezone(timezone.utc)
    t_1822 = datetime(2027, 1, 2, 18, 22, 0, tzinfo=ist_tz).astimezone(timezone.utc)

    from core.models import ClipManifest

    class _FakeScheduleBridge(SupabaseBridge):
        def __init__(self, settings: Any) -> None:
            self.settings = settings
            self.rows_by_path: dict[str, QueueRecord] = {}
            self.rows_by_id: dict[str, QueueRecord] = {}
            self.last_pub: Optional[datetime] = t_1600
            self.counts: dict[str, int] = {"youtube": 0, "instagram": 0, "facebook": 0}
            self._seq = 0

        def upload_clip_video(self, local_path: Path, storage_path: str, max_size_mb: float = 48.0) -> str:
            return f"https://example.com/{storage_path}"

        def _get_pending_queue_bounds(self) -> tuple[int, Optional[dict[str, Any]], Optional[datetime]]:
            pending = sorted(
                (r for r in self.rows_by_id.values() if "PENDING" in (r.ig_status, r.yt_status, r.fb_status)),
                key=lambda r: (r.scheduled_at, r.created_at),
            )
            if not pending:
                return 0, None, None
            e = pending[0]
            return (
                len(pending),
                {"id": e.id, "scheduled_at": e.scheduled_at.isoformat(), "retry_count": e.retry_count},
                max(r.scheduled_at for r in pending),
            )

        def fetch_clip_by_storage_path(self, storage_path: str) -> Optional[QueueRecord]:
            return self.rows_by_path.get(storage_path)

        def insert_queue_row(self, payload: dict[str, Any]) -> QueueRecord:
            sp = payload["storage_path"]
            if sp in self.rows_by_path:
                # Mirror resolution=ignore-duplicates: preserve original row & scheduled_at!
                return self.rows_by_path[sp]
            self._seq += 1
            rec = QueueRecord(
                id=f"row-{self._seq}",
                created_at=t_1622 + timedelta(seconds=self._seq),
                **payload,
            )
            self.rows_by_path[sp] = rec
            self.rows_by_id[rec.id] = rec
            return rec

        def fetch_due_clips(
            self,
            limit: int = 25,
            max_retries: int = 3,
            grace_minutes: Optional[int] = None,
            now_utc: Optional[datetime] = None,
        ) -> list[QueueRecord]:
            ref = now_utc or t_1800
            gm = grace_minutes if grace_minutes is not None else self.settings.due_grace_minutes
            cutoff = ref + timedelta(minutes=gm)
            return sorted(
                (
                    r
                    for r in self.rows_by_id.values()
                    if "PENDING" in (r.ig_status, r.yt_status, r.fb_status)
                    and r.retry_count < max_retries
                    and r.scheduled_at <= cutoff
                ),
                key=lambda r: (r.scheduled_at, r.created_at),
            )[:limit]

        def fetch_clip_by_id(self, clip_id: str) -> Optional[QueueRecord]:
            return self.rows_by_id.get(clip_id)

        def get_last_published_at(self) -> Optional[datetime]:
            return self.last_pub

        def count_published_today(self, platform: str, now_utc: Optional[datetime] = None) -> int:
            return self.counts[platform]

        def update_clip_status(
            self,
            clip_id: str,
            platform: str,
            status: str,
            remote_id: Optional[str] = None,
            error_message: Optional[str] = None,
            increment_retry: bool = False,
        ) -> QueueRecord:
            col, id_col = PLATFORM_COLUMN_MAP[platform]  # type: ignore[index]
            upd: dict[str, Any] = {col: status}
            if remote_id:
                upd[id_col] = remote_id
            if status == "PUBLISHED":
                self.counts[platform] += 1
                self.last_pub = t_1800
                upd["published_at"] = t_1800
            row = self.rows_by_id[clip_id].model_copy(update=upd)
            self.rows_by_id[clip_id] = row
            self.rows_by_path[row.storage_path] = row
            return row

        def cleanup_storage_if_complete(self, clip_row: QueueRecord) -> bool:
            return not any(s == "PENDING" for s in (clip_row.ig_status, clip_row.yt_status, clip_row.fb_status))

    cfg = get_settings(reload=True).model_copy(
        update={
            "enable_youtube": True,
            "enable_instagram": True,
            "enable_facebook": False,
            "post_interval_hours": 2,
            "due_grace_minutes": 45,
            "max_daily_posts_per_platform": 6,
            "publish_window_start_ist": 12,
            "publish_window_end_ist": 23,
        }
    )
    sb = _FakeScheduleBridge(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        dummy_mp4 = Path(tmp) / "clip_01.mp4"
        dummy_mp4.write_bytes(b"mp4")
        m1 = ClipManifest(
            source_url="https://youtu.be/vid1",
            source_title="Multi Window",
            source_duration_sec=3600.0,
            clips=[p_w1_1, p_w1_2],
        )
        rep1 = {"job_id": "yt_vid1", "clips": [{"clip_id": "w1_c1", "output_path": str(dummy_mp4)}, {"clip_id": "w1_c2", "output_path": str(dummy_mp4)}]}
        enq1 = sb.enqueue_rendered_clips(m1, rep1, interval_hours=2, window_index=1, now_utc=t_1622)
        assert len(enq1) == 2
        # Queue was empty -> clip 1 scheduled NOW (16:22), clip 2 at 18:22!
        assert enq1[0].scheduled_at == t_1622
        assert enq1[1].scheduled_at == t_1822
        orig_w1_sched = enq1[0].scheduled_at

        # Window 2 arrives with clip_01.mp4 & clip_02.mp4 -> MUST NOT overwrite Window 1 rows!
        m2 = ClipManifest(
            source_url="https://youtu.be/vid1",
            source_title="Multi Window",
            source_duration_sec=3600.0,
            clips=[p_w2_1, p_w2_2],
        )
        rep2 = {"job_id": "yt_vid1", "clips": [{"clip_id": "w2_c1", "output_path": str(dummy_mp4)}, {"clip_id": "w2_c2", "output_path": str(dummy_mp4)}]}
        enq2 = sb.enqueue_rendered_clips(m2, rep2, interval_hours=2, window_index=2, now_utc=t_1622 + timedelta(minutes=5))
        assert len(enq2) == 2
        assert len(sb.rows_by_id) == 4
        assert sb.rows_by_id[enq1[0].id].scheduled_at == orig_w1_sched

        # Duplicate retry of exact same Window 1 batch preserves original scheduled_at
        enq1_dup = sb.enqueue_rendered_clips(m1, rep1, interval_hours=2, window_index=1, now_utc=t_1800)
        assert sb.rows_by_id[enq1_dup[0].id].scheduled_at == orig_w1_sched

    # 3. Kaggle finished at 16:22 -> clip #2 scheduled at 18:22 IST MUST publish on 18:00 IST cron (+45m grace)
    sb.rows_by_id = {enq1[1].id: enq1[1], enq2[0].id: enq2[0]}
    sb.rows_by_path = {r.storage_path: r for r in sb.rows_by_id.values()}
    sb.last_pub = t_1600  # 120m before 18:00 (>= 75m min spacing!)
    res_1800 = run_scheduler_cycle(
        settings=cfg,
        max_per_run=1,
        bridge=sb,
        now_utc=t_1800,
        publisher_overrides={"youtube": lambda _r, _c: "yt_18", "instagram": lambda _r, _c: "ig_18"},
    )
    assert res_1800["published"] == {enq1[1].id: {"youtube": "yt_18", "instagram": "ig_18"}}

    # 4. Rapid back-to-back run at 18:10 IST (only 10m after 18:00 publish) MUST be deferred by spacing guard!
    res_1810 = run_scheduler_cycle(
        settings=cfg,
        max_per_run=1,
        bridge=sb,
        now_utc=t_1810,
        publisher_overrides={"youtube": lambda _r, _c: "nope", "instagram": lambda _r, _c: "nope"},
    )
    assert res_1810["spacing_deferred"] is True and res_1810["published"] == {}

    # 5. Clear diagnostics when earliest pending clip is beyond +45m grace lookahead
    diag = sb.get_publish_diagnostics(max_retries=3, grace_minutes=45, now_utc=t_1600)
    assert diag["total_pending"] == 1 and "grace lookahead" in diag["reason"]

    print("[PASS] (l) Multi-window unique paths, ignore-duplicates, NOW() enqueue, +45m grace lookahead, spacing guard & diagnostics verified.")


def main() -> int:
    print("=" * 72)
    print("ClipForge-OS v2 Autonomous Factory Verification Suite")
    print("=" * 72)
    test_strict_fifo_selection()
    test_overlap_rejection_against_used_ranges()
    test_exhaustion_transition_to_next_video()
    test_runway_alert_calculation_and_throttling()
    test_stale_kaggle_lock_auto_recovery()
    test_metadata_notebooks_workflow_and_url_parser()
    test_meta_endpoints_token_normalization_and_skipped_promotion()
    test_head_of_line_unblocking_and_ist_window_cap()
    test_ytdlp_drm_false_positive_fallback()
    test_cpu_groq_whisper_and_permanent_skip()
    test_groq_window_slicing_cache_and_quota_fallback()
    test_multiwindow_unique_paths_grace_lookahead_and_spacing()
    print("=" * 72)
    print("All v2 autonomous factory tests PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
