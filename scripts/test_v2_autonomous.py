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
from publisher.supabase_bridge import SourceVideoRecord  # noqa: E402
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

    def enqueue_rendered_clips(self, manifest: Any, render_report: Any, interval_hours: Any = None) -> list[Any]:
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
    assert str(meta["enable_gpu"]).lower() == "true"
    assert str(meta["enable_internet"]).lower() == "true"
    assert meta["dataset_sources"] == ["itsonetieal/clipforge-secrets"]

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
    assert triggers["schedule"][0]["cron"] == "0 */2 * * *"

    assert extract_youtube_url("/add https://youtu.be/abc123") == "https://youtu.be/abc123"
    assert extract_youtube_url("Check https://www.youtube.com/watch?v=xyz999.") == "https://www.youtube.com/watch?v=xyz999"
    assert extract_youtube_url("hello world") is None
    print("[PASS] (e) Kaggle metadata, dataset secrets parser, synced notebooks, workflow cron, and URL parser verified.")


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
    print("=" * 72)
    print("All v2 autonomous factory tests PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
