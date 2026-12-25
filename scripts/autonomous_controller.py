"""ClipForge-OS v2 Autonomous Controller (Telegram intake, low-queue check, auto-Kaggle push)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import Settings, get_settings, is_configured_value  # noqa: E402
from core.notifier import send_alert, sync_telegram_links  # noqa: E402
from publisher.supabase_bridge import SupabaseBridge  # noqa: E402

LOCK_STALE_MINUTES = 90
LOW_QUEUE_ALERT_COOLDOWN_HOURS = 6
DEFAULT_KAGGLE_KERNEL_DIR = PROJECT_ROOT / "kaggle_kernel"


def compute_runway_hours(pending_count: int, post_interval_hours: int) -> int:
    """Compute estimated remaining queue runway in hours."""
    return max(0, int(pending_count)) * max(1, int(post_interval_hours))


def _is_low_queue_alert_throttled(
    bridge: Any,
    cooldown_hours: int = LOW_QUEUE_ALERT_COOLDOWN_HOURS,
) -> bool:
    state = bridge.get_system_state("last_low_queue_alert_at")
    if not state:
        return False
    ts_raw = state.get("timestamp")
    if not ts_raw:
        return False
    try:
        raw = str(ts_raw).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        last_dt = datetime.fromisoformat(raw)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
    except Exception:
        return False
    return (datetime.now(timezone.utc) - last_dt) < timedelta(hours=cooldown_hours)


def _get_kaggle_kernel_status(kernel_id: str, env: dict[str, str]) -> tuple[int, str]:
    """Query Kaggle CLI for kernel status; returns (returncode, combined_output)."""
    proc = subprocess.run(
        ["kaggle", "kernels", "status", kernel_id],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=30,
    )
    return proc.returncode, f"{proc.stdout}\n{proc.stderr}".strip()


def _is_kaggle_status_busy(status_output: str) -> bool:
    """Return True if Kaggle kernel status text indicates running or queued."""
    low = status_output.lower()
    return any(tok in low for tok in ("running", "queued"))


def _is_kaggle_status_terminal(returncode: int, status_output: str) -> bool:
    """Return True if Kaggle status confirms kernel is no longer running or queued."""
    low = status_output.lower()
    if _is_kaggle_status_busy(low):
        return False
    if returncode == 0:
        return True
    return any(
        tok in low
        for tok in ("error", "complete", "cancelacknowledged", "cancelled", "canceled")
    )


def _check_kaggle_kernel_busy(kernel_id: str, env: dict[str, str]) -> bool:
    """Return True if Kaggle CLI reports kernel is currently running or queued."""
    _, output = _get_kaggle_kernel_status(kernel_id, env)
    return _is_kaggle_status_busy(output)


def run_controller_cycle(
    settings: Optional[Settings] = None,
    bridge: Optional[Any] = None,
    dry_run: bool = False,
    kernel_dir: Path = DEFAULT_KAGGLE_KERNEL_DIR,
) -> dict[str, Any]:
    """Execute one autonomous orchestration pass after publishing."""
    cfg = settings or get_settings(reload=True)
    interval_h = cfg.post_interval_hours or cfg.default_post_interval_hours
    threshold = cfg.low_queue_threshold
    kernel_id = cfg.kaggle_kernel_id

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "telegram_sync": {},
        "pending_clips": 0,
        "runway_hours": 0,
        "low_queue": False,
        "available_sources": 0,
        "kaggle_triggered": False,
        "low_queue_alert_sent": False,
        "skipped_reason": None,
    }

    if not is_configured_value(cfg.supabase_url) or not is_configured_value(
        cfg.supabase_service_key
    ):
        print("[SKIP] Supabase credentials missing; autonomous controller skipped.")
        summary["skipped_reason"] = "missing_supabase_credentials"
        return summary

    active_bridge = bridge or SupabaseBridge(cfg)

    print("=" * 72)
    print("ClipForge-OS v2 Autonomous Controller")
    print(f"Mode           : {'DRY-RUN' if dry_run else 'LIVE'}")
    print(f"Threshold      : <= {threshold} pending clips")
    print(f"Post Interval  : {interval_h}h")
    print(f"Kaggle Kernel  : {kernel_id}")
    print("=" * 72)

    # 1. Zero-server Telegram /add & /status link intake
    if not dry_run:
        tg_res = sync_telegram_links(active_bridge, settings=cfg)
        summary["telegram_sync"] = tg_res
        if not tg_res.get("skipped"):
            print(
                f"[TELEGRAM] Processed={tg_res['processed_updates']} | "
                f"Added={len(tg_res['added_urls'])} | "
                f"Duplicates={len(tg_res['duplicate_urls'])} | "
                f"Status={tg_res['status_replies']}"
            )
    else:
        print("[DRY-RUN] Skipping Telegram getUpdates polling.")

    # 2. Check pending clip queue runway
    pending_count = active_bridge.count_pending_queue_clips()
    runway_hours = compute_runway_hours(pending_count, interval_h)
    summary["pending_clips"] = pending_count
    summary["runway_hours"] = runway_hours
    print(f"[QUEUE] Pending clips={pending_count} (~{runway_hours}h runway)")

    if pending_count > threshold:
        summary["skipped_reason"] = "queue_healthy"
        print(f"[PASS] Queue healthy ({pending_count} > {threshold}). No Kaggle trigger needed.")
        return summary

    summary["low_queue"] = True
    sources = active_bridge.get_active_or_queued_source_videos()
    summary["available_sources"] = len(sources)
    print(f"[LOW-QUEUE] {pending_count} <= {threshold} | ACTIVE/QUEUED sources={len(sources)}")

    # 3A. Source videos exist -> trigger Kaggle GPU worker safely
    if sources:
        has_kaggle_creds = is_configured_value(cfg.kaggle_username) and is_configured_value(
            cfg.kaggle_key
        )
        kaggle_env = os.environ.copy()
        if has_kaggle_creds:
            kaggle_env["KAGGLE_USERNAME"] = cfg.kaggle_username or ""
            kaggle_env["KAGGLE_KEY"] = cfg.kaggle_key or ""

        kernel_checked_not_busy = False
        if active_bridge.is_kaggle_lock_active(stale_minutes=LOCK_STALE_MINUTES):
            if not dry_run and has_kaggle_creds:
                try:
                    rc, status_out = _get_kaggle_kernel_status(kernel_id, kaggle_env)
                except Exception as exc:
                    summary["skipped_reason"] = "kaggle_lock_active"
                    print(
                        f"[SKIP] kaggle_run_lock is active and status check failed ({exc}). "
                        "Keeping lock."
                    )
                    return summary

                if _is_kaggle_status_busy(status_out):
                    summary["skipped_reason"] = "kaggle_already_running"
                    print(
                        f"[SKIP] kaggle_run_lock is active and kernel {kernel_id} is "
                        "still running or queued."
                    )
                    return summary

                if _is_kaggle_status_terminal(rc, status_out):
                    active_bridge.clear_kaggle_run_lock()
                    kernel_checked_not_busy = True
                    brief = status_out.splitlines()[-1][:120] if status_out else f"rc={rc}"
                    print(
                        f"[INFO] Cleared stale kaggle_run_lock after terminal kernel status: {brief}"
                    )
                else:
                    summary["skipped_reason"] = "kaggle_lock_active"
                    print(
                        f"[SKIP] kaggle_run_lock is active and Kaggle status was inconclusive "
                        f"(rc={rc}). Keeping lock."
                    )
                    return summary
            else:
                summary["skipped_reason"] = "kaggle_lock_active"
                print("[SKIP] kaggle_run_lock is active (< 90 mins). Skipping duplicate push.")
                return summary

        if not has_kaggle_creds:
            summary["skipped_reason"] = "missing_kaggle_credentials"
            print("[WARN] KAGGLE_USERNAME / KAGGLE_KEY not configured; cannot auto-trigger.")
            return summary

        if dry_run:
            summary["skipped_reason"] = "dry_run"
            print(f"[DRY-RUN] Would trigger: kaggle kernels push -p {kernel_dir}")
            return summary

        if not kernel_checked_not_busy:
            try:
                busy = _check_kaggle_kernel_busy(kernel_id, kaggle_env)
            except Exception as exc:
                print(
                    f"[WARN] Could not check Kaggle kernel status ({exc}); proceeding cautiously."
                )
                busy = False

            if busy:
                summary["skipped_reason"] = "kaggle_already_running"
                print(f"[SKIP] Kernel {kernel_id} is already running or queued on Kaggle.")
                return summary

        active_bridge.set_kaggle_run_lock(
            {"kernel_id": kernel_id, "pending_clips": pending_count}
        )
        push_proc = subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(kernel_dir.resolve())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=kaggle_env,
            timeout=90,
        )
        if push_proc.returncode == 0:
            summary["kaggle_triggered"] = True
            next_src = sources[0]
            print(f"[PASS] Triggered Kaggle GPU kernel {kernel_id} successfully.")
            send_alert(
                "Auto-Triggered Kaggle GPU Run",
                f"Pending clips dropped to {pending_count} (~{runway_hours}h runway).\n"
                f"Triggered kernel: {kernel_id}\n"
                f"Next FIFO source: {next_src.title or next_src.youtube_url} "
                f"(id={next_src.id}, status={next_src.status})",
                level="INFO",
                settings=cfg,
            )
        else:
            active_bridge.clear_kaggle_run_lock()
            err = (push_proc.stderr or push_proc.stdout or "unknown error").strip()[-400:]
            print(f"[FAIL] Kaggle push failed: {err}")
            send_alert(
                "Kaggle Auto-Trigger Failed",
                f"Failed to push kernel {kernel_id}: {err}",
                level="ERROR",
                settings=cfg,
            )
        return summary

    # 3B. NO ACTIVE/QUEUED source videos remain -> throttled high-priority alert (6h cooldown)
    if _is_low_queue_alert_throttled(active_bridge):
        summary["skipped_reason"] = "low_queue_alert_throttled"
        print("[SKIP] Low-queue alert already sent within the last 6 hours.")
        return summary

    alert_msg = (
        f"Queue running low — ~{runway_hours}h left ({pending_count} pending clip(s)), "
        "no source links remaining. Send /add <youtube_url> on Telegram!"
    )
    if dry_run:
        summary["skipped_reason"] = "dry_run"
        print(f"[DRY-RUN] Would send alert: {alert_msg}")
        return summary

    send_alert("Queue Running Low — Feed Needed", alert_msg, level="WARN", settings=cfg)
    active_bridge.set_system_state(
        "last_low_queue_alert_at",
        {"timestamp": datetime.now(timezone.utc).isoformat(), "pending_clips": pending_count},
    )
    summary["low_queue_alert_sent"] = True
    print(f"[ALERT] {alert_msg}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ClipForge-OS v2 Autonomous Controller (Telegram intake + Kaggle trigger)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check queue runway without polling Telegram, pushing Kaggle, or sending alerts.",
    )
    args = parser.parse_args(argv)
    run_controller_cycle(dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
