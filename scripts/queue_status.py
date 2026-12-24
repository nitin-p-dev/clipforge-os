"""Lightweight local CLI to monitor and maintain the Supabase clips_queue table."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from rich import box
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings, is_configured_value  # noqa: E402
from publisher.supabase_bridge import QueueRecord, SupabaseBridge  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


def _make_console() -> Console:
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return Console(legacy_windows="utf" not in enc, highlight=False)


def _table_box() -> box.Box:
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return box.SIMPLE_HEAVY if "utf" in enc else box.ASCII


def _format_ist(dt: datetime) -> str:
    aware = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return aware.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")


def _fetch_all_rows(bridge: SupabaseBridge, limit: int = 50) -> list[QueueRecord]:
    url = f"{bridge.supabase_url}/rest/v1/clips_queue"
    params = {
        "select": "*",
        "order": "scheduled_at.asc",
        "limit": str(max(1, limit)),
    }
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url, headers=bridge._headers(), params=params)
        bridge._raise_for_status(resp, "list clips_queue")
        return [QueueRecord.model_validate(r) for r in resp.json()]


def _retry_failed_rows(bridge: SupabaseBridge) -> int:
    """Reset FAILED platform columns back to PENDING and reset retry_count=0."""
    url = f"{bridge.supabase_url}/rest/v1/clips_queue"
    params = {
        "select": "*",
        "or": "(ig_status.eq.FAILED,yt_status.eq.FAILED,fb_status.eq.FAILED)",
    }
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url, headers=bridge._headers(), params=params)
        bridge._raise_for_status(resp, "query failed rows")
        failed_rows = [QueueRecord.model_validate(r) for r in resp.json()]

        reset_count = 0
        for row in failed_rows:
            patch: dict[str, Any] = {"retry_count": 0}
            if row.ig_status == "FAILED":
                patch["ig_status"] = "PENDING"
            if row.yt_status == "FAILED":
                patch["yt_status"] = "PENDING"
            if row.fb_status == "FAILED":
                patch["fb_status"] = "PENDING"
            upd = client.patch(
                url,
                headers=bridge._headers({"Content-Type": "application/json"}),
                params={"id": f"eq.{row.id}"},
                json=patch,
            )
            bridge._raise_for_status(upd, f"reset failed row {row.id}")
            reset_count += 1
    return reset_count


def _purge_old_completed(bridge: SupabaseBridge, older_than_days: int) -> int:
    """Delete completed rows (no PENDING platforms) older than ``older_than_days``."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, older_than_days))
    rows = _fetch_all_rows(bridge, limit=500)
    purged = 0
    for row in rows:
        statuses = (row.ig_status, row.yt_status, row.fb_status)
        if any(s == "PENDING" for s in statuses):
            continue
        ref_time = row.published_at or row.created_at
        ref_aware = ref_time if ref_time.tzinfo else ref_time.replace(tzinfo=timezone.utc)
        if ref_aware <= cutoff:
            bridge.delete_queue_row(row.id)
            purged += 1
    return purged


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and maintain the ClipForge-OS Supabase clips_queue."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of queue rows to display (default: 50).",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Reset FAILED platform statuses back to PENDING with retry_count=0.",
    )
    parser.add_argument(
        "--purge-old",
        nargs="?",
        const=14,
        type=int,
        metavar="DAYS",
        help="Delete completed rows older than DAYS days (default when flag passed: 14).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output queue records as JSON (includes scheduled_at_ist).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings(reload=True)
    if not is_configured_value(settings.supabase_url) or not is_configured_value(
        settings.supabase_service_key
    ):
        print(
            "[ERROR] SUPABASE_URL and SUPABASE_SERVICE_KEY must be configured in .env.",
            file=sys.stderr,
        )
        return 1

    bridge = SupabaseBridge(settings)
    console = _make_console()

    if args.retry_failed:
        count = _retry_failed_rows(bridge)
        console.print(f"[PASS] Reset {count} failed queue row(s) back to PENDING (retry_count=0).")

    if args.purge_old is not None:
        purged = _purge_old_completed(bridge, older_than_days=args.purge_old)
        console.print(
            f"[PASS] Purged {purged} completed row(s) older than {args.purge_old} day(s)."
        )

    rows = _fetch_all_rows(bridge, limit=args.limit)

    if args.json:
        payload = []
        for row in rows:
            data = row.model_dump(mode="json")
            data["scheduled_at_ist"] = _format_ist(row.scheduled_at)
            payload.append(data)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not rows:
        console.print("Queue is empty — no clips scheduled in clips_queue yet.")
        return 0

    table = Table(
        title=f"ClipForge-OS Queue Status ({len(rows)} row(s) | IST)",
        box=_table_box(),
    )
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Title", style="bold")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Scheduled (IST)", no_wrap=True)
    table.add_column("IG / YT / FB", no_wrap=True)
    table.add_column("Retries", justify="right")

    for row in rows:
        status_pair = f"{row.ig_status} / {row.yt_status} / {row.fb_status}"
        table.add_row(
            row.id[:8],
            row.title[:44],
            f"{row.virality_score}",
            _format_ist(row.scheduled_at),
            status_pair,
            str(row.retry_count),
        )
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
