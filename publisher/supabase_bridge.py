"""Phase 4 Supabase Storage & PostgREST queue bridge for public.clips_queue."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

from core.config import Settings, is_configured_value
from core.models import ClipManifest, ClipPlan

logger = logging.getLogger(__name__)

PlatformName = Literal["youtube", "instagram", "facebook"]
PlatformStatus = Literal["PENDING", "SKIPPED", "PUBLISHED", "FAILED"]
SourceVideoStatus = Literal["QUEUED", "ACTIVE", "EXHAUSTED", "FAILED"]
MAX_UPLOAD_SIZE_MB = 48.0
IST_PEAK_HOURS: tuple[int, ...] = (12, 14, 16, 18, 20, 22)
DUE_GRACE_MINUTES = 45


def get_ist_tz() -> tzinfo:
    """Return Asia/Kolkata timezone with fixed +05:30 fallback for minimal containers."""
    try:
        return ZoneInfo("Asia/Kolkata")
    except Exception:
        return timezone(timedelta(hours=5, minutes=30), name="IST")


def ist_day_start_utc(now_utc: datetime | None = None) -> datetime:
    """Return 00:00:00 IST for the current IST calendar day converted to UTC."""
    ref = (now_utc or datetime.now(timezone.utc)).astimezone(get_ist_tz())
    start_ist = ref.replace(hour=0, minute=0, second=0, microsecond=0)
    return start_ist.astimezone(timezone.utc)


def next_ist_peak_slot(
    after_utc: datetime,
    peak_hours: tuple[int, ...] = IST_PEAK_HOURS,
    inclusive: bool = True,
) -> datetime:
    """Return the next IST peak publishing slot (12/14/16/18/20/22 IST) in UTC."""
    ist_tz = get_ist_tz()
    ref_ist = after_utc.astimezone(ist_tz)
    ordered_hours = sorted(peak_hours)
    for day_offset in (0, 1):
        day = ref_ist.date() + timedelta(days=day_offset)
        for hour in ordered_hours:
            slot_ist = datetime(day.year, day.month, day.day, hour, 0, 0, tzinfo=ist_tz)
            if (slot_ist >= ref_ist) if inclusive else (slot_ist > ref_ist):
                return slot_ist.astimezone(timezone.utc)
    # Unreachable for non-empty peak_hours
    return after_utc.astimezone(timezone.utc)


class SourceVideoRecord(BaseModel):
    """Row representation mirroring public.source_videos in schema_v2_autonomous.sql."""

    id: int
    youtube_url: str
    title: Optional[str] = None
    status: SourceVideoStatus = "QUEUED"
    used_ranges: list[list[float]] = Field(default_factory=list)
    total_clips_generated: int = Field(default=0, ge=0)
    last_error: Optional[str] = None
    last_processed_at: Optional[datetime] = None
    created_at: Optional[datetime] = None

PLATFORM_COLUMN_MAP: dict[PlatformName, tuple[str, str]] = {
    "youtube": ("yt_status", "yt_video_id"),
    "instagram": ("ig_status", "ig_media_id"),
    "facebook": ("fb_status", "fb_video_id"),
}


class QueueRecord(BaseModel):
    """Row representation mirroring public.clips_queue in supabase/schema.sql."""

    id: str
    source_url: str
    title: str
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    virality_score: int = Field(..., ge=1, le=100)
    duration_sec: float = Field(..., ge=25.0, le=115.0)
    storage_path: str
    public_video_url: str
    scheduled_at: datetime
    yt_status: PlatformStatus = "PENDING"
    ig_status: PlatformStatus = "PENDING"
    fb_status: PlatformStatus = "PENDING"
    yt_video_id: Optional[str] = None
    ig_media_id: Optional[str] = None
    fb_video_id: Optional[str] = None
    retry_count: int = Field(default=0, ge=0)
    error_log: Optional[str] = None
    created_at: datetime
    published_at: Optional[datetime] = None


def _redact(text: str, secret: str) -> str:
    clean = text.strip().replace("\n", " ")[:300]
    if secret and secret in clean:
        clean = clean.replace(secret, "[REDACTED]")
    return clean


def _parse_iso_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    raw = str(value).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    # Pad PostgreSQL variable fractional digits (e.g. .11841+00:00) for Python 3.10
    raw = re.sub(
        r"\.(\d{1,6})([+-]\d{2}:\d{2})$",
        lambda m: f".{m.group(1).ljust(6, '0')}{m.group(2)}",
        raw,
    )
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def build_unique_storage_path(
    job_id: str,
    local_filename: str,
    plan: ClipPlan,
    window_index: Optional[int] = None,
) -> str:
    """Build a collision-proof Supabase Storage path including window & timestamp range."""
    name_path = Path(local_filename)
    stem = name_path.stem
    suffix = name_path.suffix or ".mp4"
    range_tag = f"{int(round(plan.start_sec))}-{int(round(plan.end_sec))}"

    # Already uniquely stamped by renderer (e.g., w03_clip_01_1410-1465.mp4)
    if re.search(r"_\d+-\d+$", stem):
        if window_index is not None and not re.match(r"^w\d+_", stem):
            return f"jobs/{job_id}/w{int(window_index):02d}_{stem}{suffix}"
        return f"jobs/{job_id}/{stem}{suffix}"

    if window_index is not None and not re.match(r"^w\d+_", stem):
        return f"jobs/{job_id}/w{int(window_index):02d}_{stem}_{range_tag}{suffix}"
    return f"jobs/{job_id}/{stem}_{range_tag}{suffix}"


def _encode_storage_path(storage_path: str) -> str:
    cleaned = storage_path.strip().lstrip("/")
    return "/".join(quote(part, safe="") for part in cleaned.split("/"))


class SupabaseBridge:
    """Official Supabase REST & Storage client managing uploads and multi-platform queues."""

    def __init__(self, settings: Settings, timeout_sec: float = 120.0) -> None:
        self.settings = settings
        self.bucket = settings.supabase_bucket
        self.timeout_sec = timeout_sec

        if not is_configured_value(settings.supabase_url) or not is_configured_value(
            settings.supabase_service_key
        ):
            raise ValueError(
                "SUPABASE_URL and SUPABASE_SERVICE_KEY must be configured (not placeholders)."
            )
        assert settings.supabase_url is not None and settings.supabase_service_key is not None
        self.supabase_url = settings.supabase_url.rstrip("/")
        self._service_key = settings.supabase_service_key

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        headers = {
            "apikey": self._service_key,
            "Authorization": f"Bearer {self._service_key}",
        }
        if extra:
            headers.update(extra)
        return headers

    def _raise_for_status(self, resp: httpx.Response, context: str) -> None:
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Supabase {context} failed (HTTP {resp.status_code}): "
                f"{_redact(resp.text, self._service_key)}"
            )

    def build_public_url(self, storage_path: str) -> str:
        """Return the public HTTPS URL for an object in the configured bucket."""
        encoded = _encode_storage_path(storage_path)
        return f"{self.supabase_url}/storage/v1/object/public/{self.bucket}/{encoded}"

    def upload_clip_video(
        self,
        local_path: Path,
        storage_path: str,
        max_size_mb: float = MAX_UPLOAD_SIZE_MB,
    ) -> str:
        """Upload a rendered MP4 clip (enforcing <=48 MB cap) to Supabase Storage."""
        resolved = local_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Rendered video file not found: {resolved}")

        size_mb = resolved.stat().st_size / (1024 * 1024)
        if size_mb > max_size_mb:
            logger.warning(
                "Clip %s is %.2f MB (> %.0f MB Supabase limit); attempting compression...",
                resolved.name,
                size_mb,
                max_size_mb,
            )
            try:
                from core.ingest import probe_video_metadata
                from core.renderer import compress_mp4_to_target_size

                meta = probe_video_metadata(resolved)
                compress_mp4_to_target_size(
                    mp4_path=resolved,
                    duration_sec=float(meta["duration_sec"]),
                    target_mb=38.0,
                )
                size_mb = resolved.stat().st_size / (1024 * 1024)
                print(f"  [COMPRESS] {resolved.name} compressed to {size_mb:.2f} MB before upload.")
            except Exception as exc:
                logger.error("Auto-compression failed for %s: %s", resolved.name, exc)

        if size_mb > max_size_mb:
            raise ValueError(
                f"Clip {resolved.name} is {size_mb:.2f} MB, exceeding Supabase "
                f"{max_size_mb:.0f} MB upload limit."
            )

        clean_path = storage_path.strip().lstrip("/")
        encoded_path = _encode_storage_path(clean_path)
        upload_url = f"{self.supabase_url}/storage/v1/object/{self.bucket}/{encoded_path}"

        data = resolved.read_bytes()
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(
                upload_url,
                headers=self._headers(
                    {
                        "Content-Type": "video/mp4",
                        "x-upsert": "true",
                    }
                ),
                content=data,
            )
            self._raise_for_status(resp, f"storage upload ({clean_path}, {size_mb:.2f} MB)")

        return self.build_public_url(clean_path)

    def object_exists(self, storage_path: str) -> bool:
        """Check origin Supabase Storage directly (bypassing public CDN cache)."""
        clean_path = storage_path.strip().lstrip("/")
        if "/" in clean_path:
            prefix, target_name = clean_path.rsplit("/", 1)
        else:
            prefix, target_name = "", clean_path

        list_url = f"{self.supabase_url}/storage/v1/object/list/{self.bucket}"
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                list_url,
                headers=self._headers({"Content-Type": "application/json"}),
                json={"prefix": prefix, "search": target_name, "limit": 20},
            )
            self._raise_for_status(resp, f"storage list ({clean_path})")
            items = resp.json()
        return any(str(item.get("name") or "") == target_name for item in items)

    def delete_storage_object(self, storage_path: str) -> bool:
        """Delete a single object from Supabase Storage; return True if removed."""
        clean_path = storage_path.strip().lstrip("/")
        delete_url = f"{self.supabase_url}/storage/v1/object/{self.bucket}"
        with httpx.Client(timeout=30.0) as client:
            resp = client.request(
                "DELETE",
                delete_url,
                headers=self._headers({"Content-Type": "application/json"}),
                json={"prefixes": [clean_path]},
            )
            if resp.status_code == 404:
                return False
            self._raise_for_status(resp, f"storage delete ({clean_path})")
            payload = resp.json()
            if isinstance(payload, list):
                return len(payload) > 0
        return True

    def upload_transcript_cache(self, storage_path: str, payload_json: str) -> str:
        """Upload a lightweight cached window transcript JSON to Supabase Storage."""
        clean_path = storage_path.strip().lstrip("/")
        encoded_path = _encode_storage_path(clean_path)
        upload_url = f"{self.supabase_url}/storage/v1/object/{self.bucket}/{encoded_path}"
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                upload_url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "x-upsert": "true",
                    }
                ),
                content=payload_json.encode("utf-8"),
            )
            self._raise_for_status(resp, f"transcript cache upload ({clean_path})")
        return clean_path

    def download_transcript_cache(self, storage_path: str) -> Optional[str]:
        """Download cached window transcript JSON from Supabase Storage, or None if missing."""
        clean_path = storage_path.strip().lstrip("/")
        encoded_path = _encode_storage_path(clean_path)
        download_url = f"{self.supabase_url}/storage/v1/object/{self.bucket}/{encoded_path}"
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(download_url, headers=self._headers())
            if resp.status_code == 404:
                return None
            if resp.status_code == 400 and any(
                marker in resp.text.lower()
                for marker in ("not found", "nosuchkey", "object not found")
            ):
                return None
            self._raise_for_status(resp, f"transcript cache download ({clean_path})")
            return resp.text

    def _get_pending_queue_bounds(
        self,
    ) -> tuple[int, Optional[dict[str, Any]], Optional[datetime]]:
        """Return (pending_count, earliest_pending_row, latest_pending_scheduled_at)."""
        query_url = f"{self.supabase_url}/rest/v1/clips_queue"
        base_or = "(yt_status.eq.PENDING,ig_status.eq.PENDING,fb_status.eq.PENDING)"
        with httpx.Client(timeout=20.0) as client:
            earliest_resp = client.get(
                query_url,
                headers=self._headers({"Prefer": "count=exact"}),
                params={
                    "select": "id,scheduled_at,created_at,retry_count,title",
                    "or": base_or,
                    "order": "scheduled_at.asc,created_at.asc",
                    "limit": "1",
                },
            )
            self._raise_for_status(earliest_resp, "query earliest pending clip")
            earliest_rows = earliest_resp.json()
            total_pending = len(earliest_rows)
            content_range = earliest_resp.headers.get("content-range", "")
            if "/" in content_range:
                total_str = content_range.split("/")[-1].strip()
                if total_str.isdigit():
                    total_pending = int(total_str)

            latest_resp = client.get(
                query_url,
                headers=self._headers(),
                params={
                    "select": "scheduled_at",
                    "or": base_or,
                    "order": "scheduled_at.desc",
                    "limit": "1",
                },
            )
            self._raise_for_status(latest_resp, "query latest pending scheduled_at")
            latest_rows = latest_resp.json()

        earliest_row = earliest_rows[0] if earliest_rows else None
        latest_dt = (
            _parse_iso_dt(latest_rows[0]["scheduled_at"])
            if latest_rows and latest_rows[0].get("scheduled_at")
            else None
        )
        return total_pending, earliest_row, latest_dt

    def _latest_pending_scheduled_at(self) -> Optional[datetime]:
        """Return latest scheduled_at among pending queue rows so new batches stagger cleanly."""
        _, _, latest_dt = self._get_pending_queue_bounds()
        return latest_dt

    def get_last_published_at(self) -> Optional[datetime]:
        """Return the most recent published_at timestamp in clips_queue, or None."""
        query_url = f"{self.supabase_url}/rest/v1/clips_queue"
        params = {
            "select": "published_at",
            "published_at": "not.is.null",
            "order": "published_at.desc",
            "limit": "1",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(query_url, headers=self._headers(), params=params)
            self._raise_for_status(resp, "query last published_at")
            rows = resp.json()
        if rows and rows[0].get("published_at"):
            return _parse_iso_dt(rows[0]["published_at"])
        return None

    def get_publish_diagnostics(
        self,
        max_retries: int = 3,
        grace_minutes: Optional[int] = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Gather diagnostic metadata explaining why no clip was published."""
        ref_now = now_utc or datetime.now(timezone.utc)
        effective_grace = (
            int(grace_minutes)
            if grace_minutes is not None
            else int(self.settings.due_grace_minutes)
        )
        total_pending, earliest_row, _ = self._get_pending_queue_bounds()
        last_pub = self.get_last_published_at()
        earliest_id = str(earliest_row["id"]) if earliest_row else None
        earliest_dt = (
            _parse_iso_dt(earliest_row["scheduled_at"])
            if earliest_row and earliest_row.get("scheduled_at")
            else None
        )
        earliest_retry = int(earliest_row.get("retry_count", 0)) if earliest_row else 0

        if total_pending == 0 or earliest_dt is None:
            reason = "queue has 0 PENDING clips"
        elif earliest_retry >= max_retries:
            reason = f"earliest PENDING clip reached retry_count={earliest_retry} (>={max_retries})"
        else:
            delta_min = int(round((earliest_dt - ref_now).total_seconds() / 60.0))
            if delta_min > effective_grace:
                reason = (
                    f"earliest PENDING clip scheduled {delta_min}m ahead "
                    f"(beyond +{effective_grace}m grace lookahead)"
                )
            else:
                reason = "pending clip exists within grace window but failed retry/eligibility filter"

        return {
            "total_pending": total_pending,
            "earliest_pending_id": earliest_id,
            "earliest_pending_at": earliest_dt,
            "earliest_retry_count": earliest_retry,
            "last_published_at": last_pub,
            "grace_minutes": effective_grace,
            "reason": reason,
        }

    def compute_batch_schedule_slots(
        self,
        count: int,
        interval_hours: int,
        now_utc: datetime | None = None,
    ) -> list[datetime]:
        """Compute non-destructive UTC slots: NOW() when nothing is due, then +interval_hours.

        - If NO pending clip exists OR no pending clip is currently due (earliest > NOW()),
          slot 0 is set to NOW() so the very next AutoPost run publishes immediately.
        - Subsequent slots space by ``interval_hours`` from ``max(NOW(), latest_pending)``.
        - Existing queued clips are never modified or pushed into the future.
        """
        if count <= 0:
            return []
        ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        step = timedelta(hours=max(1, int(interval_hours)))
        _, earliest_row, latest_dt = self._get_pending_queue_bounds()
        earliest_dt = (
            _parse_iso_dt(earliest_row["scheduled_at"])
            if earliest_row and earliest_row.get("scheduled_at")
            else None
        )
        anchor = max(ref_now, latest_dt) if latest_dt is not None else ref_now

        slots: list[datetime] = []
        nothing_due = earliest_dt is None or earliest_dt > ref_now
        if nothing_due:
            slots.append(ref_now)
            for idx in range(1, count):
                slots.append(anchor + (step * idx))
        else:
            for idx in range(count):
                slots.append(anchor + (step * (idx + 1)))
        return slots

    def compute_next_schedule_start(
        self,
        interval_hours: int,
        now_utc: datetime | None = None,
    ) -> datetime:
        """Return first scheduled UTC slot for a new batch without pushing existing clips."""
        return self.compute_batch_schedule_slots(1, interval_hours, now_utc=now_utc)[0]

    def _initial_platform_statuses(self) -> dict[str, PlatformStatus]:
        return {
            "ig_status": "PENDING" if self.settings.enable_instagram else "SKIPPED",
            "yt_status": "PENDING" if self.settings.enable_youtube else "SKIPPED",
            "fb_status": "PENDING" if self.settings.enable_facebook else "SKIPPED",
        }

    def fetch_clip_by_storage_path(self, storage_path: str) -> Optional[QueueRecord]:
        """Fetch an existing clips_queue row by unique storage_path."""
        clean_path = storage_path.strip().lstrip("/")
        url = f"{self.supabase_url}/rest/v1/clips_queue"
        params = {"select": "*", "storage_path": f"eq.{clean_path}", "limit": "1"}
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            self._raise_for_status(resp, f"fetch clip by storage_path ({clean_path})")
            rows = resp.json()
        return QueueRecord.model_validate(rows[0]) if rows else None

    def insert_queue_row(self, payload: dict[str, Any]) -> QueueRecord:
        """Insert a new clips_queue row without ever overwriting existing PENDING rows."""
        insert_url = f"{self.supabase_url}/rest/v1/clips_queue"
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                insert_url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "return=representation,resolution=ignore-duplicates",
                    }
                ),
                params={"on_conflict": "storage_path"},
                json=payload,
            )
            self._raise_for_status(resp, "insert clips_queue row")
            rows = resp.json()
        if rows:
            return QueueRecord.model_validate(rows[0])
        existing = self.fetch_clip_by_storage_path(str(payload.get("storage_path", "")))
        if existing is not None:
            logger.info(
                "Skipped duplicate storage_path '%s' (preserved existing row %s scheduled_at=%s).",
                payload.get("storage_path"),
                existing.id,
                existing.scheduled_at.isoformat(),
            )
            return existing
        raise RuntimeError("Supabase insert returned no row representation.")

    def enqueue_clip(
        self,
        plan: ClipPlan,
        source_url: str,
        storage_path: str,
        public_video_url: str,
        scheduled_at: datetime,
    ) -> QueueRecord:
        """Insert one rendered clip row into public.clips_queue using .env platform toggles."""
        statuses = self._initial_platform_statuses()
        payload: dict[str, Any] = {
            "source_url": source_url,
            "title": plan.hook_title,
            "caption": plan.caption_text,
            "hashtags": plan.hashtags,
            "virality_score": int(plan.virality_score),
            "duration_sec": round(float(plan.duration_sec or (plan.end_sec - plan.start_sec)), 2),
            "storage_path": storage_path.strip().lstrip("/"),
            "public_video_url": public_video_url,
            "scheduled_at": scheduled_at.astimezone(timezone.utc).isoformat(),
            **statuses,
            "retry_count": 0,
        }
        return self.insert_queue_row(payload)

    def enqueue_rendered_clips(
        self,
        manifest: ClipManifest,
        render_report: dict[str, Any] | Path,
        interval_hours: int | None = None,
        window_index: Optional[int] = None,
        now_utc: datetime | None = None,
    ) -> list[QueueRecord]:
        """Upload all rendered clips with window-unique paths and safe staggered scheduling."""
        if isinstance(render_report, Path):
            report_data = json.loads(render_report.read_text(encoding="utf-8"))
        else:
            report_data = render_report

        job_id = str(report_data["job_id"])
        resolved_window_idx = (
            window_index
            if window_index is not None
            else report_data.get("window_index")
        )
        step_hours = max(
            1,
            int(
                interval_hours
                if interval_hours is not None
                else (self.settings.post_interval_hours or self.settings.default_post_interval_hours)
            ),
        )
        plans_by_id = {clip.clip_id: clip for clip in manifest.clips}
        report_items = [
            item for item in report_data.get("clips", []) if str(item["clip_id"]) in plans_by_id
        ]
        planned_slots = self.compute_batch_schedule_slots(
            len(report_items), step_hours, now_utc=now_utc
        )

        enqueued: list[QueueRecord] = []
        errors: list[str] = []
        for idx, item in enumerate(report_items):
            clip_id = str(item["clip_id"])
            local_mp4 = Path(str(item["output_path"]))
            plan = plans_by_id[clip_id]

            try:
                storage_path = build_unique_storage_path(
                    job_id=job_id,
                    local_filename=local_mp4.name,
                    plan=plan,
                    window_index=resolved_window_idx,
                )
                public_url = self.upload_clip_video(local_mp4, storage_path)
                scheduled_at = planned_slots[idx]
                record = self.enqueue_clip(
                    plan=plan,
                    source_url=manifest.source_url,
                    storage_path=storage_path,
                    public_video_url=public_url,
                    scheduled_at=scheduled_at,
                )
                enqueued.append(record)
                print(
                    f"  [UPLOADED] {storage_path} "
                    f"({local_mp4.stat().st_size / (1024 * 1024):.2f} MB) -> "
                    f"scheduled {scheduled_at.astimezone(get_ist_tz()).strftime('%Y-%m-%d %H:%M IST')}"
                )
            except Exception as exc:
                err_msg = f"{local_mp4.name}: {exc}"
                errors.append(err_msg)
                logger.error("Failed to upload/enqueue %s: %s", local_mp4.name, exc)
                print(f"  [WARN] Failed to upload/enqueue {err_msg}; continuing batch...")

        if errors and not enqueued:
            raise RuntimeError(
                "All clip uploads failed (0 enqueued): " + "; ".join(errors)
            )
        return enqueued

    def fetch_due_clips(
        self,
        limit: int = 25,
        max_retries: int = 3,
        grace_minutes: Optional[int] = None,
        now_utc: datetime | None = None,
    ) -> list[QueueRecord]:
        """Fetch rows due now (+ grace lookahead) ordered oldest scheduled_at, created_at first."""
        ref_now = now_utc or datetime.now(timezone.utc)
        effective_grace = (
            int(grace_minutes)
            if grace_minutes is not None
            else int(self.settings.due_grace_minutes)
        )
        due_cutoff = (ref_now + timedelta(minutes=max(0, effective_grace))).isoformat()
        url = f"{self.supabase_url}/rest/v1/clips_queue"
        params = {
            "select": "*",
            "scheduled_at": f"lte.{due_cutoff}",
            "retry_count": f"lt.{max_retries}",
            "or": "(yt_status.eq.PENDING,ig_status.eq.PENDING,fb_status.eq.PENDING)",
            "order": "scheduled_at.asc,created_at.asc",
            "limit": str(max(1, limit)),
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            self._raise_for_status(resp, "fetch due clips")
            rows = resp.json()
        return [QueueRecord.model_validate(row) for row in rows]

    def fetch_clip_by_id(self, clip_id: str) -> Optional[QueueRecord]:
        """Fetch a single clips_queue row by UUID."""
        url = f"{self.supabase_url}/rest/v1/clips_queue"
        params = {"select": "*", "id": f"eq.{clip_id}", "limit": "1"}
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            self._raise_for_status(resp, f"fetch clip {clip_id}")
            rows = resp.json()
        return QueueRecord.model_validate(rows[0]) if rows else None

    def count_published_today(
        self,
        platform: PlatformName,
        now_utc: datetime | None = None,
    ) -> int:
        """Count clips published in the current IST calendar day (00:00 IST -> now)."""
        status_col, _ = PLATFORM_COLUMN_MAP[platform]
        cutoff_iso = ist_day_start_utc(now_utc).isoformat()
        url = f"{self.supabase_url}/rest/v1/clips_queue"
        params = {
            "select": "id",
            status_col: "eq.PUBLISHED",
            "published_at": f"gte.{cutoff_iso}",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(
                url,
                headers=self._headers({"Prefer": "count=exact", "Range": "0-0"}),
                params=params,
            )
            self._raise_for_status(resp, f"count published today ({platform})")
            content_range = resp.headers.get("content-range", "")
            if "/" in content_range:
                total_str = content_range.split("/")[-1].strip()
                if total_str.isdigit():
                    return int(total_str)
            return len(resp.json())

    def update_clip_status(
        self,
        clip_id: str,
        platform: PlatformName,
        status: PlatformStatus,
        remote_id: Optional[str] = None,
        error_message: Optional[str] = None,
        increment_retry: bool = False,
    ) -> QueueRecord:
        """Update platform status, remote media ID, retry_count, error_log, and published_at."""
        current = self.fetch_clip_by_id(clip_id)
        if current is None:
            raise ValueError(f"clips_queue row not found for id={clip_id}")

        status_col, id_col = PLATFORM_COLUMN_MAP[platform]
        patch: dict[str, Any] = {status_col: status}
        if remote_id:
            patch[id_col] = remote_id
        if status == "PUBLISHED":
            patch["published_at"] = datetime.now(timezone.utc).isoformat()
        if increment_retry:
            patch["retry_count"] = current.retry_count + 1
        if error_message:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            line = f"[{stamp}][{platform}] {_redact(error_message, self._service_key)}"
            combined = f"{current.error_log}\n{line}" if current.error_log else line
            patch["error_log"] = combined[-4000:]

        url = f"{self.supabase_url}/rest/v1/clips_queue"
        with httpx.Client(timeout=20.0) as client:
            resp = client.patch(
                url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "return=representation",
                    }
                ),
                params={"id": f"eq.{clip_id}"},
                json=patch,
            )
            self._raise_for_status(resp, f"update clip status ({clip_id})")
            rows = resp.json()
        if not rows:
            raise RuntimeError(f"Supabase update returned no row for id={clip_id}")
        return QueueRecord.model_validate(rows[0])

    def mark_platform_result(
        self,
        clip_id: str,
        platform: PlatformName,
        status: PlatformStatus,
        remote_id: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Backwards-compatible Phase 1 wrapper around ``update_clip_status``."""
        self.update_clip_status(
            clip_id=clip_id,
            platform=platform,
            status=status,
            remote_id=remote_id,
            error_message=error_message,
            increment_retry=(status == "FAILED"),
        )

    def cleanup_storage_if_complete(self, clip_row: QueueRecord) -> bool:
        """Delete the MP4 from Supabase Storage ONLY once all active platforms finish.

        Deletes the object once NO non-SKIPPED platform remains ``'PENDING'``
        (i.e. all active platforms reached ``'PUBLISHED'`` or terminal ``'FAILED'``).
        """
        statuses = (clip_row.ig_status, clip_row.yt_status, clip_row.fb_status)
        if any(s == "PENDING" for s in statuses):
            return False
        if not clip_row.storage_path:
            return False
        return self.delete_storage_object(clip_row.storage_path)

    def cleanup_completed_clip_storage(self, clip_id: str) -> bool:
        """Backwards-compatible wrapper accepting a clip UUID string."""
        record = self.fetch_clip_by_id(clip_id)
        if record is None:
            return False
        return self.cleanup_storage_if_complete(record)

    def delete_queue_row(self, clip_id: str) -> None:
        """Remove a row from clips_queue (used by test cleanup)."""
        url = f"{self.supabase_url}/rest/v1/clips_queue"
        with httpx.Client(timeout=20.0) as client:
            resp = client.delete(
                url,
                headers=self._headers(),
                params={"id": f"eq.{clip_id}"},
            )
            self._raise_for_status(resp, f"delete clip row ({clip_id})")

    # ------------------------------------------------------------------
    # v2 Autonomous Factory: source_videos (strict FIFO) & system_state
    # ------------------------------------------------------------------

    def count_pending_queue_clips(self) -> int:
        """Count clips_queue rows with >=1 PENDING enabled platform."""
        enabled = self.settings.enabled_platforms()
        if enabled:
            or_clauses = [f"{PLATFORM_COLUMN_MAP[p][0]}.eq.PENDING" for p in enabled]  # type: ignore[index]
        else:
            or_clauses = ["ig_status.eq.PENDING", "yt_status.eq.PENDING", "fb_status.eq.PENDING"]

        url = f"{self.supabase_url}/rest/v1/clips_queue"
        params = {
            "select": "id",
            "or": f"({','.join(or_clauses)})",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(
                url,
                headers=self._headers({"Prefer": "count=exact", "Range": "0-0"}),
                params=params,
            )
            self._raise_for_status(resp, "count pending clips")
            content_range = resp.headers.get("content-range", "")
            if "/" in content_range:
                total_str = content_range.split("/")[-1].strip()
                if total_str.isdigit():
                    return int(total_str)
            return len(resp.json())

    def get_source_video_by_url(self, youtube_url: str) -> Optional[SourceVideoRecord]:
        url = f"{self.supabase_url}/rest/v1/source_videos"
        params = {"select": "*", "youtube_url": f"eq.{youtube_url.strip()}", "limit": "1"}
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            self._raise_for_status(resp, "lookup source_video by URL")
            rows = resp.json()
        return SourceVideoRecord.model_validate(rows[0]) if rows else None

    def get_active_or_queued_source_videos(self) -> list[SourceVideoRecord]:
        url = f"{self.supabase_url}/rest/v1/source_videos"
        params = {
            "select": "*",
            "status": "in.(ACTIVE,QUEUED)",
            "order": "id.asc",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            self._raise_for_status(resp, "list active/queued source_videos")
            rows = resp.json()
        return [SourceVideoRecord.model_validate(r) for r in rows]

    def get_fifo_position(self, source_id: int) -> int:
        """Return 1-based FIFO position among currently QUEUED videos."""
        url = f"{self.supabase_url}/rest/v1/source_videos"
        params = {
            "select": "id",
            "status": "eq.QUEUED",
            "id": f"lte.{source_id}",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(
                url,
                headers=self._headers({"Prefer": "count=exact", "Range": "0-0"}),
                params=params,
            )
            self._raise_for_status(resp, "compute FIFO position")
            content_range = resp.headers.get("content-range", "")
            if "/" in content_range:
                total_str = content_range.split("/")[-1].strip()
                if total_str.isdigit():
                    return int(total_str)
            return max(1, len(resp.json()))

    def enqueue_source_video(
        self,
        youtube_url: str,
        title: Optional[str] = None,
    ) -> tuple[SourceVideoRecord, bool, int]:
        """Insert a URL into source_videos as QUEUED (strict FIFO, never alters ACTIVE).

        Returns ``(record, created_bool, queue_position)``.
        """
        clean_url = youtube_url.strip()
        existing = self.get_source_video_by_url(clean_url)
        if existing is not None:
            pos = self.get_fifo_position(existing.id) if existing.status == "QUEUED" else 0
            return existing, False, pos

        url = f"{self.supabase_url}/rest/v1/source_videos"
        payload: dict[str, Any] = {
            "youtube_url": clean_url,
            "status": "QUEUED",
            "used_ranges": [],
            "total_clips_generated": 0,
        }
        if title:
            payload["title"] = title[:300]

        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "return=representation",
                    }
                ),
                json=payload,
            )
            self._raise_for_status(resp, "insert source_videos row")
            record = SourceVideoRecord.model_validate(resp.json()[0])
        return record, True, self.get_fifo_position(record.id)

    def select_next_fifo_source_video(self) -> Optional[SourceVideoRecord]:
        """Strict FIFO selection: return ACTIVE (oldest id), else promote oldest QUEUED."""
        url = f"{self.supabase_url}/rest/v1/source_videos"
        with httpx.Client(timeout=20.0) as client:
            # 1. Always finish an existing ACTIVE video first.
            act_resp = client.get(
                url,
                headers=self._headers(),
                params={"select": "*", "status": "eq.ACTIVE", "order": "id.asc", "limit": "1"},
            )
            self._raise_for_status(act_resp, "query ACTIVE source_video")
            act_rows = act_resp.json()
            if act_rows:
                return SourceVideoRecord.model_validate(act_rows[0])

            # 2. Promote oldest QUEUED video to ACTIVE.
            q_resp = client.get(
                url,
                headers=self._headers(),
                params={"select": "*", "status": "eq.QUEUED", "order": "id.asc", "limit": "1"},
            )
            self._raise_for_status(q_resp, "query oldest QUEUED source_video")
            q_rows = q_resp.json()
            if not q_rows:
                return None

            candidate = SourceVideoRecord.model_validate(q_rows[0])
            patch_resp = client.patch(
                url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "return=representation",
                    }
                ),
                params={"id": f"eq.{candidate.id}"},
                json={
                    "status": "ACTIVE",
                    "last_processed_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            self._raise_for_status(patch_resp, f"activate source_video {candidate.id}")
            return SourceVideoRecord.model_validate(patch_resp.json()[0])

    def update_source_video_progress(
        self,
        source_id: int,
        used_ranges: Optional[list[list[float]]] = None,
        total_clips_generated: Optional[int] = None,
        status: Optional[SourceVideoStatus] = None,
        title: Optional[str] = None,
        last_error: Optional[str] = None,
    ) -> SourceVideoRecord:
        """Update exhaustion memory, clip count, status, title, or error for source_videos."""
        patch: dict[str, Any] = {
            "last_processed_at": datetime.now(timezone.utc).isoformat(),
        }
        if used_ranges is not None:
            patch["used_ranges"] = used_ranges
        if total_clips_generated is not None:
            patch["total_clips_generated"] = int(total_clips_generated)
        if status is not None:
            patch["status"] = status
        if title:
            patch["title"] = title[:300]
        if last_error is not None:
            patch["last_error"] = _redact(last_error, self._service_key)[:2000]

        url = f"{self.supabase_url}/rest/v1/source_videos"
        with httpx.Client(timeout=20.0) as client:
            resp = client.patch(
                url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "return=representation",
                    }
                ),
                params={"id": f"eq.{source_id}"},
                json=patch,
            )
            self._raise_for_status(resp, f"update source_video {source_id}")
            return SourceVideoRecord.model_validate(resp.json()[0])

    def get_system_state(self, key: str) -> Optional[dict[str, Any]]:
        url = f"{self.supabase_url}/rest/v1/system_state"
        params = {"select": "value,updated_at", "key": f"eq.{key}", "limit": "1"}
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            self._raise_for_status(resp, f"get system_state ({key})")
            rows = resp.json()
        if not rows:
            return None
        val = rows[0].get("value")
        return val if isinstance(val, dict) else {"value": val}

    def set_system_state(self, key: str, value: dict[str, Any]) -> None:
        url = f"{self.supabase_url}/rest/v1/system_state"
        payload = {
            "key": key,
            "value": value,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                url,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "resolution=merge-duplicates",
                    }
                ),
                params={"on_conflict": "key"},
                json=payload,
            )
            self._raise_for_status(resp, f"set system_state ({key})")

    def is_kaggle_lock_active(self, stale_minutes: int = 90) -> bool:
        """Return True if kaggle_run_lock is set and younger than ``stale_minutes``."""
        state = self.get_system_state("kaggle_run_lock")
        if not state or not state.get("locked"):
            return False
        started_raw = state.get("started_at")
        if not started_raw:
            return False
        try:
            started_dt = _parse_iso_dt(started_raw)
        except Exception:
            return False
        age = datetime.now(timezone.utc) - started_dt
        return age < timedelta(minutes=stale_minutes)

    def set_kaggle_run_lock(self, meta: Optional[dict[str, Any]] = None) -> None:
        payload: dict[str, Any] = {
            "locked": True,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        if meta:
            payload.update(meta)
        self.set_system_state("kaggle_run_lock", payload)

    def clear_kaggle_run_lock(self) -> None:
        self.set_system_state(
            "kaggle_run_lock",
            {
                "locked": False,
                "cleared_at": datetime.now(timezone.utc).isoformat(),
            },
        )
