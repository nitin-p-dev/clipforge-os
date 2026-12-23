"""Initialize and verify Supabase public storage bucket and clips_queue table."""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings, is_configured_value  # noqa: E402

REQUIRED_QUEUE_COLUMNS = ("yt_status", "ig_status", "fb_status")


def _safe_error_message(resp: httpx.Response, secret: str) -> str:
    """Return a concise response error message with secret values redacted."""
    text = resp.text.strip().replace("\n", " ")[:200]
    if secret and secret in text:
        text = text.replace(secret, "[REDACTED]")
    return f"HTTP {resp.status_code}: {text}"


def _is_bucket_missing_response(resp: httpx.Response) -> bool:
    """Detect Supabase Storage 'bucket not found' across 404 and 400 variants."""
    if resp.status_code == 404:
        return True
    if resp.status_code == 400 and "not found" in resp.text.lower():
        return True
    return False


def ensure_public_bucket(
    client: httpx.Client,
    supabase_url: str,
    service_key: str,
    bucket: str,
    headers: dict[str, str],
) -> bool:
    """Ensure the configured Supabase Storage bucket exists with public=True."""
    bucket_url = f"{supabase_url}/storage/v1/bucket/{bucket}"
    list_or_create_url = f"{supabase_url}/storage/v1/bucket"

    try:
        resp = client.get(bucket_url, headers=headers)
    except Exception as exc:
        print(f"[FAIL] Storage Bucket ({bucket}): Connection error ({type(exc).__name__}).")
        return False

    if resp.status_code == 200:
        data = resp.json()
        if bool(data.get("public", False)):
            print(f"[PASS] Storage Bucket ({bucket}): Already exists and is public.")
            return True

        print(
            f"[INFO] Storage Bucket ({bucket}): Exists with public=False; updating to public=True..."
        )
        try:
            upd = client.put(
                bucket_url,
                headers=headers,
                json={"id": bucket, "name": bucket, "public": True},
            )
        except Exception as exc:
            print(
                f"[FAIL] Storage Bucket ({bucket}): Failed updating visibility ({type(exc).__name__})."
            )
            return False

        if upd.status_code in (200, 201):
            print(f"[PASS] Storage Bucket ({bucket}): Updated to public=True.")
            return True
        print(
            f"[FAIL] Storage Bucket ({bucket}): Could not set public=True "
            f"({_safe_error_message(upd, service_key)})."
        )
        return False

    if _is_bucket_missing_response(resp):
        print(f"[INFO] Storage Bucket ({bucket}): Not found; creating with public=True...")
        try:
            created = client.post(
                list_or_create_url,
                headers=headers,
                json={"id": bucket, "name": bucket, "public": True},
            )
        except Exception as exc:
            print(
                f"[FAIL] Storage Bucket ({bucket}): Creation failed ({type(exc).__name__})."
            )
            return False

        if created.status_code in (200, 201):
            print(f"[PASS] Storage Bucket ({bucket}): Created successfully with public=True.")
            return True
        print(
            f"[FAIL] Storage Bucket ({bucket}): Creation failed "
            f"({_safe_error_message(created, service_key)})."
        )
        return False

    print(
        f"[FAIL] Storage Bucket ({bucket}): Unexpected check response "
        f"({_safe_error_message(resp, service_key)})."
    )
    return False


def verify_clips_queue_table(
    client: httpx.Client,
    supabase_url: str,
    service_key: str,
    headers: dict[str, str],
) -> bool:
    """Verify public.clips_queue is reachable and includes required status columns."""
    select_cols = ",".join(REQUIRED_QUEUE_COLUMNS)
    table_url = f"{supabase_url}/rest/v1/clips_queue?select={select_cols}&limit=1"

    try:
        resp = client.get(table_url, headers=headers)
    except Exception as exc:
        print(f"[FAIL] Table (clips_queue): Connection error ({type(exc).__name__}).")
        return False

    if resp.status_code == 200:
        print(
            "[PASS] Table (clips_queue): Reachable with required columns "
            f"({', '.join(REQUIRED_QUEUE_COLUMNS)})."
        )
        return True

    if resp.status_code == 404 or "PGRST205" in resp.text:
        print(
            "[FAIL] Table (clips_queue): Not found. Run supabase/schema.sql "
            "in the Supabase SQL Editor."
        )
        return False

    if resp.status_code == 400 and ("42703" in resp.text or "PGRST204" in resp.text or "column" in resp.text.lower()):
        print(
            "[FAIL] Table (clips_queue): Missing one or more required columns "
            f"({', '.join(REQUIRED_QUEUE_COLUMNS)}). Run supabase/schema.sql to migrate "
            f"({_safe_error_message(resp, service_key)})."
        )
        return False

    print(
        "[FAIL] Table (clips_queue): Verification failed "
        f"({_safe_error_message(resp, service_key)})."
    )
    return False


def main() -> int:
    settings = get_settings(reload=True)
    supabase_url = settings.supabase_url
    service_key = settings.supabase_service_key
    bucket = settings.supabase_bucket

    if not is_configured_value(supabase_url) or not is_configured_value(service_key):
        print(
            "[FAIL] SUPABASE_URL or SUPABASE_SERVICE_KEY is missing or still a placeholder in .env."
        )
        return 1

    assert supabase_url is not None and service_key is not None
    host = urlparse(supabase_url).netloc or "supabase"
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
    }

    print("=" * 72)
    print("ClipForge-OS Supabase Storage & Queue Initializer")
    print(f"Target Host : {host}")
    print(f"Bucket      : {bucket}")
    print("=" * 72)

    with httpx.Client(timeout=15.0) as client:
        bucket_ok = ensure_public_bucket(client, supabase_url, service_key, bucket, headers)
        table_ok = verify_clips_queue_table(client, supabase_url, service_key, headers)

    print("-" * 72)
    if bucket_ok and table_ok:
        print("Result: PASS (bucket and clips_queue schema verified)")
        return 0
    print("Result: FAIL (review checks above)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
