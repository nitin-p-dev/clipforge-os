"""Phase 4 Facebook Page Reels publisher via Meta Graph API (v22.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx

from core.config import Settings, is_configured_value

FB_GRAPH_BASE = "https://graph.facebook.com/v22.0"


def _format_description(description: str, hashtags: list[str], max_len: int = 2200) -> str:
    tags = " ".join(tag if tag.startswith("#") else f"#{tag}" for tag in hashtags if tag.strip())
    body = description.strip()
    full = f"{body}\n\n{tags}".strip() if (body and tags) else (body or tags)
    return full[:max_len]


def _normalize_meta_value(raw: str) -> tuple[str, bool]:
    """Strip whitespace, newlines, and surrounding quotes; return (clean, had_ws_or_quotes)."""
    had_ws_or_quotes = (
        any(ch.isspace() for ch in raw)
        or raw.startswith(('"', "'"))
        or raw.endswith(('"', "'"))
    )
    clean = raw.strip()
    while len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ('"', "'"):
        clean = clean[1:-1].strip()
    clean = clean.strip("\"'")
    clean = "".join(clean.split())
    return clean, had_ws_or_quotes


def _resolve_raw_and_clean(setting_value: str, env_name: str) -> tuple[str, bool]:
    clean, had_ws_or_quotes = _normalize_meta_value(setting_value)
    env_raw = os.getenv(env_name)
    if env_raw is not None:
        env_clean, env_had = _normalize_meta_value(env_raw)
        if env_clean == clean:
            had_ws_or_quotes = had_ws_or_quotes or env_had
    return clean, had_ws_or_quotes


def _is_meta_oauth_error(resp_text: str) -> bool:
    try:
        payload = json.loads(resp_text)
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            if err.get("code") == 190:
                return True
            if str(err.get("type") or "").lower() == "oauthexception":
                return True
    except Exception:
        pass
    low = resp_text.lower()
    return "oauthexception" in low or '"code":190' in low or '"code": 190' in low


def _auth_diag_suffix(
    resp_text: str,
    clean_token: str,
    had_ws_or_quotes: bool,
    api_base: str,
) -> str:
    if not _is_meta_oauth_error(resp_text):
        return ""
    host = urlparse(api_base).netloc or api_base
    return (
        f" [AUTH_DIAG host={host} token_len={len(clean_token)} "
        f"starts_with_EAA={clean_token.startswith('EAA')} "
        f"has_whitespace_or_quotes={had_ws_or_quotes}]"
    )


def _redact(text: str, *secrets: str) -> str:
    clean = text.strip().replace("\n", " ")[:300]
    for secret in secrets:
        if secret and secret in clean:
            clean = clean.replace(secret, "[REDACTED]")
    return clean


def publish_facebook_reel(
    video_source: str | Path,
    description: str,
    hashtags: list[str],
    settings: Settings,
) -> str:
    """Publish a Facebook Page Reel via start -> rupload (file_url or bytes) -> finish."""
    if not is_configured_value(settings.fb_page_id) or not is_configured_value(
        settings.fb_page_access_token
    ):
        raise ValueError(
            "FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN must be configured for Facebook Reels."
        )

    assert settings.fb_page_id is not None and settings.fb_page_access_token is not None
    raw_token = settings.fb_page_access_token
    page_id, _ = _resolve_raw_and_clean(settings.fb_page_id, "FB_PAGE_ID")
    access_token, token_had_ws_or_quotes = _resolve_raw_and_clean(
        raw_token, "FB_PAGE_ACCESS_TOKEN"
    )
    if not page_id or not access_token:
        raise ValueError(
            "FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN must be non-empty after normalization."
        )
    reels_endpoint = f"{FB_GRAPH_BASE}/{page_id}/video_reels"
    full_description = _format_description(description, hashtags)
    source_str = str(video_source).strip()
    is_remote_url = source_str.startswith(("http://", "https://"))

    with httpx.Client(timeout=180.0) as client:
        # Step 1: Initialize upload session
        start_resp = client.post(
            reels_endpoint,
            data={
                "upload_phase": "start",
                "access_token": access_token,
            },
        )
        if start_resp.status_code >= 400:
            diag = _auth_diag_suffix(
                start_resp.text, access_token, token_had_ws_or_quotes, FB_GRAPH_BASE
            )
            raise RuntimeError(
                f"Facebook Reels start failed (HTTP {start_resp.status_code}): "
                f"{_redact(start_resp.text, raw_token, access_token)}{diag}"
            )
        start_data = start_resp.json()
        video_id = str(start_data.get("video_id") or "").strip()
        upload_url = str(
            start_data.get("upload_url")
            or f"https://rupload.facebook.com/video-upload/v22.0/{video_id}"
        ).strip()
        if not video_id:
            raise RuntimeError("Facebook Reels start phase returned no video_id.")

        # Step 2: Upload via remote file_url header OR local binary MP4
        if is_remote_url:
            upload_resp = client.post(
                upload_url,
                headers={
                    "Authorization": f"OAuth {access_token}",
                    "file_url": source_str,
                },
            )
        else:
            local_mp4 = Path(video_source).expanduser().resolve()
            if not local_mp4.is_file():
                raise FileNotFoundError(f"Facebook Reel MP4 not found: {local_mp4}")
            payload = local_mp4.read_bytes()
            upload_resp = client.post(
                upload_url,
                headers={
                    "Authorization": f"OAuth {access_token}",
                    "offset": "0",
                    "file_size": str(len(payload)),
                    "Content-Type": "application/octet-stream",
                },
                content=payload,
            )
        if upload_resp.status_code >= 400:
            diag = _auth_diag_suffix(
                upload_resp.text, access_token, token_had_ws_or_quotes, upload_url
            )
            raise RuntimeError(
                f"Facebook Reels upload failed (HTTP {upload_resp.status_code}): "
                f"{_redact(upload_resp.text, raw_token, access_token)}{diag}"
            )

        # Step 3: Finish & publish Reel
        finish_resp = client.post(
            reels_endpoint,
            data={
                "upload_phase": "finish",
                "video_id": video_id,
                "video_state": "PUBLISHED",
                "description": full_description,
                "access_token": access_token,
            },
        )
        if finish_resp.status_code >= 400:
            diag = _auth_diag_suffix(
                finish_resp.text, access_token, token_had_ws_or_quotes, FB_GRAPH_BASE
            )
            raise RuntimeError(
                f"Facebook Reels finish failed (HTTP {finish_resp.status_code}): "
                f"{_redact(finish_resp.text, raw_token, access_token)}{diag}"
            )
        return video_id
