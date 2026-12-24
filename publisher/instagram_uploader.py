"""Phase 4 Instagram Reels uploader via official Instagram Login Graph API (v22.0)."""

from __future__ import annotations

import time
from typing import Any

import httpx

from core.config import Settings, is_configured_value

IG_GRAPH_BASE = "https://graph.instagram.com/v22.0"
IG_REFRESH_URL = "https://graph.instagram.com/refresh_access_token"


def _format_caption(caption: str, hashtags: list[str], max_len: int = 2200) -> str:
    tags = " ".join(tag if tag.startswith("#") else f"#{tag}" for tag in hashtags if tag.strip())
    body = caption.strip()
    full = f"{body}\n\n{tags}".strip() if (body and tags) else (body or tags)
    return full[:max_len]


def _redact(text: str, secret: str) -> str:
    clean = text.strip().replace("\n", " ")[:300]
    if secret and secret in clean:
        clean = clean.replace(secret, "[REDACTED]")
    return clean


def refresh_long_lived_token(access_token: str, timeout_sec: float = 20.0) -> dict[str, Any]:
    """Refresh a long-lived 60-day Instagram Login API token cleanly."""
    token = access_token.strip()
    if not token:
        raise ValueError("access_token cannot be empty.")

    with httpx.Client(timeout=timeout_sec) as client:
        resp = client.get(
            IG_REFRESH_URL,
            params={
                "grant_type": "ig_refresh_token",
                "access_token": token,
            },
        )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Instagram token refresh failed (HTTP {resp.status_code}): "
            f"{_redact(resp.text, token)}"
        )
    return dict(resp.json())


def publish_instagram_reel(
    public_video_url: str,
    caption: str,
    hashtags: list[str],
    settings: Settings,
    share_to_feed: bool = True,
    poll_timeout_sec: int = 180,
    poll_interval_sec: float = 5.0,
) -> str:
    """Publish a Reel via graph.instagram.com/v22.0 using a public HTTPS video URL.

    Flow:
    1. ``POST /{IG_USER_ID}/media`` (``media_type=REELS``, ``video_url=...``)
    2. Poll ``GET /{creation_id}?fields=status_code,status`` until ``FINISHED``
    3. ``POST /{IG_USER_ID}/media_publish`` -> returns ``ig_media_id``
    """
    if not is_configured_value(settings.ig_access_token) or not is_configured_value(
        settings.ig_user_id
    ):
        raise ValueError("IG_ACCESS_TOKEN and IG_USER_ID must be configured for Instagram Reels.")

    assert settings.ig_access_token is not None and settings.ig_user_id is not None
    access_token = settings.ig_access_token
    ig_user_id = settings.ig_user_id
    full_caption = _format_caption(caption, hashtags)

    with httpx.Client(timeout=30.0) as client:
        # 1. Create Reels media container
        create_resp = client.post(
            f"{IG_GRAPH_BASE}/{ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": public_video_url,
                "caption": full_caption,
                "share_to_feed": "true" if share_to_feed else "false",
                "access_token": access_token,
            },
        )
        if create_resp.status_code >= 400:
            raise RuntimeError(
                f"Instagram container creation failed (HTTP {create_resp.status_code}): "
                f"{_redact(create_resp.text, access_token)}"
            )
        creation_id = str(create_resp.json().get("id") or "").strip()
        if not creation_id:
            raise RuntimeError("Instagram container creation returned no creation_id.")

        # 2. Poll container processing status
        deadline = time.monotonic() + max(15, poll_timeout_sec)
        wait_sec = max(2.0, poll_interval_sec)
        while time.monotonic() < deadline:
            status_resp = client.get(
                f"{IG_GRAPH_BASE}/{creation_id}",
                params={
                    "fields": "status_code,status",
                    "access_token": access_token,
                },
            )
            if status_resp.status_code >= 400:
                raise RuntimeError(
                    f"Instagram status polling failed (HTTP {status_resp.status_code}): "
                    f"{_redact(status_resp.text, access_token)}"
                )
            payload = status_resp.json()
            status_code = str(payload.get("status_code") or "").upper()
            if status_code == "FINISHED":
                break
            if status_code in {"ERROR", "EXPIRED"}:
                detail = _redact(str(payload.get("status") or payload), access_token)
                raise RuntimeError(
                    f"Instagram Reel container {creation_id} entered {status_code}: {detail}"
                )
            time.sleep(wait_sec)
            wait_sec = min(15.0, wait_sec * 1.25)
        else:
            raise TimeoutError(
                f"Instagram Reel container {creation_id} did not finish within {poll_timeout_sec}s."
            )

        # 3. Publish finished container
        publish_resp = client.post(
            f"{IG_GRAPH_BASE}/{ig_user_id}/media_publish",
            data={
                "creation_id": creation_id,
                "access_token": access_token,
            },
        )
        if publish_resp.status_code >= 400:
            raise RuntimeError(
                f"Instagram media_publish failed (HTTP {publish_resp.status_code}): "
                f"{_redact(publish_resp.text, access_token)}"
            )
        media_id = str(publish_resp.json().get("id") or "").strip()
        if not media_id:
            raise RuntimeError("Instagram media_publish returned no ig_media_id.")
        return media_id
