"""Phase 4 Facebook Page Reels publisher via Meta Graph API (v22.0)."""

from __future__ import annotations

from pathlib import Path

import httpx

from core.config import Settings, is_configured_value

FB_GRAPH_BASE = "https://graph.facebook.com/v22.0"


def _format_description(description: str, hashtags: list[str], max_len: int = 2200) -> str:
    tags = " ".join(tag if tag.startswith("#") else f"#{tag}" for tag in hashtags if tag.strip())
    body = description.strip()
    full = f"{body}\n\n{tags}".strip() if (body and tags) else (body or tags)
    return full[:max_len]


def _redact(text: str, secret: str) -> str:
    clean = text.strip().replace("\n", " ")[:300]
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
    page_id = settings.fb_page_id
    access_token = settings.fb_page_access_token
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
            raise RuntimeError(
                f"Facebook Reels start failed (HTTP {start_resp.status_code}): "
                f"{_redact(start_resp.text, access_token)}"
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
            raise RuntimeError(
                f"Facebook Reels upload failed (HTTP {upload_resp.status_code}): "
                f"{_redact(upload_resp.text, access_token)}"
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
            raise RuntimeError(
                f"Facebook Reels finish failed (HTTP {finish_resp.status_code}): "
                f"{_redact(finish_resp.text, access_token)}"
            )
        return video_id
