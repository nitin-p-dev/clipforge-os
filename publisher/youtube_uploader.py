"""Phase 4 YouTube Shorts uploader via official YouTube Data API v3."""

from __future__ import annotations

import tempfile
from pathlib import Path

import httpx

from core.config import Settings, is_configured_value


def _format_shorts_title(title: str) -> str:
    clean = " ".join(title.split()).strip()
    if "#shorts" not in clean.lower():
        suffix = " #Shorts"
        max_base = 100 - len(suffix)
        clean = f"{clean[:max_base].rstrip()}{suffix}"
    return clean[:100]


def _format_shorts_description(description: str, hashtags: list[str]) -> str:
    tags = [tag if tag.startswith("#") else f"#{tag}" for tag in hashtags if tag.strip()]
    if not any(t.lower() == "#shorts" for t in tags):
        tags.append("#Shorts")
    tag_line = " ".join(tags)
    body = description.strip()
    full = f"{body}\n\n{tag_line}".strip() if body else tag_line
    return full[:5000]


def _download_temp_mp4(public_video_url: str, target_path: Path) -> Path:
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        with client.stream("GET", public_video_url) as resp:
            resp.raise_for_status()
            with target_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=131_072):
                    fh.write(chunk)
    if not target_path.is_file() or target_path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded empty MP4 from {public_video_url}")
    return target_path


def _upload_file_to_youtube(
    local_mp4: Path,
    title: str,
    description: str,
    hashtags: list[str],
    settings: Settings,
    privacy_status: str,
    category_id: str,
) -> str:
    from google.oauth2.credentials import Credentials  # type: ignore[import-untyped]
    from googleapiclient.discovery import build  # type: ignore[import-untyped]
    from googleapiclient.http import MediaFileUpload  # type: ignore[import-untyped]

    creds = Credentials(
        token=None,
        refresh_token=settings.yt_refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=settings.yt_client_id,
        client_secret=settings.yt_client_secret,
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    shorts_title = _format_shorts_title(title)
    shorts_desc = _format_shorts_description(description, hashtags)
    clean_tags = [t.lstrip("#") for t in hashtags if t.strip()][:15]
    if not any(t.lower() == "shorts" for t in clean_tags):
        clean_tags.append("Shorts")

    body = {
        "snippet": {
            "title": shorts_title,
            "description": shorts_desc,
            "tags": clean_tags,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(local_mp4),
        mimetype="video/mp4",
        chunksize=5 * 1024 * 1024,
        resumable=True,
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _status, response = request.next_chunk()

    video_id = str((response or {}).get("id") or "").strip()
    if not video_id:
        raise RuntimeError("YouTube Data API v3 upload returned no video ID.")
    return video_id


def upload_youtube_short(
    video_path: Path | str,
    title: str,
    description: str,
    hashtags: list[str],
    settings: Settings,
    privacy_status: str = "public",
    category_id: str = "22",
) -> str:
    """Upload a vertical MP4 short from a local path or public HTTPS URL.

    When ``video_path`` is a remote URL (e.g., Supabase ``public_video_url``), it
    is streamed into a temporary directory and deleted immediately after upload.
    """
    if (
        not is_configured_value(settings.yt_client_id)
        or not is_configured_value(settings.yt_client_secret)
        or not is_configured_value(settings.yt_refresh_token)
    ):
        raise ValueError(
            "YT_CLIENT_ID, YT_CLIENT_SECRET, and YT_REFRESH_TOKEN must be configured for YouTube."
        )

    source_str = str(video_path).strip()
    if source_str.startswith(("http://", "https://")):
        with tempfile.TemporaryDirectory(prefix="clipforge_yt_") as tmp_dir:
            temp_mp4 = Path(tmp_dir) / "upload_short.mp4"
            _download_temp_mp4(source_str, temp_mp4)
            return _upload_file_to_youtube(
                local_mp4=temp_mp4,
                title=title,
                description=description,
                hashtags=hashtags,
                settings=settings,
                privacy_status=privacy_status,
                category_id=category_id,
            )

    local_path = Path(video_path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(f"YouTube upload MP4 not found: {local_path}")
    return _upload_file_to_youtube(
        local_mp4=local_path,
        title=title,
        description=description,
        hashtags=hashtags,
        settings=settings,
        privacy_status=privacy_status,
        category_id=category_id,
    )
