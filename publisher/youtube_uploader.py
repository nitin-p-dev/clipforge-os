"""Phase 4 YouTube Shorts uploader via YouTube Data API v3."""

from __future__ import annotations

from pathlib import Path

from core.config import Settings


def upload_youtube_short(
    video_path: Path,
    title: str,
    description: str,
    hashtags: list[str],
    settings: Settings,
    privacy_status: str = "public",
) -> str:
    """Upload a vertical MP4 short to YouTube using OAuth2 refresh credentials.

    Phase 4 implementation details:
    - Refreshes an OAuth2 access token using ``YT_CLIENT_ID``, ``YT_CLIENT_SECRET``,
      and ``YT_REFRESH_TOKEN`` via ``google.oauth2.credentials.Credentials``.
    - Ensures ``#Shorts`` is included in title/description metadata and clips remain
      <= 115s so YouTube classifies the upload as a Short.
    - Executes a chunked ``MediaFileUpload(..., resumable=True)`` call to
      ``youtube.videos().insert(...)`` and returns the resulting ``yt_video_id``.
    """
    raise NotImplementedError("Implemented in Phase 4")
