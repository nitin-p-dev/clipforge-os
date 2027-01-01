"""Phase 2 source video ingest (URL or local MP4) and 16kHz WAV extraction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, ConfigDict, Field


class IngestResult(BaseModel):
    """Metadata and local workspace file paths produced by core.ingest."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    job_id: str
    job_dir: Path
    source_url: str
    title: str
    channel_name: Optional[str] = None
    video_path: Path
    audio_path: Path
    duration_sec: float = Field(..., gt=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)


# Backwards-compatible alias for Phase 1 references.
SourceVideo = IngestResult


def _is_url(source: str | Path) -> bool:
    if isinstance(source, Path):
        return False
    parsed = urlparse(source.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _slugify(value: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_-").lower()
    return (cleaned or "video")[:max_len]


def _extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        candidate = parsed.path.strip("/").split("/")[0]
        return candidate if candidate else None
    if "youtube.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed"}:
            return parts[1]
    return None


def build_job_id(source: str | Path) -> str:
    """Create a deterministic, filesystem-safe job ID for caching work/<job_id>/."""
    if _is_url(source):
        url_str = str(source).strip()
        digest = hashlib.sha256(url_str.encode("utf-8")).hexdigest()[:8]
        yt_id = _extract_youtube_id(url_str)
        if yt_id:
            return f"yt_{_slugify(yt_id, max_len=20)}_{digest}"
        host = _slugify(urlparse(url_str).netloc.replace("www.", ""), max_len=16)
        return f"url_{host}_{digest}"

    local_path = Path(source).expanduser().resolve()
    stat = local_path.stat()
    fingerprint = f"{local_path}|{stat.st_size}|{int(stat.st_mtime)}"
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:8]
    return f"file_{_slugify(local_path.stem, max_len=24)}_{digest}"


def find_ffmpeg_binary() -> str:
    """Locate ffmpeg executable on PATH, falling back to imageio-ffmpeg if bundled."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg executable not found. Install ffmpeg (apt/winget) or imageio-ffmpeg."
        ) from exc


def find_ffprobe_binary() -> str | None:
    """Locate ffprobe executable on PATH when available."""
    return shutil.which("ffprobe")


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return round(num / den, 3) if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 0.0


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Probe duration, dimensions, and FPS using ffprobe (with OpenCV fallback)."""
    resolved = video_path.resolve()
    ffprobe_exe = find_ffprobe_binary()
    if ffprobe_exe:
        cmd = [
            ffprobe_exe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ]
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        payload = json.loads(proc.stdout)
        streams = payload.get("streams", [])
        video_stream = next(
            (s for s in streams if s.get("codec_type") == "video"),
            None,
        )
        fmt = payload.get("format", {})

        duration = float(
            (video_stream or {}).get("duration")
            or fmt.get("duration")
            or 0.0
        )
        width = int((video_stream or {}).get("width") or 0)
        height = int((video_stream or {}).get("height") or 0)
        fps = _parse_fps((video_stream or {}).get("avg_frame_rate")) or _parse_fps(
            (video_stream or {}).get("r_frame_rate")
        )
        if duration > 0 and width > 0 and height > 0:
            return {
                "duration_sec": round(duration, 3),
                "width": width,
                "height": height,
                "fps": fps if fps > 0 else 30.0,
            }

    # OpenCV fallback if ffprobe is absent or incomplete.
    try:
        import cv2  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "Unable to probe video metadata: ffprobe not found and opencv-python unavailable."
        ) from exc

    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file for metadata probing: {resolved}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frames / fps if fps > 0 and frames > 0 else 0.0
    finally:
        cap.release()

    if duration <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video metadata probed from: {resolved}")

    return {
        "duration_sec": round(duration, 3),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
    }


def extract_audio_wav(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
    overwrite: bool = False,
) -> Path:
    """Extract a 16kHz mono PCM WAV track from ``video_path`` via FFmpeg."""
    video_resolved = video_path.resolve()
    if not video_resolved.is_file():
        raise FileNotFoundError(f"Source video file not found: {video_resolved}")

    output_resolved = output_wav_path.resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and output_resolved.is_file() and output_resolved.stat().st_size > 0:
        return output_resolved

    ffmpeg_exe = find_ffmpeg_binary()
    temp_wav = output_resolved.with_suffix(".tmp.wav")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_resolved),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(temp_wav),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        if temp_wav.exists():
            temp_wav.unlink(missing_ok=True)
        stderr_tail = (proc.stderr or "").strip()[-400:]
        raise RuntimeError(
            f"FFmpeg audio extraction failed (exit {proc.returncode}): {stderr_tail}"
        )
    if not temp_wav.is_file() or temp_wav.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg produced an empty audio file: {temp_wav}")

    temp_wav.replace(output_resolved)
    return output_resolved


_NETSCAPE_COOKIE_HEADERS = (
    "# Netscape HTTP Cookie File",
    "# HTTP Cookie File",
)
_DEFAULT_COOKIE_MOUNT_DIRS: tuple[Path, ...] = (
    Path("/kaggle/input/datasets/itsonetieal/yt-cookies"),
    Path("/kaggle/input/yt-cookies"),
)
_KAGGLE_INPUT_ROOT = Path("/kaggle/input")
_MAX_COOKIE_SCAN_DEPTH = 4


def _check_netscape_cookies_file(path: Path) -> tuple[bool, int]:
    """Validate Netscape header reading only line 1 in memory (zero content leak)."""
    try:
        if not path.is_file():
            return False, 0
        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            return False, 0
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            first_line = fh.readline(512).lstrip("\ufeff").strip()
        return first_line.startswith(_NETSCAPE_COOKIE_HEADERS), size_bytes
    except OSError:
        return False, 0


def _iter_dir_txt_candidates(directory: Path) -> list[Path]:
    """Return *.txt files inside ``directory``, preferring filenames containing 'cookie'."""
    if not directory.is_dir():
        return []
    try:
        txts = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
    except OSError:
        return []
    return sorted(txts, key=lambda p: (0 if "cookie" in p.name.lower() else 1, p.name.lower()))


def _scan_nested_cookies_txt(input_root: Path, max_depth: int = _MAX_COOKIE_SCAN_DEPTH) -> list[Path]:
    """Scan ``input_root/**/cookies.txt`` up to ``max_depth`` levels safely."""
    if not input_root.is_dir():
        return []
    matches: list[Path] = []
    root_depth = len(input_root.parts)
    for current, dirs, files in os.walk(input_root):
        cur_path = Path(current)
        depth = len(cur_path.parts) - root_depth
        if depth >= max_depth:
            dirs[:] = []
        else:
            dirs.sort()
        for fname in files:
            if fname.lower() == "cookies.txt":
                matches.append(cur_path / fname)
    return sorted(matches)


def _validate_candidate_cookie_file(candidate: Path, seen: set[Path]) -> Path | None:
    try:
        key = candidate.resolve()
    except OSError:
        key = candidate
    if key in seen:
        return None
    seen.add(key)

    if not candidate.is_file():
        return None
    is_valid, size_bytes = _check_netscape_cookies_file(candidate)
    if is_valid:
        print(f"[COOKIES] Found valid Netscape cookies at {candidate} ({size_bytes} bytes)")
        return candidate
    print(f"[COOKIES][WARN] File at {candidate} is empty or missing Netscape header; skipping cookies")
    return None


def _resolve_cookies_file(
    cookies_path: Path | None,
    mount_dirs: tuple[Path, ...] = _DEFAULT_COOKIE_MOUNT_DIRS,
    input_root: Path = _KAGGLE_INPUT_ROOT,
) -> Path | None:
    """Resolve a valid Netscape cookies file using strict 5-tier priority without leaks."""
    seen: set[Path] = set()

    # Priority 1: Explicit argument or COOKIES_PATH / YT_COOKIES_PATH env var
    explicit_candidates: list[Path] = []
    if cookies_path is not None:
        explicit_candidates.append(cookies_path.expanduser())
    for env_key in ("COOKIES_PATH", "YT_COOKIES_PATH"):
        raw_env = os.getenv(env_key, "").strip()
        if raw_env:
            explicit_candidates.append(Path(raw_env).expanduser())

    for cand in explicit_candidates:
        if not cand.is_file():
            print(f"[COOKIES][WARN] Configured cookies path not found: {cand}; checking fallbacks")
            continue
        validated = _validate_candidate_cookie_file(cand, seen)
        if validated is not None:
            return validated

    # Priority 2 & 3: Verified dataset mount (/kaggle/input/datasets/itsonetieal/yt-cookies)
    # Priority 4: Legacy mount fallback (/kaggle/input/yt-cookies)
    for mount_dir in mount_dirs:
        exact = mount_dir / "cookies.txt"
        if exact.is_file():
            validated = _validate_candidate_cookie_file(exact, seen)
            if validated is not None:
                return validated
        for txt_cand in _iter_dir_txt_candidates(mount_dir):
            validated = _validate_candidate_cookie_file(txt_cand, seen)
            if validated is not None:
                return validated

    # Priority 5: Broad safe scan /kaggle/input/**/cookies.txt (depth-limited)
    for nested_cand in _scan_nested_cookies_txt(input_root):
        validated = _validate_candidate_cookie_file(nested_cand, seen)
        if validated is not None:
            return validated

    print("[COOKIES] No cookies file found; continuing without cookies")
    return None


_BOT_CHECK_MARKERS = (
    "sign in to confirm",
    "not a bot",
    "youtube blocked datacenter ip",
    "use --cookies",
    "cookies-from-browser",
    "cookies expired",
    "login required",
    "bot detection",
    "http error 403",
    "http error 429",
)

_RETRYABLE_CLIENT_MARKERS = (
    "drm protected",
    "requested format is not available",
    "sabr",
    "sign in",
    "not a bot",
    "403",
    "unable to extract",
)


_PERMANENT_ERROR_MARKERS = (
    "drm protected",
    "video unavailable",
    "private video",
    "this video has been removed",
    "account associated with this video has been terminated",
)


class YouTubeAuthBotError(RuntimeError):
    """Raised when yt-dlp fails due to expired cookies or YouTube bot/IP auth gating."""


class PermanentSourceError(RuntimeError):
    """Raised when all fallback clients fail due to a permanent YouTube source error."""


def _is_bot_check_error(exc: Exception) -> bool:
    """Return True when yt-dlp fails due to YouTube bot-check / cookie / datacenter IP gating."""
    if isinstance(exc, YouTubeAuthBotError):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _BOT_CHECK_MARKERS)


def is_youtube_auth_bot_error(exc: Exception) -> bool:
    """Public helper identifying cookie/IP auth failures (distinct from permanent errors)."""
    return _is_bot_check_error(exc)


def is_permanent_source_error(exc: Exception) -> bool:
    """Return True only for true unrecoverable video restrictions (never bot/cookie auth)."""
    if isinstance(exc, YouTubeAuthBotError) or _is_bot_check_error(exc):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _PERMANENT_ERROR_MARKERS)


def _is_retryable_ytdlp_error(exc: Exception) -> bool:
    """Return True for bot-check or false-positive YouTube client/DRM errors."""
    if _is_bot_check_error(exc):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _RETRYABLE_CLIENT_MARKERS)


def _tmp_cookies_path() -> Path:
    """Return private temp cookie path under /tmp (never under /kaggle/working/)."""
    tmp_root = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    return tmp_root / "clipforge_yt_cookies.txt"


def _prepare_writable_cookies(cookies_file: Path, _job_dir: Path | None = None) -> Path:
    """Copy read-only cookies to /tmp/clipforge_yt_cookies.txt with 0600 permissions."""
    tmp_cookies = _tmp_cookies_path()
    tmp_cookies.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cookies_file, tmp_cookies)
    try:
        os.chmod(tmp_cookies, 0o600)
    except OSError:
        pass
    return tmp_cookies


def _download_url_with_ytdlp(
    url: str,
    job_dir: Path,
    cookies_file: Path | None,
    max_height: int,
    force_redownload: bool,
) -> tuple[Path, str, str | None]:
    cached_video = job_dir / "source.mp4"
    meta_path = job_dir / "source_meta.json"
    if (
        not force_redownload
        and cached_video.is_file()
        and cached_video.stat().st_size > 0
        and meta_path.is_file()
    ):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cached_video, str(meta.get("title") or cached_video.stem), meta.get("channel_name")

    try:
        import yt_dlp  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed. Run: pip install -r requirements.txt"
        ) from exc

    format_selector = (
        f"bestvideo[ext=mp4][height<={max_height}]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[ext=mp4][height<={max_height}]/"
        f"best[height<={max_height}]/best"
    )
    ffmpeg_exe = shutil.which("ffmpeg")

    is_youtube = "youtube.com" in url.lower() or "youtu.be" in url.lower()
    tmp_cookies: Path | None = None
    attempts: list[tuple[str, list[str] | None, bool, int]] = [
        ("default", None, cookies_file is not None, 0),
    ]
    if is_youtube:
        if cookies_file is not None:
            attempts.append(("tv,web_embedded", ["tv", "web_embedded"], True, 1))
            attempts.append(("default_nocookies", None, False, 1))
        else:
            attempts.append(("tv,web_embedded", ["tv", "web_embedded"], False, 1))
        attempts.append(("tv_simply,mweb", ["tv_simply", "mweb"], False, 1))
        attempts.append(("android,ios", ["android", "ios"], False, 1))

    info: dict[str, Any] | None = None
    last_error: Exception | None = None
    attempt_errors: list[str] = []
    try:
        if cookies_file is not None:
            tmp_cookies = _prepare_writable_cookies(cookies_file, job_dir)

        for idx, (label, player_clients, use_cookies, sleep_req) in enumerate(attempts):
            ydl_opts: dict[str, Any] = {
                "format": format_selector,
                "merge_output_format": "mp4",
                "outtmpl": str(job_dir / "source.%(ext)s"),
                "noplaylist": True,
                "quiet": False,
                "no_warnings": True,
                "retries": 3,
                "fragment_retries": 3,
            }
            if sleep_req > 0:
                ydl_opts["sleep_interval_requests"] = sleep_req
            if player_clients is not None:
                ydl_opts["extractor_args"] = {
                    "youtube": {"player_client": player_clients}
                }
            if use_cookies and tmp_cookies is not None and tmp_cookies.is_file():
                ydl_opts["cookiefile"] = str(tmp_cookies)
            if ffmpeg_exe:
                ydl_opts["ffmpeg_location"] = str(Path(ffmpeg_exe).parent)

            try:
                if idx > 0:
                    print(
                        f"  [RETRY] Retrying yt-dlp with player_client={label} "
                        f"(cookies={'on' if use_cookies else 'off'}, sleep_requests={sleep_req}s)..."
                    )
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                break
            except Exception as exc:
                last_error = exc
                short_err = " ".join(str(exc).splitlines()).strip()[:180]
                attempt_errors.append(
                    f"{label}(cookies={'on' if use_cookies else 'off'}): {short_err}"
                )
                should_retry = (
                    idx + 1 < len(attempts)
                    and is_youtube
                    and _is_retryable_ytdlp_error(exc)
                )
                if not should_retry:
                    break
    finally:
        if tmp_cookies is not None and tmp_cookies.exists():
            tmp_cookies.unlink(missing_ok=True)

    if info is None:
        attempts_summary = "\n".join(f"  - {line}" for line in attempt_errors)
        combined_text = f"{last_error}\n{attempts_summary}".lower()
        has_bot_auth_error = (
            last_error is not None and _is_bot_check_error(last_error)
        ) or any(marker in combined_text for marker in _BOT_CHECK_MARKERS)
        is_permanent = (not has_bot_auth_error) and any(
            marker in combined_text for marker in _PERMANENT_ERROR_MARKERS
        )
        if has_bot_auth_error:
            raise YouTubeAuthBotError(
                f"YouTube blocked datacenter IP after all fallback clients "
                f"({len(attempt_errors)} attempt(s)):\n"
                f"{attempts_summary}\n"
                "Fix options:\n"
                "  1. Export browser cookies as Netscape cookies.txt, upload it to a "
                "PRIVATE Kaggle dataset, and mount it at "
                "'/kaggle/input/datasets/itsonetieal/yt-cookies/cookies.txt' "
                "(or legacy '/kaggle/input/yt-cookies/cookies.txt') or set COOKIES_PATH in Cell 1.\n"
                "  2. Download the video locally, upload it to a Kaggle dataset, "
                "and set LOCAL_VIDEO_PATH instead of VIDEO_URL."
            ) from last_error
        if is_permanent and attempt_errors:
            raise PermanentSourceError(
                f"Permanent YouTube source error after all fallback clients "
                f"({len(attempt_errors)} attempt(s)):\n{attempts_summary}"
            ) from last_error
        if last_error is not None and attempt_errors and _is_retryable_ytdlp_error(last_error):
            raise RuntimeError(
                f"yt-dlp failed after trying all fallback clients "
                f"({len(attempt_errors)} attempt(s)):\n{attempts_summary}"
            ) from last_error
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"yt-dlp failed to fetch metadata for {url}")

    title = str(info.get("title") or "Untitled Video")
    channel_name = info.get("uploader") or info.get("channel") or None

    video_path = job_dir / "source.mp4"
    if not video_path.is_file():
        candidates = sorted(
            p
            for p in job_dir.glob("source.*")
            if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
        )
        if not candidates:
            raise RuntimeError(f"yt-dlp completed but no video file was found in {job_dir}")
        video_path = candidates[0]

    meta_path.write_text(
        json.dumps(
            {
                "source_url": url,
                "title": title,
                "channel_name": channel_name,
                "video_filename": video_path.name,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return video_path, title, channel_name


def ingest_source(
    source: str | Path,
    work_root: Path,
    cookies_path: Path | None = None,
    max_height: int = 1080,
    job_id: str | None = None,
    force_redownload: bool = False,
) -> IngestResult:
    """Ingest a YouTube/Twitch URL or local video file into ``work/<job_id>/``.

    Creates the job directory, downloads/references the MP4 video (capped at
    ``max_height``), probes metadata via ffprobe/OpenCV, extracts a 16kHz mono
    PCM ``audio.wav``, and returns a structured ``IngestResult``.
    """
    is_remote = _is_url(source)
    resolved_job_id = job_id or build_job_id(source)
    job_dir = (work_root.resolve() / resolved_job_id)
    job_dir.mkdir(parents=True, exist_ok=True)

    if is_remote:
        source_url = str(source).strip()
        cookies_file = _resolve_cookies_file(cookies_path)
        video_path, title, channel_name = _download_url_with_ytdlp(
            url=source_url,
            job_dir=job_dir,
            cookies_file=cookies_file,
            max_height=max_height,
            force_redownload=force_redownload,
        )
    else:
        local_video = Path(source).expanduser().resolve()
        if not local_video.is_file():
            raise FileNotFoundError(f"Local video file not found: {local_video}")
        video_path = local_video
        source_url = local_video.as_uri()
        title = local_video.stem.replace("_", " ").strip() or local_video.stem
        channel_name = None

    metadata = probe_video_metadata(video_path)
    audio_path = extract_audio_wav(
        video_path=video_path,
        output_wav_path=job_dir / "audio.wav",
        sample_rate=16000,
        overwrite=force_redownload,
    )

    result = IngestResult(
        job_id=resolved_job_id,
        job_dir=job_dir,
        source_url=source_url,
        title=title,
        channel_name=channel_name,
        video_path=video_path.resolve(),
        audio_path=audio_path.resolve(),
        duration_sec=metadata["duration_sec"],
        width=metadata["width"],
        height=metadata["height"],
        fps=metadata["fps"],
    )

    (job_dir / "ingest_result.json").write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return result


def download_source_video(
    url: str,
    output_dir: Path,
    cookies_path: Path | None = None,
    max_height: int = 1080,
) -> IngestResult:
    """Backwards-compatible wrapper around ``ingest_source`` for URL downloads."""
    return ingest_source(
        source=url,
        work_root=output_dir,
        cookies_path=cookies_path,
        max_height=max_height,
    )
