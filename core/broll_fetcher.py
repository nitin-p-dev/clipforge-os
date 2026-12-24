"""Phase 3 stock B-roll fetcher (Pixabay primary, optional Pexels) with HD 9:16 prep."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from pydantic import BaseModel, ConfigDict, Field

from core.config import is_configured_value
from core.ingest import find_ffmpeg_binary
from core.models import BRollCut, ClipPlan

logger = logging.getLogger(__name__)

BRollProvider = Literal["pixabay", "pexels"]

MIN_BROLL_DURATION_SEC = 2.0
MAX_BROLL_DURATION_SEC = 3.0
MAX_ASPECT_RATIO_MISMATCH = 2.05

_ABSTRACT_WORDS = frozenset(
    {
        "funny",
        "viral",
        "success",
        "mindset",
        "attitude",
        "strategy",
        "concept",
        "idea",
        "life",
        "vibe",
        "good",
        "bad",
        "best",
        "epic",
        "awesome",
        "thing",
        "stuff",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "with",
        "by",
        "from",
        "into",
        "over",
        "under",
        "and",
        "or",
        "is",
        "are",
        "be",
        "very",
        "shot",
        "video",
        "clip",
        "footage",
    }
)


class BRollAsset(BaseModel):
    """Downloaded, cached, and 9:16-prepared B-roll asset bound to a BRollCut."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cut: BRollCut
    local_path: Path
    raw_path: Optional[Path] = None
    provider: BRollProvider
    provider_video_id: str
    source_url: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    duration_sec: float = Field(..., gt=0.0)


def _normalize_query(query: str) -> str:
    return " ".join(re.sub(r"[^a-zA-Z0-9\s]+", " ", query.lower()).split())


def _query_hash(query: str) -> str:
    return hashlib.sha256(_normalize_query(query).encode("utf-8")).hexdigest()[:12]


def build_query_fallbacks(query: str) -> list[str]:
    """Generate progressively simpler concrete search queries (skipping abstract filler)."""
    normalized = _normalize_query(query)
    if not normalized:
        return []
    words = normalized.split()
    content = [w for w in words if w not in _STOPWORDS and w not in _ABSTRACT_WORDS]
    if not content:
        content = [w for w in words if w not in _STOPWORDS] or words

    candidates: list[str] = [" ".join(content[:3]) if len(content) > 3 else " ".join(content)]
    if normalized not in candidates:
        candidates.append(normalized)
    if len(content) >= 2:
        candidates.append(" ".join(content[-2:]))
        candidates.append(" ".join(content[:2]))
    if len(content) >= 1:
        candidates.append(content[-1])
        candidates.append(content[0])

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _tag_overlap_score(query: str, tags_str: str) -> int:
    """Measure literal keyword overlap between search query and stock hit tags."""
    q_tokens = {
        w
        for w in _normalize_query(query).split()
        if w not in _STOPWORDS and w not in _ABSTRACT_WORDS and len(w) >= 3
    }
    if not q_tokens:
        return 0
    tag_tokens = {
        w
        for w in re.sub(r"[^a-zA-Z0-9\s]+", " ", tags_str.lower()).split()
        if len(w) >= 3
    }
    exact = len(q_tokens & tag_tokens)
    partial = sum(
        1 for qt in q_tokens if any(qt in tt or tt in qt for tt in tag_tokens)
    )
    return exact * 2 + partial


def _is_acceptable_aspect(width: int, height: int) -> bool:
    """Reject ultra-wide panoramic or ultra-flat strips that crop poorly to 9:16."""
    if width <= 0 or height <= 0:
        return False
    ratio = width / float(height)
    return (1.0 / MAX_ASPECT_RATIO_MISMATCH) <= ratio <= MAX_ASPECT_RATIO_MISMATCH


def _pick_pixabay_stream(
    videos_dict: dict[str, Any],
    min_height: int,
) -> dict[str, Any] | None:
    """Choose best HD MP4 stream from Pixabay hit (favoring vertical & <=1920p)."""
    candidates: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for tier in ("large", "medium", "small"):
        info = videos_dict.get(tier)
        if not isinstance(info, dict):
            continue
        url = str(info.get("url") or "").strip()
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        size = int(info.get("size") or 0)
        if not url or w <= 0 or h <= 0:
            continue
        meets_min = 1 if h >= min_height else 0
        is_vertical = 1 if h >= w else 0
        reasonable_res = 1 if max(w, h) <= 2160 else 0
        # Prefer meeting min_height, vertical orientation, reasonable size (not 4K bloat)
        score = (meets_min, reasonable_res, is_vertical, min(h, 1920) - (size // 5_000_000))
        candidates.append((score, {"url": url, "width": w, "height": h}))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def _pick_pexels_stream(
    video_files: list[dict[str, Any]],
    min_height: int,
) -> dict[str, Any] | None:
    candidates: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for vf in video_files:
        if str(vf.get("file_type") or "") != "video/mp4":
            continue
        url = str(vf.get("link") or "").strip()
        w = int(vf.get("width") or 0)
        h = int(vf.get("height") or 0)
        if not url or w <= 0 or h <= 0:
            continue
        meets_min = 1 if h >= min_height else 0
        is_vertical = 1 if h >= w else 0
        reasonable_res = 1 if max(w, h) <= 2160 else 0
        score = (meets_min, reasonable_res, is_vertical, min(h, 1920))
        candidates.append((score, {"url": url, "width": w, "height": h}))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def _search_pixabay(
    client: httpx.Client,
    api_key: str,
    query: str,
    min_height: int,
) -> dict[str, Any] | None:
    resp = client.get(
        "https://pixabay.com/api/videos/",
        params={
            "key": api_key,
            "q": query,
            "per_page": 8,
            "safesearch": "true",
        },
    )
    if resp.status_code != 200:
        logger.warning("Pixabay API HTTP %s for query '%s'.", resp.status_code, query)
        return None

    hits = resp.json().get("hits") or []
    best_entry: tuple[tuple[int, int, int, int, int], dict[str, Any]] | None = None
    for hit in hits:
        stream = _pick_pixabay_stream(hit.get("videos") or {}, min_height=min_height)
        if not stream:
            continue
        aspect_ok = 1 if _is_acceptable_aspect(stream["width"], stream["height"]) else 0
        if not aspect_ok and len(hits) > 1:
            continue  # Skip severely mismatched ultra-wide/panoramic hits
        dur = float(hit.get("duration") or 0.0)
        is_vert = 1 if stream["height"] >= stream["width"] else 0
        enough_dur = 1 if dur >= 2.5 else 0
        relevance = _tag_overlap_score(query, str(hit.get("tags") or ""))
        rank = (aspect_ok, relevance, enough_dur, is_vert, min(stream["height"], 1920))
        candidate = {
            "provider": "pixabay",
            "provider_video_id": str(hit.get("id")),
            "source_url": stream["url"],
            "width": stream["width"],
            "height": stream["height"],
            "duration_sec": max(1.0, dur),
            "relevance_score": relevance,
        }
        if best_entry is None or rank > best_entry[0]:
            best_entry = (rank, candidate)
    return best_entry[1] if best_entry else None


def _search_pexels(
    client: httpx.Client,
    api_key: str,
    query: str,
    min_height: int,
) -> dict[str, Any] | None:
    resp = client.get(
        "https://api.pexels.com/videos/search",
        headers={"Authorization": api_key},
        params={"query": query, "per_page": 6, "orientation": "portrait"},
    )
    if resp.status_code != 200:
        logger.warning("Pexels API HTTP %s for query '%s'.", resp.status_code, query)
        return None

    videos = resp.json().get("videos") or []
    for video in videos:
        stream = _pick_pexels_stream(video.get("video_files") or [], min_height=min_height)
        if not stream:
            continue
        if not _is_acceptable_aspect(stream["width"], stream["height"]):
            continue
        return {
            "provider": "pexels",
            "provider_video_id": str(video.get("id")),
            "source_url": stream["url"],
            "width": stream["width"],
            "height": stream["height"],
            "duration_sec": max(1.0, float(video.get("duration") or 3.0)),
        }
    return None


def _download_binary_mp4(client: httpx.Client, url: str, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file() and target_path.stat().st_size > 10_000:
        return target_path

    tmp_path = target_path.with_suffix(".tmp.mp4")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65_536):
                fh.write(chunk)
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded empty B-roll file from {url}")
    tmp_path.replace(target_path)
    return target_path


def prepare_broll_clip(
    raw_path: Path,
    output_path: Path,
    duration_sec: float,
    target_width: int = 1080,
    target_height: int = 1920,
    fps: int = 30,
    overwrite: bool = False,
) -> Path:
    """Scale, center-crop, mute, and apply subtle cinematic zoom motion (9:16 30fps)."""
    output_resolved = output_path.resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and output_resolved.is_file() and output_resolved.stat().st_size > 10_000:
        return output_resolved

    ffmpeg_exe = find_ffmpeg_binary()
    dur = max(0.5, round(duration_sec, 3))
    tmp_out = output_resolved.with_suffix(".tmp.mp4")

    # Fill 1080x1920 with 1.06x overscan then smoothly drift zoom in (1.0 -> 1.05x)
    vf = (
        f"scale={target_width}:{target_height}:force_original_aspect_ratio=increase,"
        f"crop={target_width}:{target_height},"
        f"scale=w='trunc({target_width}*(1+0.05*min(t/{dur:.3f},1))/2)*2':"
        f"h='trunc({target_height}*(1+0.05*min(t/{dur:.3f},1))/2)*2':eval=frame,"
        f"crop={target_width}:{target_height}:(iw-{target_width})/2:(ih-{target_height})/2,"
        f"fps={fps},format=yuv420p,setsar=1"
    )
    cmd = [
        ffmpeg_exe,
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(raw_path.resolve()),
        "-t",
        f"{dur:.3f}",
        "-an",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        stderr_tail = (proc.stderr or "").strip()[-400:]
        raise RuntimeError(f"FFmpeg B-roll prep failed (exit {proc.returncode}): {stderr_tail}")
    tmp_out.replace(output_resolved)
    return output_resolved


def fetch_broll_clip(
    cut: BRollCut,
    cache_dir: Path,
    pixabay_api_key: Optional[str] = None,
    pexels_api_key: Optional[str] = None,
    min_height: int = 720,
    target_width: int = 1080,
    target_height: int = 1920,
    fps: int = 30,
) -> Optional[BRollAsset]:
    """Fetch, cache, and prepare a 9:16 muted B-roll clip (Pixabay primary, Pexels optional)."""
    cache_resolved = cache_dir.resolve()
    cache_resolved.mkdir(parents=True, exist_ok=True)

    has_pixabay = is_configured_value(pixabay_api_key)
    has_pexels = is_configured_value(pexels_api_key)
    if not has_pixabay and not has_pexels:
        logger.warning(
            "Skipping B-roll '%s': neither PIXABAY_API_KEY nor PEXELS_API_KEY is configured.",
            cut.search_query,
        )
        return None

    q_hash = _query_hash(cut.search_query)
    meta_file = cache_resolved / f"meta_{q_hash}.json"
    hit_meta: dict[str, Any] | None = None

    if meta_file.is_file():
        try:
            cached = json.loads(meta_file.read_text(encoding="utf-8"))
            raw_candidate = cache_resolved / str(cached.get("raw_filename", ""))
            if raw_candidate.is_file() and raw_candidate.stat().st_size > 10_000:
                hit_meta = cached
        except Exception:
            hit_meta = None

    raw_path: Path | None = None
    if hit_meta is None:
        fallbacks = build_query_fallbacks(cut.search_query)
        try:
            with httpx.Client(timeout=20.0) as client:
                for attempt_query in fallbacks:
                    if has_pixabay and pixabay_api_key:
                        hit_meta = _search_pixabay(
                            client=client,
                            api_key=pixabay_api_key,
                            query=attempt_query,
                            min_height=min_height,
                        )
                    if hit_meta is None and has_pexels and pexels_api_key:
                        hit_meta = _search_pexels(
                            client=client,
                            api_key=pexels_api_key,
                            query=attempt_query,
                            min_height=min_height,
                        )
                    if hit_meta is not None:
                        hit_meta["matched_query"] = attempt_query
                        break

                if hit_meta is None:
                    logger.warning(
                        "No stock B-roll found for '%s' after fallbacks %s.",
                        cut.search_query,
                        fallbacks,
                    )
                    return None

                raw_filename = f"raw_{hit_meta['provider']}_{hit_meta['provider_video_id']}.mp4"
                raw_path = _download_binary_mp4(
                    client=client,
                    url=hit_meta["source_url"],
                    target_path=cache_resolved / raw_filename,
                )
                hit_meta["raw_filename"] = raw_filename
                meta_file.write_text(json.dumps(hit_meta, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("B-roll fetch failed for '%s': %s", cut.search_query, exc)
            return None
    else:
        raw_path = cache_resolved / str(hit_meta["raw_filename"])

    assert raw_path is not None and hit_meta is not None
    # Enforce punchy v2 B-roll duration cap [2.0s, 3.0s] so speaker stays center-stage.
    capped_duration = max(MIN_BROLL_DURATION_SEC, min(MAX_BROLL_DURATION_SEC, round(cut.duration, 3)))
    dur_tag = int(round(capped_duration * 10))
    prep_filename = (
        f"prep_{hit_meta['provider']}_{hit_meta['provider_video_id']}_"
        f"{target_width}x{target_height}_{fps}fps_d{dur_tag}.mp4"
    )
    try:
        prepared_path = prepare_broll_clip(
            raw_path=raw_path,
            output_path=cache_resolved / prep_filename,
            duration_sec=capped_duration,
            target_width=target_width,
            target_height=target_height,
            fps=fps,
        )
    except Exception as exc:
        logger.warning("B-roll preparation failed for '%s': %s", cut.search_query, exc)
        return None

    capped_cut = cut.model_copy(update={"duration": capped_duration})
    return BRollAsset(
        cut=capped_cut,
        local_path=prepared_path,
        raw_path=raw_path,
        provider=hit_meta["provider"],
        provider_video_id=str(hit_meta["provider_video_id"]),
        source_url=str(hit_meta["source_url"]),
        width=target_width,
        height=target_height,
        duration_sec=capped_duration,
    )


def fetch_broll_for_plan(
    plan: ClipPlan,
    cache_dir: Path,
    pixabay_api_key: Optional[str] = None,
    pexels_api_key: Optional[str] = None,
    target_width: int = 1080,
    target_height: int = 1920,
    fps: int = 30,
) -> list[BRollAsset]:
    """Resolve, download, and prepare all available B-roll cuts for a ``ClipPlan``."""
    assets: list[BRollAsset] = []
    for cut in plan.broll_cuts:
        asset = fetch_broll_clip(
            cut=cut,
            cache_dir=cache_dir,
            pixabay_api_key=pixabay_api_key,
            pexels_api_key=pexels_api_key,
            target_width=target_width,
            target_height=target_height,
            fps=fps,
        )
        if asset is not None:
            assets.append(asset)
    return assets
