"""Phase 2 stock B-roll fetcher defaulting cleanly to Pixabay Video API."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.models import BRollCut, ClipPlan

BRollProvider = Literal["pixabay", "pexels"]


class BRollAsset(BaseModel):
    """Downloaded and cached B-roll video file mapped to a ClipPlan BRollCut."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cut: BRollCut
    local_path: Path
    provider: BRollProvider
    provider_video_id: str
    source_url: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    duration_sec: float = Field(..., gt=0.0)


def fetch_broll_clip(
    cut: BRollCut,
    cache_dir: Path,
    pixabay_api_key: Optional[str] = None,
    pexels_api_key: Optional[str] = None,
    min_height: int = 720,
) -> BRollAsset:
    """Fetch a stock B-roll video clip for a single ``BRollCut``.

    Phase 2 implementation details:
    - Defaults cleanly to the **Pixabay Video API** (``https://pixabay.com/api/videos/``)
      whenever ``PEXELS_API_KEY`` is missing or unavailable.
    - Optionally queries **Pexels Video API** (``https://api.pexels.com/videos/search``)
      as a secondary source when ``pexels_api_key`` is configured, or falls back to
      Pixabay automatically on missing key / rate limit / empty results.
    - Prefers HD/vertical-friendly MP4 streams >= ``min_height`` and >= ``cut.duration``.
    - Caches downloaded MP4 assets inside ``cache_dir`` using deterministic filenames
      under ``pathlib.Path`` so repeated queries avoid redundant API calls.
    """
    raise NotImplementedError("Implemented in Phase 2")


def fetch_broll_for_plan(
    plan: ClipPlan,
    cache_dir: Path,
    pixabay_api_key: Optional[str] = None,
    pexels_api_key: Optional[str] = None,
) -> list[BRollAsset]:
    """Resolve and download all ``broll_cuts`` defined in a ``ClipPlan``.

    Phase 2 implementation details:
    - Iterates ``plan.broll_cuts``, invokes ``fetch_broll_clip`` for each cut with
      clean fallback queries if an exact search yields zero hits, and returns the
      ordered list of ``BRollAsset`` descriptors.
    """
    raise NotImplementedError("Implemented in Phase 2")
