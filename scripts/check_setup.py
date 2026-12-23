"""Diagnostic CLI verifying ClipForge-OS Phase 1 setup, contracts, and API connectivity."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import Settings, get_settings, is_configured_value  # noqa: E402
from core.models import ClipManifest, ClipPlan  # noqa: E402

CheckStatus = Literal["PASS", "WARN", "SKIP", "FAIL"]


@dataclass
class CheckResult:
    name: str
    status: CheckStatus
    detail: str


EXPECTED_PATHS: tuple[str, ...] = (
    "core/__init__.py",
    "core/config.py",
    "core/models.py",
    "core/ingest.py",
    "core/transcribe.py",
    "core/director.py",
    "core/broll_fetcher.py",
    "core/reframer.py",
    "core/audio_mixer.py",
    "core/captions.py",
    "core/renderer.py",
    "publisher/__init__.py",
    "publisher/supabase_bridge.py",
    "publisher/youtube_uploader.py",
    "publisher/instagram_uploader.py",
    "publisher/facebook_uploader.py",
    "publisher/scheduler_worker.py",
    "schemas/clip_manifest.example.json",
    "supabase/schema.sql",
    "notebooks/kaggle_runner.ipynb",
    "notebooks/colab_runner.ipynb",
    "scripts/check_setup.py",
    "assets/bgm/.gitkeep",
    "assets/sfx/.gitkeep",
    "assets/fonts/.gitkeep",
    ".github/workflows/autopost.yml",
    "run_pipeline.py",
    "requirements.txt",
    "requirements-publisher.txt",
    ".env.example",
    ".gitignore",
    "README.md",
)


def check_directory_integrity(root: Path) -> CheckResult:
    """Verify all Phase 1 directories and module files are present."""
    missing = [rel for rel in EXPECTED_PATHS if not (root / rel).exists()]
    if missing:
        return CheckResult(
            name="Directory Integrity",
            status="FAIL",
            detail=f"Missing {len(missing)} expected file(s): {', '.join(missing[:5])}",
        )
    return CheckResult(
        name="Directory Integrity",
        status="PASS",
        detail=f"All {len(EXPECTED_PATHS)} expected project files exist under {root.name}/.",
    )


def check_notebooks_json(root: Path) -> CheckResult:
    """Verify Kaggle and Colab notebooks are valid Jupyter nbformat JSON files."""
    notebook_paths = [
        root / "notebooks" / "kaggle_runner.ipynb",
        root / "notebooks" / "colab_runner.ipynb",
    ]
    for nb_path in notebook_paths:
        try:
            payload = json.loads(nb_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return CheckResult(
                name="Cloud Notebooks JSON",
                status="FAIL",
                detail=f"{nb_path.name} failed JSON parsing: {exc}",
            )
        if payload.get("nbformat") != 4 or not isinstance(payload.get("cells"), list):
            return CheckResult(
                name="Cloud Notebooks JSON",
                status="FAIL",
                detail=f"{nb_path.name} is missing valid nbformat v4 cells.",
            )
    return CheckResult(
        name="Cloud Notebooks JSON",
        status="PASS",
        detail="kaggle_runner.ipynb and colab_runner.ipynb are valid nbformat v4 JSON.",
    )


def check_manifest_schema(root: Path) -> CheckResult:
    """Validate schemas/clip_manifest.example.json and duration/hook constraints."""
    sample_path = root / "schemas" / "clip_manifest.example.json"
    try:
        raw_json = sample_path.read_text(encoding="utf-8")
        manifest = ClipManifest.model_validate_json(raw_json)
    except Exception as exc:
        return CheckResult(
            name="Manifest Schema Contract",
            status="FAIL",
            detail=f"Example manifest validation failed: {exc}",
        )

    # Confirm strict duration bounds (<25s / >115s) and >8-word hook rejections work.
    try:
        ClipPlan(
            clip_id="bad_short",
            start_sec=0.0,
            end_sec=20.0,
            virality_score=80,
            hook_title="Too Short Clip",
            caption_text="Valid caption text.",
            bgm_mood="intense",
        )
        return CheckResult(
            name="Manifest Schema Contract",
            status="FAIL",
            detail="ClipPlan accepted a <25s clip duration.",
        )
    except ValidationError:
        pass

    try:
        ClipPlan(
            clip_id="bad_long",
            start_sec=0.0,
            end_sec=118.0,
            virality_score=80,
            hook_title="Too Long Clip",
            caption_text="Valid caption text.",
            bgm_mood="intense",
        )
        return CheckResult(
            name="Manifest Schema Contract",
            status="FAIL",
            detail="ClipPlan accepted a >115s clip duration.",
        )
    except ValidationError:
        pass

    try:
        ClipPlan(
            clip_id="bad_hook",
            start_sec=0.0,
            end_sec=40.0,
            virality_score=80,
            hook_title="One Two Three Four Five Six Seven Eight Nine",
            caption_text="Valid caption text.",
            bgm_mood="intense",
        )
        return CheckResult(
            name="Manifest Schema Contract",
            status="FAIL",
            detail="ClipPlan accepted >8 words in hook_title.",
        )
    except ValidationError:
        pass

    durations = [f"{c.duration_sec:.1f}s" for c in manifest.clips]
    return CheckResult(
        name="Manifest Schema Contract",
        status="PASS",
        detail=(
            f"Validated {len(manifest.clips)} sample clips "
            f"({', '.join(durations)}) with strict 25-115s and <=8-word guards."
        ),
    )


def check_env_and_toggles(root: Path, settings: Settings) -> list[CheckResult]:
    """Report .env presence, platform toggles, and B-roll provider priority."""
    results: list[CheckResult] = []
    env_path = root / ".env"
    if env_path.is_file():
        results.append(
            CheckResult(
                name=".env Presence",
                status="PASS",
                detail=f"Loaded local environment file from {env_path}.",
            )
        )
    else:
        results.append(
            CheckResult(
                name=".env Presence",
                status="WARN",
                detail=(
                    ".env not found locally (normal in Kaggle/Colab/GitHub Actions). "
                    "Copy .env.example to .env for local checks."
                ),
            )
        )

    enabled = settings.enabled_platforms()
    toggles_summary = (
        f"IG={settings.enable_instagram}, "
        f"YT={settings.enable_youtube}, "
        f"FB={settings.enable_facebook}"
    )
    if not enabled:
        results.append(
            CheckResult(
                name="Platform Toggles",
                status="WARN",
                detail=f"No publishing platforms enabled ({toggles_summary}).",
            )
        )
    else:
        missing_pub = settings.missing_publisher_keys()
        if missing_pub:
            results.append(
                CheckResult(
                    name="Platform Toggles",
                    status="WARN",
                    detail=(
                        f"Enabled: {', '.join(enabled)} ({toggles_summary}); "
                        f"missing credentials: {', '.join(missing_pub)}"
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Platform Toggles",
                    status="PASS",
                    detail=f"Enabled & configured: {', '.join(enabled)} ({toggles_summary}).",
                )
            )

    provider_order = " -> ".join(settings.broll_provider_priority())
    pexels_note = (
        "PEXELS_API_KEY configured (optional secondary)"
        if is_configured_value(settings.pexels_api_key)
        else "PEXELS_API_KEY unset (defaulting cleanly to Pixabay Video API)"
    )
    results.append(
        CheckResult(
            name="B-Roll Provider Policy",
            status="PASS",
            detail=f"Priority: {provider_order} | {pexels_note}.",
        )
    )
    return results


def check_supabase_connectivity(settings: Settings) -> list[CheckResult]:
    """Perform live REST & Storage API checks against Supabase if keys are set."""
    if not is_configured_value(settings.supabase_url) or not is_configured_value(
        settings.supabase_service_key
    ):
        reason = (
            "Placeholder value detected in .env; replace with real Supabase keys."
            if (settings.supabase_url or settings.supabase_service_key)
            else "SUPABASE_URL or SUPABASE_SERVICE_KEY not set."
        )
        return [
            CheckResult(
                name="Supabase Table (clips_queue)",
                status="SKIP",
                detail=reason,
            ),
            CheckResult(
                name=f"Supabase Bucket ({settings.supabase_bucket})",
                status="SKIP",
                detail=reason,
            ),
        ]

    headers = {
        "apikey": settings.supabase_service_key,
        "Authorization": f"Bearer {settings.supabase_service_key}",
    }
    results: list[CheckResult] = []

    with httpx.Client(timeout=10.0) as client:
        # 1. Table check via PostgREST
        table_url = f"{settings.supabase_url}/rest/v1/clips_queue?select=id&limit=1"
        try:
            resp = client.get(table_url, headers=headers)
            if resp.status_code == 200:
                results.append(
                    CheckResult(
                        name="Supabase Table (clips_queue)",
                        status="PASS",
                        detail="Connected to public.clips_queue successfully.",
                    )
                )
            elif resp.status_code == 404 or "PGRST205" in resp.text:
                results.append(
                    CheckResult(
                        name="Supabase Table (clips_queue)",
                        status="FAIL",
                        detail=(
                            "Table clips_queue not found. Run supabase/schema.sql in "
                            "the Supabase SQL Editor."
                        ),
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name="Supabase Table (clips_queue)",
                        status="FAIL",
                        detail=f"HTTP {resp.status_code}: {resp.text[:160]}",
                    )
                )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="Supabase Table (clips_queue)",
                    status="FAIL",
                    detail=f"Connection error: {exc}",
                )
            )

        # 2. Storage bucket check
        bucket_url = f"{settings.supabase_url}/storage/v1/bucket/{settings.supabase_bucket}"
        try:
            resp = client.get(bucket_url, headers=headers)
            if resp.status_code == 200:
                bucket_meta = resp.json()
                is_public = bool(bucket_meta.get("public", False))
                if is_public:
                    results.append(
                        CheckResult(
                            name=f"Supabase Bucket ({settings.supabase_bucket})",
                            status="PASS",
                            detail="Bucket exists and is configured as public.",
                        )
                    )
                else:
                    results.append(
                        CheckResult(
                            name=f"Supabase Bucket ({settings.supabase_bucket})",
                            status="WARN",
                            detail=(
                                "Bucket exists but public=false. Set public=true so "
                                "Instagram/Facebook Graph APIs can fetch video URLs."
                            ),
                        )
                    )
            else:
                results.append(
                    CheckResult(
                        name=f"Supabase Bucket ({settings.supabase_bucket})",
                        status="FAIL",
                        detail=f"HTTP {resp.status_code}: {resp.text[:160]}",
                    )
                )
        except Exception as exc:
            results.append(
                CheckResult(
                    name=f"Supabase Bucket ({settings.supabase_bucket})",
                    status="FAIL",
                    detail=f"Connection error: {exc}",
                )
            )

    return results


def check_pixabay_connectivity(settings: Settings) -> CheckResult:
    """Verify live Pixabay Video API response when PIXABAY_API_KEY is present."""
    if not is_configured_value(settings.pixabay_api_key):
        detail = (
            "Placeholder value detected in .env; replace with real PIXABAY_API_KEY."
            if settings.pixabay_api_key
            else "PIXABAY_API_KEY not set."
        )
        return CheckResult(
            name="Pixabay Video API",
            status="SKIP",
            detail=detail,
        )

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                "https://pixabay.com/api/videos/",
                params={
                    "key": settings.pixabay_api_key,
                    "q": "technology",
                    "per_page": 3,
                },
            )
        if resp.status_code == 200:
            payload = resp.json()
            hits = len(payload.get("hits", []))
            return CheckResult(
                name="Pixabay Video API",
                status="PASS",
                detail=f"Connected to Pixabay Video API (sample query returned {hits} hits).",
            )
        return CheckResult(
            name="Pixabay Video API",
            status="FAIL",
            detail=f"HTTP {resp.status_code}: {resp.text[:160]}",
        )
    except Exception as exc:
        return CheckResult(
            name="Pixabay Video API",
            status="FAIL",
            detail=f"Connection error: {exc}",
        )


def check_pexels_connectivity(settings: Settings) -> CheckResult:
    """Verify optional Pexels Video API response if PEXELS_API_KEY is set."""
    if not is_configured_value(settings.pexels_api_key):
        return CheckResult(
            name="Pexels Video API (Optional)",
            status="SKIP",
            detail="PEXELS_API_KEY not set (optional; Pixabay is primary).",
        )

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                "https://api.pexels.com/videos/search",
                headers={"Authorization": settings.pexels_api_key},
                params={"query": "technology", "per_page": 1},
            )
        if resp.status_code == 200:
            total = resp.json().get("total_results", 0)
            return CheckResult(
                name="Pexels Video API (Optional)",
                status="PASS",
                detail=f"Connected to Pexels Video API ({total} total results for sample).",
            )
        return CheckResult(
            name="Pexels Video API (Optional)",
            status="FAIL",
            detail=f"HTTP {resp.status_code}: {resp.text[:160]}",
        )
    except Exception as exc:
        return CheckResult(
            name="Pexels Video API (Optional)",
            status="FAIL",
            detail=f"Connection error: {exc}",
        )


def run_diagnostics(strict: bool = False) -> int:
    """Execute all ClipForge-OS diagnostic checks and print a pass/fail summary."""
    settings = get_settings(reload=True)
    root = settings.paths.root

    checks: list[CheckResult] = [
        check_directory_integrity(root),
        check_notebooks_json(root),
        check_manifest_schema(root),
        *check_env_and_toggles(root, settings),
        *check_supabase_connectivity(settings),
        check_pixabay_connectivity(settings),
        check_pexels_connectivity(settings),
    ]

    print("=" * 72)
    print("ClipForge-OS Phase 1 Diagnostic Check")
    print(f"Workspace: {root}")
    print("=" * 72)

    counts: dict[CheckStatus, int] = {"PASS": 0, "WARN": 0, "SKIP": 0, "FAIL": 0}
    for item in checks:
        counts[item.status] += 1
        print(f"[{item.status:<4}] {item.name}: {item.detail}")

    print("-" * 72)
    print(
        f"Summary -> PASS: {counts['PASS']} | WARN: {counts['WARN']} | "
        f"SKIP: {counts['SKIP']} | FAIL: {counts['FAIL']}"
    )
    print("=" * 72)

    if counts["FAIL"] > 0:
        return 1
    if strict and (counts["WARN"] > 0 or counts["SKIP"] > 0):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify ClipForge-OS structure, schemas, .env, and API connectivity."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code if any checks warn or skip (e.g. missing .env).",
    )
    args = parser.parse_args(argv)
    return run_diagnostics(strict=args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
