"""Refresh a long-lived 60-day Instagram Login API token safely from .env."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings, is_configured_value  # noqa: E402
from publisher.instagram_uploader import refresh_long_lived_token  # noqa: E402


def _mask_token(token: str) -> str:
    if len(token) <= 10:
        return "[REDACTED]"
    return f"{token[:4]}...{token[-4:]} (len={len(token)})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refresh IG_ACCESS_TOKEN via Instagram Login API without leaking secrets."
    )
    parser.add_argument(
        "--show-token",
        action="store_true",
        help="Explicitly print the refreshed full access token so you can copy it.",
    )
    args = parser.parse_args(argv)

    settings = get_settings(reload=True)
    if not is_configured_value(settings.ig_access_token):
        print(
            "[ERROR] IG_ACCESS_TOKEN is missing or still a placeholder in .env.",
            file=sys.stderr,
        )
        return 1

    assert settings.ig_access_token is not None
    result = refresh_long_lived_token(settings.ig_access_token)
    new_token = str(result.get("access_token") or "")
    token_type = str(result.get("token_type") or "bearer")
    expires_in_sec = int(result.get("expires_in") or 0)
    expires_days = expires_in_sec / 86400.0 if expires_in_sec > 0 else 0.0

    print("=" * 72)
    print("ClipForge-OS Instagram Token Refresh")
    print("=" * 72)
    print(f"[PASS] Token refreshed successfully (type={token_type}).")
    print(f"       Expires in : {expires_days:.1f} day(s) ({expires_in_sec}s)")
    if args.show_token:
        print(f"       New token  : {new_token}")
    else:
        print(f"       Token mask : {_mask_token(new_token)}")
        print("       (Re-run with --show-token when ready to copy into Secrets.)")
    print("-" * 72)
    print("REMINDER: Update IG_ACCESS_TOKEN in:")
    print("  1. GitHub Repo -> Settings -> Secrets and variables -> Actions")
    print("  2. Local .env (and Kaggle/Colab Secrets if publishing from notebooks)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
