"""One-time local OAuth2 helper to generate YT_REFRESH_TOKEN for YouTube Data API v3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Obtain a YouTube OAuth2 refresh token from client_secret.json."
    )
    parser.add_argument(
        "--client-secret",
        type=Path,
        default=PROJECT_ROOT / "client_secret.json",
        help="Path to downloaded Google Cloud OAuth Desktop client_secret.json.",
    )
    args = parser.parse_args(argv)

    secret_path = args.client_secret.expanduser().resolve()
    if not secret_path.is_file():
        print(
            f"[ERROR] client_secret.json not found at: {secret_path}\n"
            "Download an OAuth 2.0 Desktop App JSON from Google Cloud Console "
            "(with YouTube Data API v3 enabled) and place it in the project root.",
            file=sys.stderr,
        )
        return 1

    try:
        from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore[import-untyped]
    except ImportError:
        print(
            "[ERROR] google-auth-oauthlib is not installed. "
            "Run: pip install -r requirements-publisher.txt",
            file=sys.stderr,
        )
        return 1

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), scopes=SCOPES)
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
    )

    if not creds.refresh_token:
        print(
            "[ERROR] Google returned no refresh_token. Revoke previous app access "
            "in your Google Account and re-run with prompt='consent'.",
            file=sys.stderr,
        )
        return 1

    print("=" * 72)
    print("YouTube OAuth2 Credentials Ready — paste into .env / GitHub Secrets:")
    print("=" * 72)
    print(f"YT_CLIENT_ID={creds.client_id}")
    print(f"YT_CLIENT_SECRET={creds.client_secret}")
    print(f"YT_REFRESH_TOKEN={creds.refresh_token}")
    print("=" * 72)
    print("Keep client_secret.json and these values private (both are gitignored).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
