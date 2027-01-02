"""Environment configuration loader and Path registry for ClipForge-OS."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProjectPaths(BaseModel):
    """Pathlib-based directory registry safe for spaces in workspace paths."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    root: Path
    core_dir: Path
    publisher_dir: Path
    schemas_dir: Path
    supabase_dir: Path
    notebooks_dir: Path
    scripts_dir: Path
    assets_dir: Path
    bgm_dir: Path
    sfx_dir: Path
    fonts_dir: Path
    work_dir: Path
    output_dir: Path

    @classmethod
    def discover(cls, root: Path | None = None) -> ProjectPaths:
        """Build canonical workspace paths anchored at the repository root."""
        base = (root or Path(__file__).resolve().parent.parent).resolve()
        assets = base / "assets"
        return cls(
            root=base,
            core_dir=base / "core",
            publisher_dir=base / "publisher",
            schemas_dir=base / "schemas",
            supabase_dir=base / "supabase",
            notebooks_dir=base / "notebooks",
            scripts_dir=base / "scripts",
            assets_dir=assets,
            bgm_dir=assets / "bgm",
            sfx_dir=assets / "sfx",
            fonts_dir=assets / "fonts",
            work_dir=base / "work",
            output_dir=base / "output",
        )

    def ensure_runtime_dirs(self) -> None:
        """Create ephemeral runtime directories (work/ and output/) on demand."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


def _clean_env_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def is_configured_value(value: str | None) -> bool:
    """Return True when a secret/setting is populated and not a template placeholder."""
    return bool(value and "PASTE_YOUR_" not in value)


def _parse_bool(value: str | bool | None, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off", ""}:
        return False
    raise ValueError(f"Invalid boolean environment value: {value!r}")


def _parse_int(value: str | int | None, default: int) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    return int(value)


class Settings(BaseModel):
    """Validated runtime settings sourced from .env, Kaggle Secrets, or GitHub Secrets."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    # AI & B-Roll Providers
    gemini_api_key: Optional[str] = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1, max_length=80)
    groq_api_key: Optional[str] = Field(default=None)
    whisper_model: Optional[str] = Field(default=None, max_length=40)
    yt_cookies_path: Optional[Path] = Field(default=None)
    pixabay_api_key: Optional[str] = Field(default=None)
    pexels_api_key: Optional[str] = Field(default=None)

    # Supabase Storage & Queue
    supabase_url: Optional[str] = Field(default=None)
    supabase_service_key: Optional[str] = Field(default=None)
    supabase_bucket: str = Field(default="clips", min_length=1, max_length=64)

    # Platform Toggles
    enable_instagram: bool = Field(default=True)
    enable_youtube: bool = Field(default=False)
    enable_facebook: bool = Field(default=False)

    # Instagram Graph API
    ig_access_token: Optional[str] = Field(default=None)
    ig_user_id: Optional[str] = Field(default=None)

    # YouTube Data API v3
    yt_client_id: Optional[str] = Field(default=None)
    yt_client_secret: Optional[str] = Field(default=None)
    yt_refresh_token: Optional[str] = Field(default=None)

    # Facebook Graph API
    fb_page_id: Optional[str] = Field(default=None)
    fb_page_access_token: Optional[str] = Field(default=None)

    # Scheduling, Rendering Limits & Branding
    channel_brand_name: str = Field(default="ClipForge_Brand_Name", max_length=100)
    channel_watermark_text: str = Field(default="", max_length=60)
    default_post_interval_hours: int = Field(default=4, ge=1, le=168)
    max_daily_posts_per_platform: int = Field(default=6, ge=1, le=50)
    publish_window_start_ist: int = Field(default=12, ge=0, le=23)
    publish_window_end_ist: int = Field(default=23, ge=0, le=23)
    due_grace_minutes: int = Field(default=45, ge=0, le=180)
    max_clip_size_mb: int = Field(default=44, ge=10, le=50)
    allow_synthetic_bgm: bool = Field(default=False)

    # v2 Autonomous Factory (Notifications, Telegram Intake & Kaggle Auto-Trigger)
    telegram_bot_token: Optional[str] = Field(default=None)
    telegram_chat_id: Optional[str] = Field(default=None)
    alert_email_from: Optional[str] = Field(default=None)
    alert_email_app_password: Optional[str] = Field(default=None)
    alert_email_to: Optional[str] = Field(default=None)
    kaggle_username: Optional[str] = Field(default=None)
    kaggle_key: Optional[str] = Field(default=None)
    kaggle_kernel_id: str = Field(default="itsonetieal/notebookcea612d7e9", min_length=3, max_length=120)
    low_queue_threshold: int = Field(default=2, ge=0, le=50)
    post_interval_hours: Optional[int] = Field(default=None, ge=1, le=168)

    # Filesystem Context
    paths: ProjectPaths = Field(default_factory=ProjectPaths.discover)
    env_file_loaded: Optional[Path] = Field(default=None)

    @field_validator("supabase_url")
    @classmethod
    def validate_supabase_url(cls, value: Optional[str]) -> Optional[str]:
        """Normalize Supabase URL and verify HTTP/HTTPS scheme when provided."""
        if value is None:
            return None
        normalized = value.rstrip("/")
        if not normalized.startswith(("https://", "http://")):
            raise ValueError("SUPABASE_URL must start with https:// or http://")
        return normalized

    @classmethod
    def from_env(
        cls,
        env_file: Path | None = None,
        project_root: Path | None = None,
    ) -> Settings:
        """Load environment variables via python-dotenv (without overriding secrets)."""
        paths = ProjectPaths.discover(project_root)
        candidate_env = env_file if env_file is not None else (paths.root / ".env")
        loaded_path: Path | None = None
        if candidate_env.is_file():
            load_dotenv(dotenv_path=candidate_env, override=False)
            loaded_path = candidate_env

        raw_cookies = _clean_env_str(os.getenv("YT_COOKIES_PATH"))
        cookies_path = Path(raw_cookies).expanduser() if raw_cookies else None

        return cls(
            gemini_api_key=_clean_env_str(os.getenv("GEMINI_API_KEY")),
            gemini_model=_clean_env_str(os.getenv("GEMINI_MODEL")) or "gemini-3.5-flash-lite",
            groq_api_key=_clean_env_str(os.getenv("GROQ_API_KEY")),
            whisper_model=_clean_env_str(os.getenv("WHISPER_MODEL")),
            yt_cookies_path=cookies_path,
            pixabay_api_key=_clean_env_str(os.getenv("PIXABAY_API_KEY")),
            pexels_api_key=_clean_env_str(os.getenv("PEXELS_API_KEY")),
            supabase_url=_clean_env_str(os.getenv("SUPABASE_URL")),
            supabase_service_key=_clean_env_str(os.getenv("SUPABASE_SERVICE_KEY")),
            supabase_bucket=_clean_env_str(os.getenv("SUPABASE_BUCKET")) or "clips",
            enable_instagram=_parse_bool(os.getenv("ENABLE_INSTAGRAM"), True),
            enable_youtube=_parse_bool(os.getenv("ENABLE_YOUTUBE"), False),
            enable_facebook=_parse_bool(os.getenv("ENABLE_FACEBOOK"), False),
            ig_access_token=_clean_env_str(os.getenv("IG_ACCESS_TOKEN")),
            ig_user_id=_clean_env_str(os.getenv("IG_USER_ID")),
            yt_client_id=_clean_env_str(os.getenv("YT_CLIENT_ID")),
            yt_client_secret=_clean_env_str(os.getenv("YT_CLIENT_SECRET")),
            yt_refresh_token=_clean_env_str(os.getenv("YT_REFRESH_TOKEN")),
            fb_page_id=_clean_env_str(os.getenv("FB_PAGE_ID")),
            fb_page_access_token=_clean_env_str(os.getenv("FB_PAGE_ACCESS_TOKEN")),
            channel_brand_name=_clean_env_str(os.getenv("CHANNEL_BRAND_NAME"))
            or "ClipForge_Brand_Name",
            channel_watermark_text=_clean_env_str(os.getenv("CHANNEL_WATERMARK_TEXT"))
            or "",
            default_post_interval_hours=_parse_int(
                os.getenv("DEFAULT_POST_INTERVAL_HOURS"), 4
            ),
            max_daily_posts_per_platform=_parse_int(
                os.getenv("MAX_DAILY_POSTS_PER_PLATFORM"), 6
            ),
            publish_window_start_ist=_parse_int(
                os.getenv("PUBLISH_WINDOW_START_IST"), 12
            ),
            publish_window_end_ist=_parse_int(
                os.getenv("PUBLISH_WINDOW_END_IST"), 23
            ),
            due_grace_minutes=_parse_int(
                os.getenv("DUE_GRACE_MINUTES"), 45
            ),
            max_clip_size_mb=_parse_int(os.getenv("MAX_CLIP_SIZE_MB"), 44),
            allow_synthetic_bgm=_parse_bool(os.getenv("ALLOW_SYNTHETIC_BGM"), False),
            telegram_bot_token=_clean_env_str(os.getenv("TELEGRAM_BOT_TOKEN")),
            telegram_chat_id=_clean_env_str(os.getenv("TELEGRAM_CHAT_ID")),
            alert_email_from=_clean_env_str(os.getenv("ALERT_EMAIL_FROM")),
            alert_email_app_password=_clean_env_str(os.getenv("ALERT_EMAIL_APP_PASSWORD")),
            alert_email_to=_clean_env_str(os.getenv("ALERT_EMAIL_TO")),
            kaggle_username=_clean_env_str(os.getenv("KAGGLE_USERNAME")),
            kaggle_key=_clean_env_str(os.getenv("KAGGLE_KEY")),
            kaggle_kernel_id=_clean_env_str(os.getenv("KAGGLE_KERNEL_ID"))
            or "itsonetieal/notebookcea612d7e9",
            low_queue_threshold=_parse_int(os.getenv("LOW_QUEUE_THRESHOLD"), 2),
            post_interval_hours=(
                _parse_int(os.getenv("POST_INTERVAL_HOURS"), 2)
                if _clean_env_str(os.getenv("POST_INTERVAL_HOURS"))
                else None
            ),
            paths=paths,
            env_file_loaded=loaded_path,
        )

    def enabled_platforms(self) -> list[str]:
        """Return ordered list of currently enabled publishing platforms."""
        active: list[str] = []
        if self.enable_youtube:
            active.append("youtube")
        if self.enable_instagram:
            active.append("instagram")
        if self.enable_facebook:
            active.append("facebook")
        return active

    def broll_provider_priority(self) -> list[str]:
        """Return B-roll provider order, defaulting cleanly to Pixabay when Pexels is absent."""
        providers: list[str] = []
        if is_configured_value(self.pixabay_api_key):
            providers.append("pixabay")
        if is_configured_value(self.pexels_api_key):
            providers.append("pexels")
        if not providers:
            # Always default to Pixabay as primary contract even before key injection.
            providers.append("pixabay")
        return providers

    def missing_pipeline_keys(self) -> list[str]:
        """Return missing environment variable names required for CPU worker runs."""
        missing: list[str] = []
        if not is_configured_value(self.groq_api_key):
            missing.append("GROQ_API_KEY")
        if not is_configured_value(self.gemini_api_key):
            missing.append("GEMINI_API_KEY")
        if not is_configured_value(self.pixabay_api_key) and not is_configured_value(
            self.pexels_api_key
        ):
            missing.append("PIXABAY_API_KEY")
        if not is_configured_value(self.supabase_url):
            missing.append("SUPABASE_URL")
        if not is_configured_value(self.supabase_service_key):
            missing.append("SUPABASE_SERVICE_KEY")
        return missing

    def missing_publisher_keys(self) -> list[str]:
        """Return missing environment variable names required for enabled publishers."""
        missing: list[str] = []
        if not is_configured_value(self.supabase_url):
            missing.append("SUPABASE_URL")
        if not is_configured_value(self.supabase_service_key):
            missing.append("SUPABASE_SERVICE_KEY")
        if self.enable_instagram:
            if not is_configured_value(self.ig_access_token):
                missing.append("IG_ACCESS_TOKEN")
            if not is_configured_value(self.ig_user_id):
                missing.append("IG_USER_ID")
        if self.enable_youtube:
            if not is_configured_value(self.yt_client_id):
                missing.append("YT_CLIENT_ID")
            if not is_configured_value(self.yt_client_secret):
                missing.append("YT_CLIENT_SECRET")
            if not is_configured_value(self.yt_refresh_token):
                missing.append("YT_REFRESH_TOKEN")
        if self.enable_facebook:
            if not is_configured_value(self.fb_page_id):
                missing.append("FB_PAGE_ID")
            if not is_configured_value(self.fb_page_access_token):
                missing.append("FB_PAGE_ACCESS_TOKEN")
        return missing


@lru_cache(maxsize=1)
def _cached_settings() -> Settings:
    return Settings.from_env()


def get_settings(env_file: Path | None = None, reload: bool = False) -> Settings:
    """Return cached application settings, or reload from a specific .env path."""
    if env_file is not None:
        return Settings.from_env(env_file=env_file)
    if reload:
        _cached_settings.cache_clear()
    return _cached_settings()
