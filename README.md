# ClipForge-OS

An industry-grade, **100% free, zero-local-GPU-load** automated short-form video clipping and multi-platform publishing engine.

Turn any 5-minute to 3-hour YouTube podcast, Twitch VOD, or local MP4 into monetization-safe **1080x1920 (9:16)** vertical shorts — complete with active-speaker face-tracked reframing, Pixabay HD B-roll interrupts, word-by-word karaoke `.ass` captions, viral 3-second hook banner, contextual SFX, FFmpeg `sidechaincompress` auto-BGM ducking, and 24/7 staggered auto-posting to **Instagram Reels**, **YouTube Shorts**, and **Facebook Reels**.

---

## Architecture

```mermaid
flowchart LR
    A["Laptop Code\n& GitHub Repo"] -->|"git pull"| B["Kaggle T4 x2 GPU\n(or Colab T4 Backup)"]
    B -->|"1. yt-dlp / local MP4\n2. faster-whisper words\n3. Gemini Viral Director\n4. Pixabay B-roll + Reframe\n5. Sidechain Audio + ASS\n6. h264_nvenc Render"| C["Supabase Free Tier\nclips bucket + clips_queue"]
    C -->|"Every 2h cron\n(0 */2 * * *)"| D["GitHub Actions\nscheduler_worker.py"]
    D --> E["Instagram Reels"]
    D --> F["YouTube Shorts"]
    D --> G["Facebook Reels"]
    D -->|"Auto-delete MP4\nafter all active publish"| C
```

- **Zero Local GPU Load:** Heavy Whisper transcription and FFmpeg `h264_nvenc` rendering run exclusively on free **Kaggle T4 x2** (or backup **Google Colab T4**) notebooks.
- **Zero-Cost Cloud Queue:** **Supabase** stores pending MP4s temporarily in the public `clips` bucket and coordinates multi-platform delivery state via `public.clips_queue`.
- **1 GB Free-Tier Protection:** `publisher/scheduler_worker.py` automatically deletes each MP4 from Supabase Storage **only** after every enabled platform reaches `PUBLISHED` (or permanent `FAILED`).
- **24/7 Hands-Free Publishing:** **GitHub Actions Cron** installs ultra-lightweight `requirements-publisher.txt` (zero PyTorch/Whisper/MediaPipe/OpenCV) in seconds and publishes staggered clips while respecting `MAX_DAILY_POSTS_PER_PLATFORM`.

---

## Secrets Checklist (Kaggle vs GitHub Actions)

Never commit `.env`, `cookies.txt`, or `client_secret.json` — all are excluded by `.gitignore`.

| Variable | Kaggle / Colab Secrets | GitHub Actions Secrets | Purpose |
| :--- | :---: | :---: | :--- |
| `GEMINI_API_KEY` | **Required** | — | Gemini structured JSON viral clip director |
| `PIXABAY_API_KEY` | **Required** | — | Primary stock HD B-roll video source |
| `PEXELS_API_KEY` | Optional | — | Secondary B-roll fallback (Pixabay is primary) |
| `GEMINI_MODEL` | Optional | — | Override default (`gemini-3.5-flash-lite`) |
| `WHISPER_MODEL` | Optional | — | Override default (`medium` CUDA / `base` CPU) |
| `SUPABASE_URL` | **Required** | **Required** | Supabase project HTTPS endpoint |
| `SUPABASE_SERVICE_KEY` | **Required** | **Required** | Service-role key (bypasses RLS for worker) |
| `SUPABASE_BUCKET` | Optional (`clips`) | Optional (`clips`) | Public Supabase storage bucket name |
| `ENABLE_INSTAGRAM` | Optional (`true`) | Optional (`true`) | Enable Instagram Reels publishing |
| `ENABLE_YOUTUBE` | Optional (`false`) | Optional (`false`) | Enable YouTube Shorts publishing |
| `ENABLE_FACEBOOK` | Optional (`false`) | Optional (`false`) | Enable Facebook Page Reels publishing |
| `IG_ACCESS_TOKEN` | Optional | **Req if IG=true** | Long-lived Instagram Login API token (60d) |
| `IG_USER_ID` | Optional | **Req if IG=true** | Instagram professional account numeric ID |
| `YT_CLIENT_ID` | Optional | **Req if YT=true** | Google OAuth2 Desktop client ID |
| `YT_CLIENT_SECRET` | Optional | **Req if YT=true** | Google OAuth2 Desktop client secret |
| `YT_REFRESH_TOKEN` | Optional | **Req if YT=true** | Generated once via `scripts/auth_youtube.py` |
| `FB_PAGE_ID` | Optional | **Req if FB=true** | Facebook Page ID for Reels Graph API |
| `FB_PAGE_ACCESS_TOKEN` | Optional | **Req if FB=true** | Long-lived Facebook Page access token |
| `DEFAULT_POST_INTERVAL_HOURS` | Optional (`4`) | Optional (`4`) | Spacing between staggered `scheduled_at` slots |
| `MAX_DAILY_POSTS_PER_PLATFORM` | Optional (`4`) | Optional (`4`) | Anti-spam 24-hour cap per platform |
| `CHANNEL_BRAND_NAME` | Optional | — | Brand name reference |
| `CHANNEL_WATERMARK_TEXT` | Optional | — | Subtle corner watermark (e.g. `@YourHandle`) |

> **Note:** On Kaggle/Colab, `ENABLE_INSTAGRAM`, `ENABLE_YOUTUBE`, and `ENABLE_FACEBOOK` control which platform columns are marked `PENDING` vs `SKIPPED` when inserting into `clips_queue`.

---

## Quick Start

### 1. Local Setup & Verification
```bash
cp .env.example .env
# Fill in your real API keys in .env, then run supabase/schema.sql in Supabase SQL Editor.
python scripts/init_supabase_storage.py
python scripts/check_setup.py
```

### 2. Run on Kaggle T4 x2 (Recommended 1-Click Workflow)
1. Upload/open [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) in Kaggle.
2. Enable **Accelerator: GPU T4 x2** and **Internet: On**.
3. Add required secrets under **Add-ons -> Secrets**.
4. In **Cell 1**, paste `VIDEO_URL` (or `LOCAL_VIDEO_PATH` from `/kaggle/input/...`), set `MAX_CLIPS = 6`, `STOP_AFTER = "publish"`, and click **Save & Run All**.
5. Optional: If YouTube bot-checks cloud IPs, upload your browser `cookies.txt` as a **Private Kaggle Dataset** and point `COOKIES_PATH` to it.

### 3. Backup Run on Google Colab T4
1. Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Colab.
2. Set **Runtime -> Change runtime type -> T4 GPU** and add secrets in the **Secrets** sidebar.
3. Toggle `MOUNT_GOOGLE_DRIVE = True` if loading large local MP4s or `cookies.txt` from Drive.

### 4. Monitor Queue & Maintain Tokens Locally
```bash
# View upcoming schedule in IST (Asia/Kolkata), scores, and IG/YT/FB status
python scripts/queue_status.py

# Reset failed clips back to PENDING with retry_count=0
python scripts/queue_status.py --retry-failed

# Purge completed rows older than 14 days
python scripts/queue_status.py --purge-old 14

# Refresh 60-day Instagram Login API token (masked by default)
python scripts/refresh_ig_token.py
python scripts/refresh_ig_token.py --show-token

# One-time local YouTube OAuth2 token generator (uses client_secret.json)
python scripts/auth_youtube.py
```

---

## Upgrading Audio & Font Assets

Starter synthetic SFX and ambient BGM are generated automatically via `python scripts/prepare_assets.py` (ignored by git so your repo stays lean). To upgrade to studio-grade audio and typography:

1. **Background Music (`assets/bgm/`):**
   - Drop copyright-free `.mp3` / `.wav` / `.m4a` tracks into mood subfolders (`assets/bgm/intense/`, `assets/bgm/podcast/`, `assets/bgm/dark/`, `assets/bgm/chill/`, `assets/bgm/motivational/`) — or directly in `assets/bgm/` with the mood in the filename (e.g., `intense_phonk.mp3`, `podcast_lofi.wav`).
   - Great free sources: YouTube Audio Library, Pixabay Music, Uppbeat (free tier with attribution if required).
2. **Sound Effects (`assets/sfx/`):**
   - Replace starter files using exact names: `whoosh.wav`, `riser.wav`, `pop.wav`, `boom.wav`, `glitch.wav` (`.mp3` / `.m4a` also supported).
   - `audio_mixer.py` places cues at exact millisecond offsets and prevents clipping via `alimiter` + `-14 LUFS` `loudnorm`.
3. **Custom Bold Font (`assets/fonts/`):**
   - Drop a bold `.ttf` or `.otf` (e.g., `Montserrat-ExtraBold.ttf`, `Poppins-Black.ttf`, `Inter-ExtraBold.ttf`) into `assets/fonts/`. `captions.py` and `renderer.py` detect and embed it automatically via `libass` `fontsdir`.

---

## Safe Monetization & Posting Cadence Tips

- **Warm Up New Accounts:** Start at **3–4 clips/day** spaced **4 hours apart** (`DEFAULT_POST_INTERVAL_HOURS=4`, `MAX_DAILY_POSTS_PER_PLATFORM=4`) for the first 2–3 weeks before scaling higher.
- **Transformative Editing Density:** Keep B-roll interrupts frequent (every 5–8 seconds, 2.0–3.5s each), active-speaker crop + Ken Burns micro-zoom enabled, `.ass` karaoke captions burned in, and `sidechaincompress` BGM ducking active to avoid reused-content flags.
- **Strict Platform Duration:** ClipForge-OS enforces `25–115s` in `core/models.py` and `supabase/schema.sql` (`<=118s` output cap), staying safely under Reels/Shorts limits.
- **Avoid Duplicate Uploads:** Keep `ENABLE_*` toggled accurately and refresh `IG_ACCESS_TOKEN` every ~45–50 days before its 60-day expiry.
- **Respect Content Rights:** Only clip videos you own, have permission/license to repurpose, or that fall clearly within transformative fair-use guidelines.

---

## CLI Reference

| Command | Purpose |
| :--- | :--- |
| `python run_pipeline.py --url "<URL>" --max-clips 6 --interval-hours 4` | Full end-to-end ingest -> transcribe -> direct -> render -> Supabase enqueue |
| `python run_pipeline.py --file "video.mp4" --stop-after director` | Local video test through Gemini manifest generation |
| `python run_pipeline.py --file "video.mp4" --stop-after render` | Render vertical MP4s locally without uploading |
| `python run_pipeline.py --dry-run` | Validate config and preview sample manifest schedule |
| `python -m publisher.scheduler_worker --dry-run` | Validate GitHub Actions publisher credentials without posting |
| `python scripts/check_setup.py` | Full workspace, schema, `.env`, Supabase, and Pixabay diagnostic |
| `python scripts/queue_status.py [--retry-failed] [--purge-old N] [--json]` | Live IST queue inspection and maintenance |
| `python scripts/refresh_ig_token.py [--show-token]` | Refresh 60-day Instagram Login API token |
| `python scripts/auth_youtube.py` | One-time local YouTube OAuth2 refresh token setup |
| `python scripts/prepare_assets.py [--overwrite]` | Generate starter SFX/BGM WAV files and detect bold fonts |
| `python scripts/init_supabase_storage.py` | Ensure `clips` public bucket and `clips_queue` schema exist |

---

## Project Layout

```text
.
├── .github/workflows/autopost.yml   # GitHub Actions 2-hour publishing cron
├── assets/
│   ├── bgm/                         # Mood BGM tracks (gitignored media)
│   ├── sfx/                         # Contextual SFX cues (gitignored media)
│   └── fonts/                       # Custom bold ASS fonts
├── core/
│   ├── config.py                    # Settings loader & pathlib.Path registry
│   ├── models.py                    # Strict Pydantic v2 ClipManifest contracts
│   ├── ingest.py                    # yt-dlp / local MP4 ingest + 16kHz WAV extraction
│   ├── transcribe.py                # faster-whisper GPU/CPU + transcript.json cache
│   ├── director.py                  # Chunked Gemini viral director + word snapping
│   ├── broll_fetcher.py             # Pixabay-first (+ optional Pexels) 9:16 B-roll cache
│   ├── reframer.py                  # MediaPipe (+ Haar fallback) EMA 9:16 crop tracking
│   ├── audio_mixer.py               # FFmpeg sidechaincompress ducking + SFX + loudnorm
│   ├── captions.py                  # Active-word karaoke .ass + 3s hook banner + watermark
│   └── renderer.py                  # h264_nvenc / libx264 composite 1080x1920 renderer
├── notebooks/
│   ├── kaggle_runner.ipynb          # 1-click Kaggle T4 x2 GPU runner
│   └── colab_runner.ipynb           # Backup Google Colab T4 GPU runner
├── publisher/
│   ├── supabase_bridge.py           # Supabase Storage/PostgREST bridge & auto-cleanup
│   ├── instagram_uploader.py        # Instagram Login Graph API v22.0 Reels uploader
│   ├── youtube_uploader.py          # YouTube Data API v3 Shorts uploader
│   ├── facebook_uploader.py         # Facebook Page Reels Graph API v22.0 uploader
│   └── scheduler_worker.py          # 24/7 cron worker (daily caps, retries, cleanup)
├── schemas/
│   └── clip_manifest.example.json   # Example validated manifest
├── scripts/
│   ├── auth_youtube.py              # One-time YouTube OAuth2 refresh helper
│   ├── check_setup.py               # Diagnostic health check CLI
│   ├── init_supabase_storage.py     # Bucket & schema verifier
│   ├── prepare_assets.py            # Starter SFX/BGM generator
│   ├── queue_status.py              # Live IST queue inspection/maintenance CLI
│   ├── refresh_ig_token.py          # Instagram 60-day token refresher
│   └── test_phase{2,3,4,5}.py       # Phase verification suites
├── supabase/schema.sql              # Idempotent PostgreSQL schema & migrations
├── requirements.txt                 # Full GPU worker dependencies
├── requirements-publisher.txt       # Ultra-lightweight cron publisher dependencies
└── run_pipeline.py                  # Main CLI entrypoint
```
