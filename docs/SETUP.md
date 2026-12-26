# ClipForge-OS — Complete Deployment & Fork Setup Guide

This guide walks a first-time user through deploying **ClipForge-OS** from scratch on a **$0/month** free-tier stack — with zero local GPU required, zero hardcoded secrets, and full automation across **YouTube Shorts**, **Instagram Reels**, and **Facebook Page Reels**.

> **Jump ahead:** [Prerequisites](#1-architecture--prerequisites-overview) · [Fork & Local Setup](#2-fork-enable-actions--local-setup) · [Supabase](#3-supabase-database--storage-setup) · [Telegram Bot](#4-telegram-bot-command-center-botfather) · [Gmail Alerts](#5-email-alerting-gmail-app-password) · [AI & B-Roll Keys](#6-ai--b-roll-keys-gemini-pixabay--pexels) · [Kaggle GPU](#7-kaggle-private-secrets-dataset--headless-gpu-kernel) · [YouTube OAuth](#8-youtube-data-api-v3-oauth-setup) · [Meta IG/FB](#9-meta-setup-instagram-reels--facebook-page-reels) · [GitHub Secrets & IST Schedule](#10-github-actions-secrets--ist-peak-reach-schedule) · [Verification](#11-end-to-end-verification--daily-operations) · [Real-World Deployment Notes](#real-world-deployment-notes)

---

## 1. Architecture & Prerequisites Overview

### How the Pieces Work Together
Rather than running an expensive 24/7 GPU server, ClipForge-OS splits work into three lightweight free-tier layers:

1. **Control & Trigger Layer (`Telegram` + `GitHub Actions`):**
   You send a YouTube link to your private Telegram bot. Every scheduled tick in `.github/workflows/autopost.yml` wakes up an Ubuntu runner for under a minute, polls Telegram (`core/notifier.py`) for new links, publishes due clips (`publisher/scheduler_worker.py`), and checks remaining queue runway (`scripts/autonomous_controller.py`).
2. **Storage & Queue Bridge (`Supabase`):**
   PostgreSQL coordinates state across three tables: `source_videos` (strict FIFO long-form video queue with `used_ranges` exhaustion memory), `clips_queue` (per-platform `PENDING` / `SKIPPED` / `PUBLISHED` / `FAILED` delivery tracking), and `system_state` (`kaggle_run_lock`, Telegram polling offset, and alert cooldown timestamps). Rendered MP4s sit temporarily in the public `clips` bucket and are auto-deleted once every enabled platform finishes publishing.
3. **Headless Compute Layer (`Kaggle Dual-T4 GPU`):**
   Whenever pending clips fall to `<= LOW_QUEUE_THRESHOLD` (default `2`) and a `QUEUED` or `ACTIVE` source video exists, `scripts/autonomous_controller.py` triggers `kaggle kernels push -p kaggle_kernel`. The Kaggle notebook clones your repo, reads runtime keys from your **private** Kaggle dataset (`clipforge-secrets`), transcribes with `faster-whisper`, picks non-overlapping arcs with Gemini, renders vertical `1080×1920` MP4s (`<=44 MB` target via `h264_nvenc` or `libx264` fallback), uploads them to Supabase, records `used_ranges`, sends an alert, and releases the run lock.

### Free Accounts Needed Upfront
- **GitHub account** (to fork the repo and run Actions cron workflows)
- **Supabase account** (free PostgreSQL + 1 GB object storage, 50 MB/file cap)
- **Kaggle account** (phone-verified to unlock free GPU T4 × 2 + Internet)
- **Google account** (for Gemini AI Studio, YouTube Data API v3, and optional Gmail SMTP alerts)
- **Pixabay account** (free Video API key for primary HD B-roll)
- **Telegram account** (optional but recommended for `/add`, `/status`, and instant alerts)
- **Meta Developer account + Facebook Page + Instagram Professional account** (required only if publishing to IG/FB Reels)

---

## 2. Fork, Enable Actions & Local Setup

### 2.1 Fork the Repository & Enable GitHub Actions
1. Click **Fork** at the top right of the repository to create `https://github.com/<your-github-username>/clipforge-os`.
2. **CRITICAL:** Open your fork's **Actions** tab. On GitHub forks, scheduled workflows stay **disabled by default**. Click **"I understand my workflows, go ahead and enable them"** — otherwise `.github/workflows/autopost.yml` will never run automatically.

### 2.2 Clone Locally & Install Lightweight Tools
You only need Python locally to verify setup, initialize Supabase storage, monitor the queue, and run the one-time YouTube OAuth helper.

- **Python version:** Python `3.10` or `3.11` (GitHub Actions runs `3.11`).

```bash
git clone https://github.com/<your-github-username>/clipforge-os.git
cd clipforge-os

# Create & activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install lightweight publisher/CLI dependencies (<20s; no PyTorch/Whisper/OpenCV)
python -m pip install --upgrade pip
pip install -r requirements-publisher.txt

# Copy template config (strictly gitignored)
cp .env.example .env
```

> **Local FFmpeg (optional):** You do **not** need FFmpeg or a GPU on your laptop for cloud execution. Install FFmpeg locally only if you plan to run `python run_pipeline.py --stop-after render` or generate/convert local test videos. For full local GPU/ML rendering, install `requirements.txt` instead.

---

## 3. Supabase Database & Storage Setup

Supabase acts as the single source of truth shared between Kaggle (producer) and GitHub Actions (consumer).

1. Go to [supabase.com](https://supabase.com/) and click **New Project** (Free tier). Choose a strong database password and a nearby region.
2. Once provisioned, open **Project Settings → API** and copy:
   - **Project URL** → `https://<project-ref>.supabase.co` (`SUPABASE_URL`)
   - **`service_role` secret key** → `SUPABASE_SERVICE_KEY`
   > **Why `service_role` and NOT `anon`?** All three tables enable Row-Level Security (`ENABLE ROW LEVEL SECURITY`) with no public policies, locking anonymous browser traffic out completely. Only `service_role` bypasses RLS for server-side workers. Never expose `SUPABASE_SERVICE_KEY` in client code, public issues, or committed files.
3. Open **SQL Editor → New Query** and run these two files **in exact order** (both are idempotent and safe to re-run):
   1. Paste and run [`supabase/schema.sql`](../supabase/schema.sql) — creates `public.clips_queue`, CHECK constraints (`virality_score` 1–100, `duration_sec` 25–115, status enums), scheduling/storage indexes, RLS, and the public `clips` bucket.
   2. Paste and run [`supabase/schema_v2_autonomous.sql`](../supabase/schema_v2_autonomous.sql) — creates `public.source_videos` (strict FIFO queue with `used_ranges JSONB`) and `public.system_state` (locks, polling offsets, alert cooldowns).
4. Add `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, and `SUPABASE_BUCKET=clips` to your local `.env`, then run:
   ```bash
   python scripts/init_supabase_storage.py
   ```
   > **Important:** `scripts/init_supabase_storage.py` checks/creates the public `clips` storage bucket (`public=True` is required so Meta's Graph API servers can fetch MP4 URLs) and verifies `public.clips_queue` has `yt_status`, `ig_status`, and `fb_status`. It does **not** verify `source_videos` or `system_state` — open **Table Editor** in Supabase to visually confirm both tables exist.

---

## 4. Telegram Bot Command Center (`@BotFather`)

ClipForge-OS needs **no webhook server**. Instead, `core/notifier.py` polls Telegram's `getUpdates` endpoint during each live GitHub Actions run and saves the latest processed `update_id` in `public.system_state` (`last_telegram_update_id`).

1. Open Telegram, search for **`@BotFather`**, and send `/newbot`.
2. Choose a display name and a unique username ending in `bot`.
3. Copy the returned token (`<digits>:<token>`) → `TELEGRAM_BOT_TOKEN`.
4. **Required:** Open your brand-new bot's chat and send any message (e.g., `hi`). Telegram's `getUpdates` returns an empty list until at least one message exists in the chat.
5. Retrieve your numeric `TELEGRAM_CHAT_ID` by opening this URL in your browser (replace `<YOUR_BOT_TOKEN>` locally — do not share this URL):
   ```text
   https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates
   ```
   Find `"chat":{"id": <YOUR_NUMERIC_CHAT_ID>}` and save that number as `TELEGRAM_CHAT_ID`.
   > Security: `core/notifier.py` strictly ignores every incoming message whose `chat.id` does not match `TELEGRAM_CHAT_ID`.

### Supported Commands
| Input sent to bot | What happens on the next LIVE Actions run |
| :--- | :--- |
| `/add <youtube_url>` | Validates YouTube URL (`watch`, `shorts`, `live`, `youtu.be`), inserts into `source_videos` as `QUEUED` (strict FIFO — never interrupts an `ACTIVE` video), skips duplicates, replies with queue position `#N`. |
| *Bare YouTube URL* | Behaves identically to `/add <youtube_url>`. |
| `/status` | Replies with pending clip count, estimated runway hours, currently `ACTIVE` video (+ `total_clips_generated`), and `QUEUED` video count. |

*(Note: `/start` is not a handled command and produces no reply.)*

---

## 5. Email Alerting (Gmail App Password)

Optional backup alert channel using `smtp.gmail.com:465` (SSL) for run completions, exhausted videos, low-queue warnings (6-hour cooldown), and publisher failures.

1. Open your Google Account → **Security**.
2. Turn **ON** **2-Step Verification** (required — App Passwords are hidden without it).
3. Search **"App passwords"**, create one named `ClipForge-OS`, and copy the generated 16-character password (remove spaces if desired).
   > Normal Gmail account passwords are always rejected by Google SMTP.
4. Set:
   - `ALERT_EMAIL_FROM=<your-sender@gmail.com>`
   - `ALERT_EMAIL_APP_PASSWORD=<16-char-app-password>`
   - `ALERT_EMAIL_TO=<your-recipient@gmail.com>` (can match sender)

---

## 6. AI & B-Roll Keys (Gemini, Pixabay / Pexels)

1. **Google Gemini API (`GEMINI_API_KEY` — Required for GPU worker):**
   - Visit Google AI Studio (`aistudio.google.com`) → **Get API key** → create a free-tier key.
   - Default model in `core/config.py`: `gemini-3.5-flash-lite` (overridable via `GEMINI_MODEL`).
   - Used by `core/director.py` to find complete Hindi/Hinglish/English viral arcs, write ≤8-word hook titles, plan literal English B-roll keywords, and respect `used_ranges`.
2. **Pixabay Video API (`PIXABAY_API_KEY` — Required unless Pexels is supplied):**
   - Sign up at `pixabay.com`, visit the API docs page, and copy your free API key.
   - `core/broll_fetcher.py` uses Pixabay as the primary HD B-roll source and caches prepped vertical MP4s under `work/cache/broll/`.
3. **Pexels Video API (`PEXELS_API_KEY` — Optional):**
   - Leave blank to rely cleanly on Pixabay, or add a free key from `pexels.com/api/` as a secondary fallback.

---

## 7. Kaggle Private Secrets Dataset & Headless GPU Kernel

Because headless `kaggle kernels push` runs do **not** attach Kaggle UI "Add-ons → Secrets", ClipForge-OS loads runtime variables from a **private Kaggle Dataset**.

### 7.1 Get Your Kaggle API Credentials
1. Log in to [kaggle.com](https://www.kaggle.com/) and verify your phone number (required to enable GPU & Internet on notebooks).
2. Open **Settings → API → Create New Token**. This downloads `kaggle.json` containing `"username"` and `"key"` (never commit `kaggle.json`!).
3. Save those as `KAGGLE_USERNAME` and `KAGGLE_KEY` in GitHub Secrets.

### 7.2 Create the Private Dataset (Exact Name Required!)
> **CRITICAL:** In `kaggle_kernel/clipforge_kaggle.ipynb` Cell 3, the loader looks at the exact hardcoded path:
> `Path("/kaggle/input/clipforge-secrets")`
> Name your private dataset **`clipforge-secrets`** (so Kaggle mounts it at `/kaggle/input/clipforge-secrets/`). Naming it anything else will silently miss your secrets file and cause `--auto-source` to fail.

1. Create a local file named `clipforge_env.txt` (**strictly gitignored** — keep it outside the repo or ensure it is never staged) using clean `KEY=VALUE` lines (no extra spaces around keys, no trailing quotes needed):
   ```env
   GEMINI_API_KEY=<YOUR_GEMINI_API_KEY>
   PIXABAY_API_KEY=<YOUR_PIXABAY_API_KEY>
   PEXELS_API_KEY=
   SUPABASE_URL=https://<project-ref>.supabase.co
   SUPABASE_SERVICE_KEY=<YOUR_SUPABASE_SERVICE_ROLE_KEY>
   SUPABASE_BUCKET=clips
   ENABLE_INSTAGRAM=true
   ENABLE_YOUTUBE=false
   ENABLE_FACEBOOK=false
   DEFAULT_POST_INTERVAL_HOURS=4
   POST_INTERVAL_HOURS=2
   MAX_DAILY_POSTS_PER_PLATFORM=6
   MAX_CLIP_SIZE_MB=44
   ALLOW_SYNTHETIC_BGM=false
   CHANNEL_BRAND_NAME=<YOUR_BRAND_NAME>
   CHANNEL_WATERMARK_TEXT=@<YOUR_HANDLE>
   TELEGRAM_BOT_TOKEN=<OPTIONAL_TELEGRAM_BOT_TOKEN>
   TELEGRAM_CHAT_ID=<OPTIONAL_TELEGRAM_CHAT_ID>
   ALERT_EMAIL_FROM=<OPTIONAL_GMAIL_ADDRESS>
   ALERT_EMAIL_APP_PASSWORD=<OPTIONAL_16_CHAR_APP_PASSWORD>
   ALERT_EMAIL_TO=<OPTIONAL_RECIPIENT_EMAIL>
   ```
   *(Cell 3 parses `KEY=VALUE`, skips blank/comment lines, strips optional surrounding quotes and `export `, and prints **only loaded key names** — never values.)*
2. On Kaggle, go to **Datasets → New Dataset**, upload `clipforge_env.txt`, set the title/slug to **`clipforge-secrets`**, and set **Visibility: Private**.

### 7.3 Create & Point Your Own Fork Kernel
1. On Kaggle, create a new notebook (set **Accelerator: GPU T4 × 2**, **Internet: On**, **Visibility: Private**) and note its URL slug: `https://www.kaggle.com/code/<kaggle-username>/<kernel-slug>`.
2. In your fork, update **`kaggle_kernel/kernel-metadata.json`**:
   - `"id": "<kaggle-username>/<kernel-slug>"`
   - `"title": "<kernel-slug>"`
   - `"is_private": "true"`
   - `"enable_gpu": "true"`
   - `"enable_internet": "true"`
   - `"dataset_sources": ["<kaggle-username>/clipforge-secrets"]`
3. In your fork, update `REPO_URL` in Cell 1 of **`kaggle_kernel/clipforge_kaggle.ipynb`** (and keep `notebooks/clipforge_kaggle.ipynb` synced if you use both) to:
   ```python
   REPO_URL = "https://github.com/<your-github-username>/clipforge-os.git"
   ```
   Otherwise Kaggle will clone the upstream repository instead of your fork's customizations.
4. Set GitHub Secret **`KAGGLE_KERNEL_ID=<kaggle-username>/<kernel-slug>`**. *(Mandatory on forks — leaving it unset falls back to the repository's default kernel ID.)*
5. **Backup Interactive Runner:** You can also upload `notebooks/kaggle_runner.ipynb` or `notebooks/colab_runner.ipynb` for manual 1-click GPU runs (those use Kaggle `UserSecretsClient` / Colab `userdata`).

### 7.4 Optional: YouTube `cookies.txt` for Datacenter Bot Checks
Kaggle cloud IPs are occasionally challenged by YouTube (`Sign in to confirm you're not a bot`). `core/ingest.py` already retries fallback player clients (`tv,web_embedded` → `android,ios`) and copies read-only cookies to a temp file before calling `yt-dlp`. If needed:
1. Export YouTube cookies in Netscape format from a logged-in browser (use a throwaway/dedicated account if desired).
2. Upload `cookies.txt` as a separate **Private** Kaggle dataset (e.g., `yt-cookies`) and attach it in `dataset_sources`.
3. Set `YT_COOKIES_PATH=/kaggle/input/yt-cookies/cookies.txt` (or `COOKIES_PATH` in Cell 1). Never commit `cookies.txt`!

---

## 8. YouTube Data API v3 OAuth Setup

Only required if `ENABLE_YOUTUBE=true`.

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create a new project.
2. Go to **APIs & Services → Library**, search **YouTube Data API v3**, and click **Enable**.
3. Go to **APIs & Services → OAuth consent screen**:
   - Choose **External**, fill in app name and support email, and add scope `https://www.googleapis.com/auth/youtube.upload`.
   - Under **Test users**, add the Google account owning your target YouTube channel.
   > **7-Day Token Expiry Warning:** While your OAuth app remains in **Testing** mode, Google automatically expires `YT_REFRESH_TOKEN` every **7 days**. Either re-run `scripts/auth_youtube.py` weekly or submit/publish the consent screen to Production (unverified personal use avoids forced 7-day rotation; verify Google's current requirements for your account).
4. Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Application type: **Desktop app**.
   - Download the JSON file and save it in your local repo root as **`client_secret.json`** (strictly gitignored).
5. Run the one-time local helper:
   ```bash
   python scripts/auth_youtube.py
   ```
   Complete consent in the opened browser tab (if Google shows no refresh token, revoke previous access in Google Account permissions and re-run). Copy the printed values into GitHub Secrets:
   - `YT_CLIENT_ID`
   - `YT_CLIENT_SECRET`
   - `YT_REFRESH_TOKEN`
6. **Daily Quota Awareness:** A standard free Google Cloud project gets **10,000 units/day**; each `videos.insert` upload costs ~1,600 units (**~6 Shorts/day** max), which aligns cleanly with `MAX_DAILY_POSTS_PER_PLATFORM=6`.

---

## 9. Meta Setup (Instagram Reels + Facebook Page Reels)

Only required if `ENABLE_INSTAGRAM=true` and/or `ENABLE_FACEBOOK=true`.

### 9.1 Account Linking
1. Switch your Instagram account to a **Professional** account (**Creator** or **Business**).
2. Create or select a **Facebook Page** you manage and **link the Instagram Professional account** to that Facebook Page in Page Settings.

### 9.2 Meta Developer App & Required Permissions
1. Go to [developers.facebook.com](https://developers.facebook.com/) → **My Apps → Create App** (select **Business** / Instagram content publishing use case).
2. Generate an **`EAA...` access token** (recommended: a **System User** token in Meta Business Suite / Business Settings with your Page & IG account assigned so it does not expire every 60 days; alternatively exchange a short-lived Graph API Explorer token into a long-lived 60-day token).
3. Ensure **all 5 permissions** are granted on the token:
   - `instagram_basic` *(read IG Business/Creator account ID)*
   - `instagram_content_publish` *(create & publish Reels via `graph.facebook.com/v21.0`)*
   - `pages_show_list` *(enumerate linked Facebook Pages)*
   - `pages_read_engagement` *(read Page metadata & status)*
   - `pages_manage_posts` *(publish Facebook Page Reels via `graph.facebook.com/v22.0`)*

### 9.3 Retrieve Numeric IDs & Paste Raw Token
- **Facebook Page ID (`FB_PAGE_ID`):** Find the numeric ID under Page Settings / About (or `GET https://graph.facebook.com/v22.0/me/accounts?access_token=<TOKEN>`).
- **Instagram User ID (`IG_USER_ID`):** Query `GET https://graph.facebook.com/v21.0/<FB_PAGE_ID>?fields=instagram_business_account&access_token=<TOKEN>` and copy `instagram_business_account.id`.
- Save **`IG_ACCESS_TOKEN`** and **`FB_PAGE_ACCESS_TOKEN`** as raw `EAA...` strings — no surrounding quotes, no spaces, no line breaks.
- **How our uploaders call Meta:**
  - `publisher/instagram_uploader.py` targets `https://graph.facebook.com/v21.0/{IG_USER_ID}/media`, polls `{creation_id}`, and calls `/media_publish`.
  - `publisher/facebook_uploader.py` targets `https://graph.facebook.com/v22.0/{FB_PAGE_ID}/video_reels` (3-phase `start` → `rupload` → `finish`).
  - Both automatically strip accidental quotes/newlines/whitespace and emit redacted `[AUTH_DIAG host=... token_len=... starts_with_EAA=... has_whitespace_or_quotes=...]` on `code 190` errors.
- **Token Refresh Warning:** `scripts/refresh_ig_token.py` calls `graph.instagram.com/refresh_access_token` and works **ONLY for legacy Instagram Login API (`IGAA...`) tokens** — do **not** run it against `EAA...` tokens (use a Meta System User token or `graph.facebook.com/v21.0/oauth/access_token`).

---

## 10. GitHub Actions Secrets & IST Peak-Reach Schedule

Open your fork → **Settings → Secrets and variables → Actions → New repository secret**.

### 10.1 Exact Repository Secrets Mapping (`.github/workflows/autopost.yml`)

| Secret Name | Required? | Default in Workflow | Used By |
| :--- | :---: | :---: | :--- |
| `SUPABASE_URL` | **Yes** | — | Publisher + Controller |
| `SUPABASE_SERVICE_KEY` | **Yes** | — | Publisher + Controller |
| `SUPABASE_BUCKET` | Optional | `clips` | Publisher + Controller |
| `ENABLE_INSTAGRAM` | Optional | `true` | Publisher + Controller |
| `ENABLE_YOUTUBE` | Optional | `false` | Publisher + Controller |
| `ENABLE_FACEBOOK` | Optional | `false` | Publisher + Controller |
| `IG_ACCESS_TOKEN` | **If IG=true** | — | Publisher (`v21.0`) |
| `IG_USER_ID` | **If IG=true** | — | Publisher (`v21.0`) |
| `YT_CLIENT_ID` | **If YT=true** | — | Publisher (Data API v3) |
| `YT_CLIENT_SECRET` | **If YT=true** | — | Publisher (Data API v3) |
| `YT_REFRESH_TOKEN` | **If YT=true** | — | Publisher (Data API v3) |
| `FB_PAGE_ID` | **If FB=true** | — | Publisher (`v22.0`) |
| `FB_PAGE_ACCESS_TOKEN` | **If FB=true** | — | Publisher (`v22.0`) |
| `DEFAULT_POST_INTERVAL_HOURS` | Optional | `4` | Publisher + Controller |
| `POST_INTERVAL_HOURS` | Optional | `2` | Publisher + Controller |
| `MAX_DAILY_POSTS_PER_PLATFORM` | Optional | `6` | Publisher (IST calendar day) |
| `PUBLISH_WINDOW_START_IST` | Optional | `12` | Publisher (window start hour) |
| `PUBLISH_WINDOW_END_IST` | Optional | `23` | Publisher (window end hour, inclusive) |
| `LOW_QUEUE_THRESHOLD` | Optional | `2` | Controller (triggers Kaggle) |
| `KAGGLE_USERNAME` | Optional* | — | Controller (auto-push & status) |
| `KAGGLE_KEY` | Optional* | — | Controller (auto-push & status) |
| `KAGGLE_KERNEL_ID` | **Req on forks*** | *(repo default)* | Controller (`<user>/<kernel-slug>`) |
| `TELEGRAM_BOT_TOKEN` | Optional | — | Controller + Failure Alerts |
| `TELEGRAM_CHAT_ID` | Optional | — | Controller + Failure Alerts |
| `ALERT_EMAIL_FROM` | Optional | — | Controller + Failure Alerts |
| `ALERT_EMAIL_APP_PASSWORD` | Optional | — | Controller + Failure Alerts |
| `ALERT_EMAIL_TO` | Optional | — | Controller + Failure Alerts |

*\*Required if you want automatic Kaggle GPU triggering when queue is low.*  
*(Note: `FORCE_PUBLISH_OUTSIDE_WINDOW` is a non-secret workflow env var automatically set to `'true'` on manual `workflow_dispatch` runs and `'false'` on cron runs; locally pass `--force-window` to `python -m publisher.scheduler_worker`.)*

> **Keep `ENABLE_*` Synchronized:** Set `ENABLE_INSTAGRAM`, `ENABLE_YOUTUBE`, and `ENABLE_FACEBOOK` identically in **both** Kaggle `clipforge_env.txt` and GitHub Secrets so newly enqueued clips immediately get the right `PENDING`/`SKIPPED` flags. *(Enabling a platform later in GitHub Secrets does automatically promote `SKIPPED` flags on clips that still have at least one `PENDING` column.)*

### 10.2 Cron Schedule (UTC → IST = UTC + 5:30)
| Cron Expression (UTC) | IST Time | What Runs |
| :--- | :--- | :--- |
| `30 5 * * *` | **11:00 AM IST** | **Pre-Warm Run:** Skips `publish_due_clips`; runs `scripts/autonomous_controller.py` only to ingest morning Telegram `/add` links and pre-trigger Kaggle GPU if queue is low. |
| `30 6,8,10,12,14,16 * * *` | **12, 2, 4, 6, 8, 10 PM IST** | **Peak Publish Slots (6/day):** Runs `publisher/scheduler_worker.py` (capped per IST calendar day, resetting at `00:00 IST`) followed by `scripts/autonomous_controller.py`. |

- **Manual `workflow_dispatch` Inputs:**
  - `dry_run` (`boolean`, default `false`): Validates credentials without publishing, polling Telegram, pushing Kaggle, or sending alerts.
  - `max_per_run` (`string`, default `"1"`): Maximum **eligible** due clips to attempt in this run.
  - Manual runs automatically set `FORCE_PUBLISH_OUTSIDE_WINDOW='true'`, bypassing the `12:00–23:59 IST` guard anytime.

---

## 11. End-to-End Verification & Daily Operations

### 11.1 Local Sanity Check
```bash
python scripts/init_supabase_storage.py
python scripts/check_setup.py
python scripts/prepare_assets.py   # Optional: generates missing starter WAV slots (pop/riser/podcast_default)
```
Confirm `check_setup.py` reports **0 FAIL** (warnings for disabled platforms are expected).

### 11.2 First GitHub Actions Dry-Run
1. Open your fork's **Actions → ClipForge-OS AutoPost → Run workflow**.
2. Set `dry_run: true`, `max_per_run: 1`, and click **Run workflow**.
3. Open the completed run → expand **Publish due clips** and verify:
   - `Mode              : DRY-RUN`
   - `Publish Window    : 12:00-23:59 IST (BYPASSED)`
   - `Daily Cap/Platform: 6 (IST calendar day)`
   - `[PASS] All credentials present for enabled platforms.`

### 11.3 First Live Run & Day-to-Day Maintenance
1. Send `/add <youtube_url>` to your Telegram bot.
2. Run **ClipForge-OS AutoPost** with `dry_run: false` (or wait for the next scheduled IST tick). This ingests the Telegram link into `source_videos`, triggers Kaggle if pending clips `<= LOW_QUEUE_THRESHOLD`, and publishes any due clips.
3. Monitor and maintain from your laptop anytime:
   ```bash
   # View queue scheduled times in IST (add --limit N or --json)
   python scripts/queue_status.py
   python scripts/queue_status.py --limit 15 --json

   # Reset FAILED platforms back to PENDING (retry_count=0)
   python scripts/queue_status.py --retry-failed

   # Delete completed rows older than 14 days
   python scripts/queue_status.py --purge-old 14

   # Run offline verification suites
   python scripts/test_phase2.py
   python scripts/test_phase5.py
   python scripts/test_v2_autonomous.py
   ```

---

## Reliable Exact-Time Scheduling with cron-job.org ($0 Alternative to GitHub Cron)

### Why This Helps
GitHub's built-in free `schedule:` cron can delay execution by 15–45+ minutes or silently drop ticks at `:00` and `:30` UTC — especially right after pushing fresh cron edits. Using a free external scheduler like **[cron-job.org](https://cron-job.org/)** to trigger `.github/workflows/autopost.yml` via GitHub's `workflow_dispatch` REST API gives you exact `Asia/Kolkata` (IST) firing times with HTTP delivery logs.

### Step 1: Create a Repo-Scoped Fine-Grained GitHub Token
1. Go to GitHub **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Give it a clear name (e.g., `clipforge-cron-trigger`) and pick an expiration date (note the expiry date in your calendar so you renew it before runs stop).
3. Under **Repository access**, select **Only select repositories** → pick `<owner>/<repo>`.
4. Under **Repository permissions**:
   - **`Actions`**: **`Read and write`**
   - Leave every other permission at **`No access`**.
5. Click **Generate token** and copy it safely into your password manager / `cron-job.org` header. Never commit, log, or share this token.

### Step 2: Configure Two Jobs in `cron-job.org` (`Asia/Kolkata`)
For **both** jobs, use:
- **HTTP Method:** `POST`
- **URL:**
  ```text
  https://api.github.com/repos/<owner>/<repo>/actions/workflows/autopost.yml/dispatches
  ```
- **Timezone:** `Asia/Kolkata` (IST)
- **Required Headers (4 headers):**

  | Header Name | Value |
  | :--- | :--- |
  | `Accept` | `application/vnd.github+json` |
  | `Authorization` | `Bearer <YOUR_GITHUB_TOKEN>` |
  | `X-GitHub-Api-Version` | `2022-11-28` |
  | `Content-Type` | `application/json` |

Create these two jobs:

1. **Job 1 — Peak Publish Slots** (`12, 14, 16, 18, 20, 22` at minute `0`, every day in `Asia/Kolkata`):
   - **Request Body (JSON):**
     ```json
     {"ref": "main", "inputs": {"dry_run": false, "max_per_run": "1", "prewarm_only": false}}
     ```
2. **Job 2 — Pre-Warm Only** (`11` at minute `0`, every day in `Asia/Kolkata`):
   - **Request Body (JSON):**
     ```json
     {"ref": "main", "inputs": {"dry_run": false, "max_per_run": "1", "prewarm_only": true}}
     ```

### Step 3: What to Expect & Troubleshooting
- **`HTTP 204 No Content` means SUCCESS** (GitHub does not return `200 OK` for dispatches).
- Dispatched runs appear in GitHub Actions as manually triggered by the token owner (instead of `Scheduled`) — that is expected.
- **Pre-warm runs (`prewarm_only: true`)** show **Publish due clips** as *skipped* and **Run autonomous controller** as *passed*.
- **Common HTTP errors:**
  - **`401 Unauthorized`**: Bad/expired token, wrong prefix, or missing space after `Bearer`.
  - **`403 Forbidden`**: Token is missing repository permission **`Actions: Read and write`** or isn't scoped to `<owner>/<repo>`.
  - **`404 Not Found`**: Wrong `<owner>/<repo>`, workflow filename (`autopost.yml`), branch (`main`), or repo visibility/token scope mismatch.
  - **`422 Unprocessable Entity`**: The updated `.github/workflows/autopost.yml` with `prewarm_only` is not yet pushed to `main`, or GitHub rejected a JSON input type (if boolean values are rejected, retry with quoted `"true"` / `"false"` strings).
- **Avoid Duplicate Runs:** Once **both** `cron-job.org` jobs return `HTTP 204` and produce green Actions runs, comment out or remove the `on.schedule:` block in `.github/workflows/autopost.yml` so GitHub Cron and `cron-job.org` do not both fire in the same hour slot.

---

## Real-World Deployment Notes

> [!NOTE]
> **Quick Reference — Real Issues Hit in Production & How Each Resolves**
>
> | Symptom / Issue | Root Cause & Exact Fix |
> | :--- | :--- |
> | **Meta `code 190` / `Invalid OAuth access token`** | Mixing legacy `IGAA...` endpoints (`graph.instagram.com`) with `EAA...` tokens, pasting quotes/whitespace, or missing `pages_manage_posts` / `instagram_basic`. Check `[AUTH_DIAG]` in logs, paste raw `EAA...` token, and use `scripts/refresh_ig_token.py` **only** for `IGAA...`. |
> | **Head-of-line queue block (IG/FB stalled)** | Clip #1 stayed `PENDING` solely on a capped platform (e.g., YouTube), blocking Clip #2. Fixed in `publisher/scheduler_worker.py` via FIFO lookahead (`max(25, max_per_run * 5)`) without consuming `MAX_PER_RUN`. |
> | **Rolling 24h cap stalls / dead-hour posts** | A late cron tick yesterday blocked today's slot. Switched to `Asia/Kolkata` IST calendar-day counts (reset `00:00 IST`, default `6`) with `12–10 PM IST` peak slots & `11 AM IST` pre-warm. |
> | **GitHub free cron delayed or silently dropped** | `:00` / `:30` UTC slots can slip 15–45+ min or drop, and newly pushed cron edits may skip the nearest tick. Wait, shift to off-minute crons (e.g., `:07` / `:37`), or trigger `workflow_dispatch` via free `cron-job.org` using a fine-grained PAT scoped to `Actions: Write`. |
> | **Green run (`~20–40s`) with zero uploads** | Normal when `DRY-RUN`, cap reached, outside window, or 0 due clips (real uploads take `~1–2+ min`). Expand **Publish due clips** logs and refresh the Actions list rather than relying on the cached banner. |
> | **Telegram `/start` gets no reply** | Serverless polling: `autonomous_controller.py` calls `getUpdates` only during **LIVE** Actions runs and responds to `/add <url>`, bare YouTube URLs, and `/status` (not `/start`). |
> | **Kaggle secret missing / wrong repo cloned** | Dataset **must** be named `clipforge-secrets` (hardcoded in `clipforge_kaggle.ipynb` Cell 3). Forks must override `KAGGLE_KERNEL_ID`, `REPO_URL`, and manually enable Actions. |
> | **YouTube 7-day expiry / Kaggle bot checks** | OAuth consent in **Testing** mode rotates refresh tokens every 7 days → publish app or re-run `scripts/auth_youtube.py`. For datacenter bot checks, attach `cookies.txt` via `YT_COOKIES_PATH`. |
> | **`***` masked digits in logs / kept `.mp4`** | Single-digit secrets (e.g., `6`) mask matching digits everywhere in GitHub Actions logs (harmless). `[KEEP] Storage retained` is intentional until zero `PENDING` platforms remain on that row. |

---

<div align="center">
<sub>Back to <a href="../README.md">README.md</a> · Always keep API keys, tokens, cookies, and <code>clipforge_env.txt</code> out of Git.</sub>
</div>
