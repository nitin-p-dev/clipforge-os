<div align="center">

<img src="assets/banner.svg" alt="ClipForge-OS — Autonomous $0/Month AI Short-Form Video Factory" width="100%"/>

<br/>

<p>
  <strong>Turn any 5-minute to 3-hour YouTube video, Twitch VOD, or local MP4 into scheduled, monetization-safe 1080×1920 vertical Shorts &amp; Reels — completely hands-free, with zero local GPU load and $0/month infrastructure cost.</strong>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-0F172A?style=for-the-badge&amp;logo=python&amp;logoColor=F59E0B" alt="Python 3.10 | 3.11"/></a>
  <a href="https://www.kaggle.com/"><img src="https://img.shields.io/badge/Kaggle-T4%20%C3%97%202%20GPU-C2410C?style=for-the-badge&amp;logo=kaggle&amp;logoColor=FFFFFF" alt="Kaggle T4 x2 GPU"/></a>
  <a href="https://github.com/features/actions"><img src="https://img.shields.io/badge/GitHub%20Actions-11%20AM%20Pre--Warm%20%C2%B7%2012--10%20PM%20IST-065F46?style=for-the-badge&amp;logo=githubactions&amp;logoColor=6EE7B7" alt="GitHub Actions IST Peak Schedule"/></a>
  <a href="https://supabase.com/"><img src="https://img.shields.io/badge/Supabase-FIFO%20Queue-059669?style=for-the-badge&amp;logo=supabase&amp;logoColor=FFFFFF" alt="Supabase"/></a>
</p>
<p>
  <a href="https://ai.google.dev/"><img src="https://img.shields.io/badge/Gemini%20AI-Viral%20Director-B45309?style=for-the-badge&amp;logo=googlegemini&amp;logoColor=FDE68A" alt="Gemini AI"/></a>
  <a href="https://github.com/SYSTRAN/faster-whisper"><img src="https://img.shields.io/badge/faster--whisper-Word%20Timing-1E293B?style=for-the-badge&amp;logo=openai&amp;logoColor=34D399" alt="faster-whisper"/></a>
  <a href="https://ffmpeg.org/"><img src="https://img.shields.io/badge/FFmpeg-NVENC%20%2B%20Sidechain-EA580C?style=for-the-badge&amp;logo=ffmpeg&amp;logoColor=FFFFFF" alt="FFmpeg"/></a>
  <a href="https://developers.google.com/youtube/v3"><img src="https://img.shields.io/badge/YouTube-Shorts%20API-991B1B?style=for-the-badge&amp;logo=youtube&amp;logoColor=FFFFFF" alt="YouTube Shorts API"/></a>
  <a href="https://developers.facebook.com/docs/instagram-api/"><img src="https://img.shields.io/badge/Instagram-Reels%20API-9A3412?style=for-the-badge&amp;logo=instagram&amp;logoColor=FFFFFF" alt="Instagram Reels API"/></a>
  <a href="https://developers.facebook.com/docs/video-api/"><img src="https://img.shields.io/badge/Facebook-Reels%20API-1E3A5F?style=for-the-badge&amp;logo=facebook&amp;logoColor=F8FAFC" alt="Facebook Reels API"/></a>
  <img src="https://img.shields.io/badge/Infra%20Cost-%240%2FMonth-D97706?style=for-the-badge&amp;logoColor=FFFFFF" alt="Cost $0/Month"/>
</p>

<br/>

<img src="assets/metrics_3d.svg" alt="ClipForge-OS Key Metrics: $0/Month Infrastructure, 3 Platforms, T4x2 GPU Rendering, 24/7 Hands-Free Loop" width="100%"/>

<br/>

<p>
  <a href="#why-clipforge-os">Why</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#core-capabilities">Capabilities</a> &nbsp;·&nbsp;
  <a href="#0month-cloud-stack">Cloud Stack</a> &nbsp;·&nbsp;
  <a href="#secrets-checklist">Security &amp; Secrets</a> &nbsp;·&nbsp;
  <a href="#telegram-command-center">Telegram Bot</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a>
</p>

</div>

---

## Why ClipForge-OS?

<table>
<tr>
<td width="50%" valign="top">

### The Old Way
- **Paid SaaS subscriptions** (\$30–\$120/mo) for AI clipping + auto-schedulers.
- **Hot laptops &amp; slow CPU encodes** tying up your local machine for hours.
- **Reused-content demonetization risk** from raw center-cropped clips with no visual pacing.
- **Mid-sentence cuts &amp; duplicate moments** when re-clipping long podcasts or comedy specials.
- **Manual uploading &amp; full storage buckets** across YouTube, Instagram, and Facebook.

</td>
<td width="50%" valign="top">

### The ClipForge-OS Way
- **\$0/month free-tier orchestration** combining Kaggle Dual-T4 GPU, Supabase, and GitHub Actions.
- **Zero local GPU load** — send a YouTube link on Telegram and let the cloud factory render headlessly.
- **Monetization-safe transformative editing** — face-tracked 9:16 crop, literal Pixabay B-roll, karaoke `.ass` captions, SFX cues, hook banner, and `sidechaincompress` BGM ducking.
- **Silence-snapped arcs &amp; exhaustion memory** — `used_ranges` in PostgreSQL guarantees zero repeated clips.
- **Self-healing 24/7 distribution** — daily rate caps, retry tracking, stale-lock recovery, and automatic MP4 deletion post-publish.

</td>
</tr>
</table>

---

## Architecture

<div align="center">
  <img src="assets/architecture_3d.svg" alt="ClipForge-OS 3-Tier 3D Isometric Architecture" width="100%"/>
</div>

<br/>

<details open>
<summary><strong>Expand Colorful Technical Blueprint (Mermaid Data-Flow, Retry &amp; Cleanup Graph)</strong></summary>

<br/>

```mermaid
flowchart TB
    subgraph CONTROL["TIER 01  ·  CONTROL & TRIGGER PLANE"]
        direction LR
        TG["Telegram Bot<br/>/add &lt;url&gt; · /status<br/>(Chat-ID Locked)"]
        CRON["GitHub Actions Cron<br/>11 AM Pre-Warm · 12–10 PM IST<br/>(.github/workflows/autopost.yml)"]
        CTRL["Autonomous Controller<br/>scripts/autonomous_controller.py<br/>Low Queue ≤ 2 Check"]
        LOCK["Self-Healing Lock<br/>kaggle_run_lock (90m TTL)<br/>kaggle kernels status"]
    end

    subgraph COMPUTE["TIER 02  ·  KAGGLE DUAL-T4 GPU FACTORY"]
        direction LR
        SEC["Private Secrets Dataset<br/>clipforge_env.txt mount<br/>(Key Names Logged Only)"]
        ING["1. Ingest<br/>core/ingest.py<br/>yt-dlp + 16kHz PCM WAV"]
        WHI["2. Transcribe<br/>core/transcribe.py<br/>faster-whisper (PyAV Bypass)"]
        DIR["3. Viral Director<br/>core/director.py<br/>Gemini + Silence Snap +<br/>excluded_ranges Filter"]
        REN["4. Transform Render<br/>core/renderer.py<br/>MediaPipe · Pixabay · ASS<br/>Sidechain BGM · ≤44 MB"]
    end

    subgraph DATA["TIER 03  ·  SUPABASE BRIDGE & MULTI-PLATFORM DELIVERY"]
        direction LR
        SRC[("source_videos<br/>Strict FIFO Queue<br/>used_ranges JSONB")]
        QUE[("clips_queue<br/>PENDING · SKIPPED<br/>PUBLISHED · FAILED")]
        BKT[("Storage: clips<br/>Public Temp Bucket<br/>(≤48 MB / object)")]
        PUB["scheduler_worker.py<br/>Daily Cap · 3× Retry<br/>SKIPPED Promotion"]
        YT["YouTube Shorts<br/>Data API v3"]
        IG["Instagram Reels<br/>graph.facebook.com/v21.0"]
        FB["Facebook Reels<br/>graph.facebook.com/v22.0"]
        CLN["Auto-Cleanup<br/>Delete MP4 Only After<br/>0 PENDING Left"]
        ALT["Dual Alerting<br/>Telegram + Gmail SMTP SSL<br/>(6h Low-Queue Cooldown)"]
    end

    TG -->|"getUpdates (offset)"| CTRL
    CRON -->|"1. Publish due clips"| PUB
    CRON -->|"2. Run controller"| CTRL
    CTRL -->|"Enqueue FIFO"| SRC
    CTRL -->|"Pending ≤ threshold"| LOCK
    LOCK -->|"Terminal status? Clear & push"| SEC
    SEC -->|"--auto-source"| ING
    SRC -->|"ACTIVE / oldest QUEUED"| ING
    ING --> WHI --> DIR --> REN
    DIR -.->|"0 new clips → EXHAUSTED"| SRC
    REN -->|"Upload MP4"| BKT
    REN -->|"Stagger scheduled_at"| QUE
    REN -->|"Append used_ranges"| SRC

    QUE -->|"scheduled_at ≤ NOW()<br/>retry_count &lt; 3"| PUB
    BKT -->|"Public HTTPS URL"| PUB
    PUB -->|"Indep. dispatch"| YT
    PUB -->|"Indep. dispatch"| IG
    PUB -->|"Indep. dispatch"| FB
    YT & IG & FB -->|"Update status / retry"| QUE
    QUE -->|"All active done?"| CLN
    CLN -->|"DELETE object"| BKT
    CTRL -->|"No sources left / errors"| ALT
    CRON -->|"Publisher step failed"| ALT

    %% Explicit High-Contrast Styling (Light & Dark Mode Safe)
    style CONTROL fill:#1E293B,stroke:#F59E0B,stroke-width:2px,color:#FDE68A
    style COMPUTE fill:#1E293B,stroke:#F97316,stroke-width:2px,color:#FDBA74
    style DATA fill:#1E293B,stroke:#10B981,stroke-width:2px,color:#6EE7B7

    classDef amberNode fill:#451A03,stroke:#F59E0B,stroke-width:2px,color:#FEF3C7
    classDef coralNode fill:#431407,stroke:#F97316,stroke-width:2px,color:#FFEDD5
    classDef emeraldNode fill:#022C22,stroke:#10B981,stroke-width:2px,color:#D1FAE5
    classDef sageNode fill:#064E3B,stroke:#34D399,stroke-width:2px,color:#ECFDF5
    classDef alertNode fill:#7C2D12,stroke:#FBBF24,stroke-width:2px,color:#FEF3C7

    class TG,CRON,CTRL,LOCK amberNode
    class SEC,ING,WHI,DIR,REN coralNode
    class SRC,QUE,BKT sageNode
    class PUB,YT,IG,FB,CLN emeraldNode
    class ALT alertNode
```

</details>

---

## Core Capabilities

<table>
<tr>
<td width="50%" valign="top">

### Zero-Touch Autonomous Loop
- Runs **daily peak-reach slots** via GitHub Actions: **11:00 AM IST pre-warm** (`30 5 * * *`, Telegram intake + Kaggle pre-trigger only) plus **6 publish slots** at **12 PM, 2 PM, 4 PM, 6 PM, 8 PM, and 10 PM IST** (`30 6,8,10,12,14,16 * * *`).
- Polls Telegram for newly queued links, publishes due clips, checks queue runway, and triggers headless Kaggle GPU runs via `kaggle kernels push -p kaggle_kernel` when pending clips drop to `<= LOW_QUEUE_THRESHOLD` (default `2`).
- Processes long videos in **strict FIFO order** (`source_videos`) and persists `used_ranges` so no viral moment is ever clipped twice.

</td>
<td width="50%" valign="top">

### Dual-T4 GPU AI Editing
- **`yt-dlp` ingest** up to 1080p with writable temp cookies copy (read-only Kaggle mount safe) and multi-client bot-check fallback (`tv,web_embedded` → `android,ios`).
- **`faster-whisper`** word-level timestamps with PyAV bypass (`load_wav_as_float32()`), Linux CUDA 12 `LD_LIBRARY_PATH` preload (`RTLD_GLOBAL`), and CPU `int8` fallback.
- **Gemini Viral Director** (`gemini-3.5-flash-lite` default + fallback chain) tailored for Hindi / Hinglish / English comedy &amp; podcast arcs with silence-gap &amp; punctuation snapping (`-0.12s` pre-roll, `+6.0s` punchline grace, `+0.25s` tail buffer).

</td>
</tr>
<tr>
<td width="50%" valign="top">

### Self-Healing Kaggle Lock Recovery
- Prevents duplicate GPU triggers using `kaggle_run_lock` in `public.system_state` (90-minute stale timeout).
- Before skipping, `scripts/autonomous_controller.py` queries `kaggle kernels status`: if a prior run ended in `error`, `complete`, or `cancelAcknowledged`, it **automatically clears the lock** and dispatches the next run immediately.
- Keeps the lock intact if Kaggle reports `running` / `queued` or if the status check hits a transient error.

</td>
<td width="50%" valign="top">

### Multi-Platform Rate-Limit &amp; Retry Engine
- `publisher/scheduler_worker.py` dispatches independently to **YouTube Shorts**, **Instagram Reels**, and **Facebook Reels** — a single platform outage never blocks the others.
- Enforces `MAX_DAILY_POSTS_PER_PLATFORM` (default `6`/IST calendar day, resetting at `00:00 IST` to prevent cron-jitter stalls), scans past head-of-line capped clips, and retries up to `--max-retries 3` before marking `FAILED`.
- Automatically **promotes previously `SKIPPED` platforms** on still-active clips when you flip `ENABLE_FACEBOOK=true` or `ENABLE_INSTAGRAM=true` later.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### Auto Storage Cleanup &amp; 45 MB Cap
- `core/renderer.py` computes an **adaptive video bitrate** targeting `<= MAX_CLIP_SIZE_MB` (default `44` MB) with AAC `128k` stereo and runs a post-render `38` MB re-encode guard if any clip exceeds `45` MB — keeping uploads safely under Supabase's 50 MB free-tier object limit.
- `SupabaseBridge.cleanup_storage_if_complete()` deletes each MP4 from the `clips` bucket **only after zero `PENDING` platforms remain**, keeping the 1 GB free tier near 0 MB.

</td>
<td width="50%" valign="top">

### Dual Alerting &amp; Safe Auth Diagnostics
- Sends instant alerts via **Telegram Bot API** and **Gmail SMTP SSL** (`smtp.gmail.com:465`) for exhausted videos, triggered GPU runs, crashes, failed publisher steps, and low-queue warnings (throttled to **once per 6 hours**).
- On Meta `code 190` / `OAuthException`, logs safe metadata only (`[AUTH_DIAG host=... token_len=... starts_with_EAA=... has_whitespace_or_quotes=...]`) — never leaking tokens.

</td>
</tr>
</table>

---

## \$0/Month Cloud Stack

| Service | Exact Role in ClipForge-OS | Free-Tier Limit | Monthly Cost |
| :--- | :--- | :--- | :---: |
| **Kaggle Notebooks** | Headless **NVIDIA T4 × 2 GPU** runner (`faster-whisper`, `h264_nvenc` render) | ~30 hrs/week GPU quota | **\$0** |
| **Google Colab** | Optional backup T4 GPU runner (`notebooks/colab_runner.ipynb`) | Dynamic free T4 sessions | **\$0** |
| **Supabase** | PostgreSQL (`clips_queue`, `source_videos`, `system_state`) + temp `clips` bucket | 500 MB DB · 1 GB Storage · 50 MB/file | **\$0** |
| **GitHub Actions** | IST peak cron (11 AM pre-warm + 12–10 PM IST) installing `requirements-publisher.txt` in &lt;20s | 2,000 mins/mo (unlimited on public repos) | **\$0** |
| **Google Gemini API** | Chunked viral arc selection, hook titles, B-roll &amp; SFX planning | Free API tier (`gemini-3.5-flash-lite`) | **\$0** |
| **Pixabay Video API** | Primary HD stock B-roll source (optional Pexels fallback) | Free API key with generous rate limit | **\$0** |
| **Telegram Bot API** | Zero-server `/add` link intake, `/status` monitor, real-time alerts | Unlimited free bot messages | **\$0** |
| **Gmail SMTP SSL** | Backup email alert delivery (`smtp.gmail.com:465` App Password) | Personal Gmail sending quota | **\$0** |
| **Meta &amp; YouTube APIs** | Official Reels &amp; Shorts publishing endpoints | Free developer quotas | **\$0** |
| **Total** | **End-to-end autonomous AI clipping &amp; publishing factory** | — | **\$0 / month** |

---

## Secrets Checklist

ClipForge-OS is designed so a **public GitHub repository stays 100% leak-free**:

1. **GitHub Repository Secrets** power the CI/CD cron publisher (`publisher.scheduler_worker`) and autonomous controller (`scripts/autonomous_controller.py`) — nothing is ever hardcoded in code or workflows.
2. **Private Kaggle Dataset** (`<kaggle-username>/clipforge-secrets`) holds `clipforge_env.txt` (`KEY=VALUE` format) mounted at `/kaggle/input/clipforge-secrets/` for headless `kaggle kernels push` runs (with `UserSecretsClient` only as a secondary fallback). Cell 3 logs **only key names**, never values. *(Keep the exact dataset slug `clipforge-secrets` — see [docs/SETUP.md](docs/SETUP.md#7-kaggle-private-secrets-dataset--headless-gpu-kernel).)*
3. **Strict `.gitignore` Guardrails** exclude `.env`, `.env.*` (except `.env.example`), `clipforge_env.txt`, `cookies.txt`, `client_secret.json`, `token.json`, `work/`, and `output/`.

| Variable | Kaggle Private Dataset | GitHub Actions Secret | Purpose |
| :--- | :---: | :---: | :--- |
| `GEMINI_API_KEY` | **Required** | — | Gemini structured JSON viral clip director |
| `PIXABAY_API_KEY` | **Required** | — | Primary HD stock B-roll source |
| `PEXELS_API_KEY` | Optional | — | Optional secondary B-roll fallback |
| `GEMINI_MODEL` | Optional | — | Override default (`gemini-3.5-flash-lite`) |
| `WHISPER_MODEL` | Optional | — | Override default (`medium` CUDA / `base` CPU) |
| `YT_COOKIES_PATH` | Optional | — | Optional `cookies.txt` path for `yt-dlp` |
| `SUPABASE_URL` | **Required** | **Required** | `https://<project-ref>.supabase.co` |
| `SUPABASE_SERVICE_KEY` | **Required** | **Required** | Service-role key (bypasses RLS) |
| `SUPABASE_BUCKET` | Optional (`clips`) | Optional (`clips`) | Public temp MP4 storage bucket |
| `ENABLE_INSTAGRAM` | Optional (`true`) | Optional (`true`) | Enable Instagram Reels (`graph.facebook.com/v21.0`) |
| `ENABLE_YOUTUBE` | Optional (`false`) | Optional (`false`) | Enable YouTube Shorts (`Data API v3`) |
| `ENABLE_FACEBOOK` | Optional (`false`) | Optional (`false`) | Enable Facebook Page Reels (`graph.facebook.com/v22.0`) |
| `IG_ACCESS_TOKEN` | — | **Req if IG=true** | Long-lived Meta `EAA...` access token |
| `IG_USER_ID` | — | **Req if IG=true** | Instagram Business/Creator numeric ID |
| `YT_CLIENT_ID` | — | **Req if YT=true** | Google OAuth2 Desktop client ID |
| `YT_CLIENT_SECRET` | — | **Req if YT=true** | Google OAuth2 Desktop client secret |
| `YT_REFRESH_TOKEN` | — | **Req if YT=true** | From one-time `scripts/auth_youtube.py` |
| `FB_PAGE_ID` | — | **Req if FB=true** | Facebook Page numeric ID |
| `FB_PAGE_ACCESS_TOKEN` | — | **Req if FB=true** | Long-lived Facebook Page `EAA...` token |
| `DEFAULT_POST_INTERVAL_HOURS` | Optional (`4`) | Optional (`4`) | Default staggered schedule spacing |
| `POST_INTERVAL_HOURS` | Optional (`2`) | Optional (`2`) | Autonomous cadence used for runway math |
| `MAX_DAILY_POSTS_PER_PLATFORM` | Optional (`6`) | Optional (`6`) | IST calendar-day cap per platform (resets 00:00 IST) |
| `PUBLISH_WINDOW_START_IST` | — | Optional (`12`) | IST publish window start hour (inclusive) |
| `PUBLISH_WINDOW_END_IST` | — | Optional (`23`) | IST publish window end hour (inclusive through `:59`) |
| `FORCE_PUBLISH_OUTSIDE_WINDOW` | — | *Workflow env* | Non-secret override (`true` on `workflow_dispatch`; local CLI `--force-window`) |
| `MAX_CLIP_SIZE_MB` | Optional (`44`) | — | Adaptive bitrate target (&lt;50 MB Supabase cap) |
| `ALLOW_SYNTHETIC_BGM` | Optional (`false`) | — | Keep `false` to skip synthetic comedy/podcast beds |
| `CHANNEL_BRAND_NAME` | Optional | — | Brand reference label |
| `CHANNEL_WATERMARK_TEXT` | Optional | — | Corner watermark (e.g. `@YourHandle`) |
| `TELEGRAM_BOT_TOKEN` | Optional | Optional | Bot token for `/add`, `/status`, and alerts |
| `TELEGRAM_CHAT_ID` | Optional | Optional | Authorized chat ID (unauthorized chats ignored) |
| `ALERT_EMAIL_FROM` | Optional | Optional | Sender Gmail address (`smtp.gmail.com:465`) |
| `ALERT_EMAIL_APP_PASSWORD` | Optional | Optional | Gmail App Password (not account password) |
| `ALERT_EMAIL_TO` | Optional | Optional | Recipient alert email address |
| `KAGGLE_USERNAME` | — | Optional | Required for auto `kaggle kernels push` |
| `KAGGLE_KEY` | — | Optional | Kaggle API token for auto-trigger &amp; status check |
| `KAGGLE_KERNEL_ID` | — | **Req on forks** | `<kaggle-username>/<kernel-slug>` (override repo default!) |
| `LOW_QUEUE_THRESHOLD` | — | Optional (`2`) | Auto-trigger Kaggle when pending clips `<= N` |

---

## Telegram Command Center

Zero webhook servers required — `core/notifier.py` polls Telegram `getUpdates` directly from GitHub Actions using an offset stored in `public.system_state` (`last_telegram_update_id`). Messages from any chat other than `TELEGRAM_CHAT_ID` are strictly ignored.

| Command / Input | Behavior |
| :--- | :--- |
| `/add <youtube_url>` | Validates the URL (`youtube.com/watch`, `/shorts`, `/live`, or `youtu.be/`), inserts into `source_videos` with `status='QUEUED'` (strict FIFO — never interrupts an `ACTIVE` video), skips duplicates, and replies with your queue position (`#N`). |
| *Bare YouTube URL* | Same as `/add <youtube_url>` — just paste a link into the bot chat. |
| `/status` | Replies with live pending clip count, estimated runway hours, currently `ACTIVE` video (plus `total_clips_generated`), and count of `QUEUED` videos. |

**Exhaustion Memory Lifecycle:** `QUEUED` → `ACTIVE` → appends rendered `[start_sec, end_sec]` windows to `used_ranges` → hard Python overlap filter (`>5s` or `>15%`) blocks repeats → marks `EXHAUSTED` once Gemini reports no unused arcs remain (promoting the next oldest `QUEUED` video automatically, max 1 switch per GPU run).

---

## Audio, SFX &amp; Font Assets

ClipForge-OS ships with a curated, GitHub-tracked royalty-free media library (all files well under GitHub's 100 MB limit) so cloud GPU runs sound broadcast-ready immediately:

- **Mood BGM (`assets/bgm/`):** **34 tracked `.mp3` tracks** organized into `comedy/` (14), `podcast/` (8), `energetic/` (6), and `dramatic/` (6). `core/audio_mixer.py` picks a track matching Gemini's clip `mood` without repeating consecutively and applies FFmpeg `sidechaincompress` ducking (~`-24 dB` under speech, rising to `-16 dB` in pauses, `0.6s` smooth fades).
- **Sound Effects (`assets/sfx/`):** **10 tracked assets** (7 `.mp3` + normalized 48 kHz stereo `boom.wav`, `whoosh.wav`, `glitch.wav`). `scripts/prepare_assets.py` generates missing synthetic starter slots (`pop.wav`, `riser.wav`, `podcast_default.wav` — gitignored) automatically on fresh runners.
- **Fonts (`assets/fonts/`):** Drop any bold `.ttf` / `.otf` (e.g., `Montserrat-ExtraBold.ttf`, `Poppins-Black.ttf`) to override system bold fonts via `libass` `fontsdir`.

---

## Repository Structure

```text
.
├── .github/workflows/autopost.yml     # 11 AM IST pre-warm + 12–10 PM IST peak slots + controller
├── assets/
│   ├── banner.svg                     # 3D isometric hero banner (GitHub-safe SVG + SMIL pulses)
│   ├── architecture_3d.svg            # 3-tier 3D isometric architecture diagram
│   ├── metrics_3d.svg                 # Elevated 3D stat cards strip
│   ├── bgm/{comedy,dramatic,energetic,podcast}/   # 34 tracked royalty-free mood BGM .mp3 tracks
│   ├── sfx/                           # 10 tracked real SFX cues (boom/whoosh/glitch WAV + 7 MP3)
│   └── fonts/                         # Optional custom bold .ttf/.otf fonts for ASS captions
├── core/
│   ├── config.py                      # Pydantic Settings loader & pathlib.Path registry
│   ├── models.py                      # Strict ClipManifest, ClipPlan, BRollCut, SFXCue schemas
│   ├── ingest.py                      # yt-dlp / local MP4 ingest + cookies copy + 16kHz PCM WAV
│   ├── transcribe.py                  # faster-whisper (PyAV bypass, CUDA 12 preload, CPU fallback)
│   ├── director.py                    # Chunked Gemini director, silence snapping, exhaustion filter
│   ├── broll_fetcher.py               # Pixabay-first (+ optional Pexels) 9:16 B-roll cache
│   ├── reframer.py                    # MediaPipe (+ Haar fallback) EMA face-tracked 9:16 crop
│   ├── audio_mixer.py                 # SFX cues, mood BGM, sidechaincompress, -14 LUFS loudnorm
│   ├── captions.py                    # Word-level karaoke .ass, hook banner & watermark
│   ├── renderer.py                    # h264_nvenc / libx264 renderer w/ <=44 MB adaptive bitrate
│   └── notifier.py                    # Telegram Bot (/add, /status) + Gmail SMTP SSL alerts
├── kaggle_kernel/
│   ├── kernel-metadata.json           # Headless GPU kernel config + private dataset source
│   └── clipforge_kaggle.ipynb         # Auto-mode Kaggle notebook (VIDEO_URL = "AUTO")
├── notebooks/
│   ├── clipforge_kaggle.ipynb         # Mirror of kaggle_kernel/clipforge_kaggle.ipynb
│   ├── kaggle_runner.ipynb            # Interactive 1-click Kaggle T4 x2 runner
│   └── colab_runner.ipynb             # Backup Google Colab T4 GPU runner
├── publisher/
│   ├── supabase_bridge.py             # PostgREST/Storage client, FIFO source_videos & cleanup
│   ├── instagram_uploader.py          # Instagram Reels via graph.facebook.com/v21.0 (+ AUTH_DIAG)
│   ├── facebook_uploader.py           # Facebook Page Reels via graph.facebook.com/v22.0
│   ├── youtube_uploader.py            # YouTube Data API v3 Shorts uploader
│   └── scheduler_worker.py            # Daily caps, 3x retry, SKIPPED promotion & MP4 cleanup
├── schemas/
│   └── clip_manifest.example.json     # Validated example manifest
├── scripts/
│   ├── autonomous_controller.py       # Telegram intake, runway check, lock recovery & Kaggle push
│   ├── auth_youtube.py                # One-time local YouTube OAuth2 refresh token helper
│   ├── check_setup.py                 # Full workspace, schema, .env & API health diagnostic
│   ├── init_supabase_storage.py       # Creates/verifies public 'clips' bucket & table columns
│   ├── prepare_assets.py              # Generates missing starter SFX/BGM slots & font detection
│   ├── queue_status.py                # Live IST queue viewer (--retry-failed, --purge-old, --json)
│   ├── refresh_ig_token.py            # Legacy IGAA... 60-day token refresher (masked output)
│   ├── test_phase{2,3,4,5}.py         # Phase verification suites
│   └── test_v2_autonomous.py          # Autonomous FIFO, lock recovery, Meta v21 & parser tests
├── supabase/
│   ├── schema.sql                     # Idempotent clips_queue schema, CHECKs, indexes & bucket
│   └── schema_v2_autonomous.sql       # source_videos (FIFO) & system_state migration
├── requirements.txt                   # Full GPU worker dependencies (incl. Linux CUDA 12 libs)
├── requirements-publisher.txt         # Lightweight CI/CD publisher deps (<20s install)
└── run_pipeline.py                    # CLI (--url | --file | --auto-source, --stop-after, --dry-run)
```

---

## Quick Start

> **First-time deploying or forking?** Start with the **[Full Step-by-Step Setup Guide (`docs/SETUP.md`)](docs/SETUP.md)** and its **[Real-World Deployment Notes](docs/SETUP.md#real-world-deployment-notes)** box (covers BotFather, Meta 5 scopes, YouTube OAuth 7-day expiry, Kaggle dataset slug, and cron jitter).  
> **Want exact IST timing?** See **[Reliable Exact-Time Scheduling with cron-job.org ($0 Alternative to GitHub Cron)](docs/SETUP.md#reliable-exact-time-scheduling-with-cron-joborg-0-alternative-to-github-cron)** for `workflow_dispatch` + `prewarm_only` API setup.

Expand each step below for the compact overview.

<details>
<summary><strong>1. Supabase Database &amp; Storage Setup</strong></summary>

1. Create a free project at [supabase.com](https://supabase.com/).
2. Open the **SQL Editor** and run [`supabase/schema.sql`](supabase/schema.sql) followed by [`supabase/schema_v2_autonomous.sql`](supabase/schema_v2_autonomous.sql) (both are idempotent and safe to re-run).
3. Copy your project URL (`https://<project-ref>.supabase.co`) and `service_role` key from **Project Settings → API**.
4. Locally, run:
   ```bash
   cp .env.example .env
   # Populate SUPABASE_URL, SUPABASE_SERVICE_KEY, GEMINI_API_KEY, PIXABAY_API_KEY
   python scripts/init_supabase_storage.py   # checks public 'clips' bucket & clips_queue (verify source_videos/system_state in Table Editor)
   python scripts/check_setup.py
   ```

</details>

<details>
<summary><strong>2. Kaggle Private Secrets Dataset &amp; Headless Kernel</strong></summary>

1. Create a **Private Kaggle Dataset** named **exact slug `clipforge-secrets`** (`<kaggle-username>/clipforge-secrets` — Cell 3 reads `/kaggle/input/clipforge-secrets/`) containing a single file named `clipforge_env.txt`:
   ```env
   GEMINI_API_KEY=<YOUR_GEMINI_API_KEY>
   PIXABAY_API_KEY=<YOUR_PIXABAY_API_KEY>
   SUPABASE_URL=https://<project-ref>.supabase.co
   SUPABASE_SERVICE_KEY=<YOUR_SUPABASE_SERVICE_ROLE_KEY>
   SUPABASE_BUCKET=clips
   ENABLE_INSTAGRAM=true
   ENABLE_YOUTUBE=false
   ENABLE_FACEBOOK=false
   CHANNEL_WATERMARK_TEXT=@YourChannelHandle
   TELEGRAM_BOT_TOKEN=<OPTIONAL_TELEGRAM_BOT_TOKEN>
   TELEGRAM_CHAT_ID=<OPTIONAL_TELEGRAM_CHAT_ID>
   ```
2. Update `kaggle_kernel/kernel-metadata.json` with your own `"id": "<kaggle-username>/<kernel-slug>"` and `"dataset_sources": ["<kaggle-username>/clipforge-secrets"]`. On forks, also update `REPO_URL` in Cell 1 of `kaggle_kernel/clipforge_kaggle.ipynb` and enable **Actions** on your fork.
3. Note: Never commit `clipforge_env.txt` — it is explicitly blocked by `.gitignore`.
4. For manual 1-click runs, open [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) (or [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) as a Colab T4 backup) with **Accelerator: GPU T4 × 2** and **Internet: On**.

</details>

<details>
<summary><strong>3. GitHub Actions Secrets Setup</strong></summary>

In your fork/repo, open **Settings → Secrets and variables → Actions** and add the required secrets from the [Secrets Checklist](#secrets-checklist) table:

- **Core Queue:** `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `SUPABASE_BUCKET` (`clips`)
- **Platform Toggles:** `ENABLE_INSTAGRAM`, `ENABLE_YOUTUBE`, `ENABLE_FACEBOOK`
- **Cadence &amp; Safety:** `DEFAULT_POST_INTERVAL_HOURS` (`4`), `POST_INTERVAL_HOURS` (`2`), `MAX_DAILY_POSTS_PER_PLATFORM` (`6`), `PUBLISH_WINDOW_START_IST` (`12`), `PUBLISH_WINDOW_END_IST` (`23`), `LOW_QUEUE_THRESHOLD` (`2`)
- **Publishing Keys:** Only required for enabled platforms (`IG_*`, `YT_*`, `FB_*`)
- **Autonomous Refill &amp; Alerts (Optional):** `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_KERNEL_ID`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ALERT_EMAIL_FROM`, `ALERT_EMAIL_APP_PASSWORD`, `ALERT_EMAIL_TO`

Test anytime from the **Actions** tab via `workflow_dispatch` (inputs: `dry_run: true`, `max_per_run: "1"`). Manual runs bypass the IST window automatically.

</details>

<details>
<summary><strong>4. Meta (Instagram &amp; Facebook Reels) &amp; YouTube API Setup</strong></summary>

- **Instagram &amp; Facebook Reels (`EAA...` tokens):**
  - `publisher/instagram_uploader.py` targets `https://graph.facebook.com/v21.0/{IG_USER_ID}/media` &amp; `/media_publish` (requiring a Facebook Page linked to an Instagram Professional account and a long-lived/System User `EAA...` token with all 5 permissions: `instagram_basic`, `instagram_content_publish`, `pages_show_list`, `pages_read_engagement`, `pages_manage_posts`).
  - `publisher/facebook_uploader.py` targets `https://graph.facebook.com/v22.0/{FB_PAGE_ID}/video_reels` (3-phase `start` → `rupload` → `finish`).
  - Both uploaders automatically strip accidental quotes, newlines, and whitespace, and emit redacted `[AUTH_DIAG ...]` metadata on `code 190` errors.
  - Note: `scripts/refresh_ig_token.py` is specifically for legacy Instagram Login API (`IGAA...`) tokens.
- **YouTube Shorts (`Data API v3`):**
  - Place Google OAuth2 Desktop credentials at `client_secret.json` (gitignored) and run:
    ```bash
    python scripts/auth_youtube.py
    ```
  - Paste the printed `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, and `YT_REFRESH_TOKEN` into GitHub Secrets and set `ENABLE_YOUTUBE=true`.

</details>

<details>
<summary><strong>5. Local CLI &amp; Maintenance Commands</strong></summary>

```bash
# Preview manifest & schedule without downloading or uploading
python run_pipeline.py --dry-run

# Process a local video through director or full render stage
python run_pipeline.py --file "path/to/video.mp4" --max-clips 5 --stop-after director
python run_pipeline.py --file "path/to/video.mp4" --max-clips 5 --stop-after render

# Autonomous FIFO worker run (used inside Kaggle)
python run_pipeline.py --auto-source --max-clips 6 --interval-hours 2 --stop-after publish

# Validate GitHub Actions publisher & autonomous controller locally
python -m publisher.scheduler_worker --dry-run
python scripts/autonomous_controller.py --dry-run

# Inspect queue in IST (Asia/Kolkata), limit rows, retry failures, or purge old rows
python scripts/queue_status.py --limit 15
python scripts/queue_status.py --retry-failed
python scripts/queue_status.py --purge-old 14

# Run test suites
python scripts/test_phase2.py
python scripts/test_phase5.py
python scripts/test_v2_autonomous.py
```

</details>

---

## Safe Monetization &amp; Content Practices

- **Warm Up New Accounts:** Start at **3–4 clips/day** spaced **2–4 hours apart** before increasing `MAX_DAILY_POSTS_PER_PLATFORM`.
- **Duration Guardrails:** `core/models.py` and `supabase/schema.sql` strictly enforce `25–115s` clips (`<=118s` final MP4), staying cleanly within Shorts and Reels limits.
- **Transformative Editing Only:** Keep B-roll cutaways, active-speaker 9:16 crop, karaoke `.ass` captions, SFX cues, and `sidechaincompress` ducking enabled. Only process content you own, license, or have permission to repurpose.

---

<div align="center">

Built with precision by **Nitin Pandey** ([`@nitin-p-dev`](https://github.com/nitin-p-dev))

<sub>If ClipForge-OS saves you time or GPU costs, consider starring the repository.</sub>

</div>
