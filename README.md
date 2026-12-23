# ClipForge-OS

An automated, zero-local-GPU-load short-form clipping and multi-platform publishing engine built to run entirely on free-tier infrastructure:

- **Compute & GPU Rendering:** Kaggle Notebooks (T4 GPU) or Google Colab
- **Storage & Queue:** Supabase Free Tier (`clips` public storage bucket + `clips_queue` table)
- **24/7 Auto-Posting:** GitHub Actions Cron (`0 */2 * * *`) publishing to **Instagram Reels**, **YouTube Shorts**, and **Facebook Reels**
- **Transformative Editing Architecture:** Face-tracked 9:16 crop, frequent stock B-roll cutaways (Pixabay Video API default, optional Pexels), karaoke `.ass` captions, viral top hook bar, contextual SFX cues, and FFmpeg `sidechaincompress` auto-BGM ducking.

## Project Structure

```text
.
├── .github/workflows/autopost.yml   # GitHub Actions 2-hour publishing cron
├── assets/
│   ├── bgm/                         # Royalty-free mood BGM (intense/podcast/dark/chill/motivational)
│   ├── sfx/                         # Contextual SFX (whoosh/riser/pop/boom/glitch)
│   └── fonts/                       # Custom bold fonts for ASS karaoke burn-in
├── core/
│   ├── config.py                    # Pydantic + python-dotenv settings & pathlib Path registry
│   ├── models.py                    # Strict Pydantic v2 contracts (25-115s clip limits, <=8-word hook)
│   ├── ingest.py                    # Phase 2: yt-dlp download + 16kHz WAV extraction
│   ├── transcribe.py                # Phase 2: faster-whisper word-level timestamps
│   ├── director.py                  # Phase 2: Gemini structured ClipManifest planning
│   ├── broll_fetcher.py             # Phase 2: Pixabay default + optional Pexels stock B-roll
│   ├── reframer.py                  # Phase 3: MediaPipe face-tracked 9:16 crop keyframes
│   ├── audio_mixer.py               # Phase 3: FFmpeg sidechain ducking + SFX placement
│   ├── captions.py                  # Phase 3: .ass karaoke subtitle generation
│   └── renderer.py                  # Phase 3: h264_nvenc / libx264 composite renderer
├── notebooks/
│   ├── kaggle_runner.ipynb          # Kaggle T4 GPU notebook entrypoint
│   └── colab_runner.ipynb           # Google Colab T4 GPU notebook entrypoint
├── publisher/
│   ├── supabase_bridge.py           # Phase 4: Storage upload, queue CRUD, post-publish cleanup
│   ├── youtube_uploader.py          # Phase 4: YouTube Data API v3 Shorts uploader
│   ├── instagram_uploader.py        # Phase 4: Instagram Graph API Reels publisher
│   ├── facebook_uploader.py         # Phase 4: Facebook Page Reels publisher
│   └── scheduler_worker.py          # Phase 4: GitHub Actions cron worker
├── schemas/
│   └── clip_manifest.example.json   # Realistic validated ClipManifest contract example
├── scripts/
│   └── check_setup.py               # Setup, schema, and live API diagnostic CLI
├── supabase/
│   └── schema.sql                   # Idempotent PostgreSQL schema & migrations
├── .env.example
├── .gitignore
├── requirements.txt                 # Full GPU worker dependencies
├── requirements-publisher.txt       # Minimal GitHub Actions cron dependencies
└── run_pipeline.py                  # Main CLI entrypoint (--url, --max-clips, --interval-hours, --dry-run)
```

## Quick Start (Phase 1)

1. **Create `.env`** from the template and populate your keys (or configure Kaggle/Colab/GitHub Secrets):
   ```bash
   cp .env.example .env
   ```
2. **Initialize Supabase** by running [`supabase/schema.sql`](supabase/schema.sql) in the Supabase SQL Editor.
3. **Run Setup Diagnostics**:
   ```bash
   python scripts/check_setup.py
   ```
4. **Preview Pipeline Contract (`--dry-run`)**:
   ```bash
   python run_pipeline.py --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --max-clips 2 --interval-hours 4 --dry-run
   ```

## Phase Roadmap

- **Phase 1 (Complete):** Project scaffolding, strict Pydantic v2 contracts, `.env` loader, Supabase schema, cloud notebooks, GitHub Actions cron, and setup diagnostics.
- **Phase 2:** Source video ingest (`yt-dlp`), word-level GPU transcription (`faster-whisper`), Gemini viral director, and Pixabay-first B-roll fetcher.
- **Phase 3:** MediaPipe face-tracked 9:16 reframing, FFmpeg sidechain audio ducking, `.ass` karaoke captions, and `h264_nvenc` rendering.
- **Phase 4:** Supabase queue bridge, YouTube/Instagram/Facebook uploaders, and automatic post-publish storage cleanup.
