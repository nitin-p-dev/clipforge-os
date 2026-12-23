-- =============================================================================
-- ClipForge-OS Supabase PostgreSQL Schema & Idempotent Migrations
-- Run in Supabase SQL Editor (safe to re-run multiple times).
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Core Queue Table
CREATE TABLE IF NOT EXISTS public.clips_queue (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_url TEXT NOT NULL,
    title TEXT NOT NULL,
    caption TEXT NOT NULL DEFAULT '',
    hashtags TEXT[] NOT NULL DEFAULT '{}',
    virality_score INTEGER NOT NULL DEFAULT 50,
    duration_sec DOUBLE PRECISION NOT NULL,
    storage_path TEXT NOT NULL,
    public_video_url TEXT NOT NULL,
    scheduled_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    yt_status TEXT NOT NULL DEFAULT 'PENDING',
    ig_status TEXT NOT NULL DEFAULT 'PENDING',
    fb_status TEXT NOT NULL DEFAULT 'PENDING',
    yt_video_id TEXT,
    ig_media_id TEXT,
    fb_video_id TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    error_log TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    published_at TIMESTAMPTZ
);

-- 2. Idempotent Column Migrations (ensures upgrades never fail on existing tables)
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS source_url TEXT NOT NULL DEFAULT '';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS title TEXT NOT NULL DEFAULT '';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS caption TEXT NOT NULL DEFAULT '';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS hashtags TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS virality_score INTEGER NOT NULL DEFAULT 50;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS duration_sec DOUBLE PRECISION NOT NULL DEFAULT 30.0;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS storage_path TEXT NOT NULL DEFAULT '';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS public_video_url TEXT NOT NULL DEFAULT '';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS scheduled_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS yt_status TEXT NOT NULL DEFAULT 'PENDING';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS ig_status TEXT NOT NULL DEFAULT 'PENDING';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS fb_status TEXT NOT NULL DEFAULT 'PENDING';
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS yt_video_id TEXT;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS ig_media_id TEXT;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS fb_video_id TEXT;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS retry_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS error_log TEXT;
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE public.clips_queue ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ;

-- 3. Idempotent Check Constraints
ALTER TABLE public.clips_queue DROP CONSTRAINT IF EXISTS chk_clips_queue_virality_score;
ALTER TABLE public.clips_queue
    ADD CONSTRAINT chk_clips_queue_virality_score
    CHECK (virality_score BETWEEN 1 AND 100);

ALTER TABLE public.clips_queue DROP CONSTRAINT IF EXISTS chk_clips_queue_duration_sec;
ALTER TABLE public.clips_queue
    ADD CONSTRAINT chk_clips_queue_duration_sec
    CHECK (duration_sec >= 25 AND duration_sec <= 115);

ALTER TABLE public.clips_queue DROP CONSTRAINT IF EXISTS chk_clips_queue_yt_status;
ALTER TABLE public.clips_queue
    ADD CONSTRAINT chk_clips_queue_yt_status
    CHECK (yt_status IN ('PENDING', 'SKIPPED', 'PUBLISHED', 'FAILED'));

ALTER TABLE public.clips_queue DROP CONSTRAINT IF EXISTS chk_clips_queue_ig_status;
ALTER TABLE public.clips_queue
    ADD CONSTRAINT chk_clips_queue_ig_status
    CHECK (ig_status IN ('PENDING', 'SKIPPED', 'PUBLISHED', 'FAILED'));

ALTER TABLE public.clips_queue DROP CONSTRAINT IF EXISTS chk_clips_queue_fb_status;
ALTER TABLE public.clips_queue
    ADD CONSTRAINT chk_clips_queue_fb_status
    CHECK (fb_status IN ('PENDING', 'SKIPPED', 'PUBLISHED', 'FAILED'));

ALTER TABLE public.clips_queue DROP CONSTRAINT IF EXISTS chk_clips_queue_retry_count;
ALTER TABLE public.clips_queue
    ADD CONSTRAINT chk_clips_queue_retry_count
    CHECK (retry_count >= 0);

-- 4. Scheduling & Storage Lookup Indexes
CREATE INDEX IF NOT EXISTS idx_clips_queue_schedule_status
    ON public.clips_queue (scheduled_at, yt_status, ig_status, fb_status);

CREATE UNIQUE INDEX IF NOT EXISTS idx_clips_queue_storage_path
    ON public.clips_queue (storage_path);

-- 5. Row-Level Security (service_role bypasses RLS; anonymous access stays locked)
ALTER TABLE public.clips_queue ENABLE ROW LEVEL SECURITY;

-- 6. Ensure Public 'clips' Storage Bucket Exists (for Instagram/Facebook Reels pull URLs)
DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = 'storage'
          AND table_name = 'buckets'
    ) THEN
        INSERT INTO storage.buckets (id, name, public)
        VALUES ('clips', 'clips', true)
        ON CONFLICT (id) DO UPDATE SET public = true;
    END IF;
END $$;
