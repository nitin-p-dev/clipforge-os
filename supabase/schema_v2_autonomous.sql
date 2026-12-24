-- =============================================================================
-- ClipForge-OS v2 Autonomous Factory Schema Migration
-- Idempotent PostgreSQL SQL (safe to run multiple times in Supabase SQL Editor).
-- =============================================================================

-- 1. Strict FIFO Source Video Queue with Exhaustion Memory
CREATE TABLE IF NOT EXISTS public.source_videos (
    id BIGSERIAL PRIMARY KEY,
    youtube_url TEXT UNIQUE NOT NULL,
    title TEXT,
    status TEXT NOT NULL DEFAULT 'QUEUED'
        CHECK (status IN ('QUEUED', 'ACTIVE', 'EXHAUSTED', 'FAILED')),
    used_ranges JSONB NOT NULL DEFAULT '[]'::jsonb,
    total_clips_generated INT NOT NULL DEFAULT 0,
    last_error TEXT,
    last_processed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_source_videos_fifo
    ON public.source_videos (status, id);

ALTER TABLE public.source_videos ENABLE ROW LEVEL SECURITY;

-- 2. Key-Value System State (kaggle_run_lock, last_telegram_update_id, last_low_queue_alert_at)
CREATE TABLE IF NOT EXISTS public.system_state (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE public.system_state ENABLE ROW LEVEL SECURITY;
