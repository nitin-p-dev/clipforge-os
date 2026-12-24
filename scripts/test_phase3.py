"""Phase 3 end-to-end verification: assets, live Pixabay B-roll, audio ducking, ASS, render."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import wave

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.audio_mixer import mix_clip_audio, select_bgm_track  # noqa: E402
from core.broll_fetcher import build_query_fallbacks, fetch_broll_clip  # noqa: E402
from core.captions import generate_ass_subtitles  # noqa: E402
from core.config import get_settings, is_configured_value  # noqa: E402
from core.ingest import find_ffmpeg_binary, find_ffprobe_binary  # noqa: E402
from core.models import BRollCut, ClipPlan, SFXCue, TransformConfig  # noqa: E402
from core.reframer import detect_face_crop_keyframes  # noqa: E402
from core.renderer import detect_nvenc_support, render_transformative_clip  # noqa: E402
from core.transcribe import WordTimestamp  # noqa: E402
from scripts.prepare_assets import ensure_starter_assets  # noqa: E402


def _generate_synthetic_source_video(video_path: Path, wav_path: Path, duration_sec: float = 8.0) -> None:
    """Create a clean 1280x720 30fps studio-style source video with speech-like pulses."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 48000
    n = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)

    # Pulsed voice-like tone bursts with silent gaps (0-2.0s, 3.0-5.2s, 6.2-7.8s)
    # so sidechain BGM ducking (dip during speech, swell during pauses) is clearly audible!
    env = np.zeros(n, dtype=np.float32)
    for start, end in ((0.15, 2.0), (3.0, 5.15), (6.15, 7.8)):
        mask = (t >= start) & (t <= end)
        local_t = t[mask] - start
        span = end - start
        syllables = 0.65 + 0.35 * np.abs(np.sin(2.0 * np.pi * 3.5 * local_t))
        ramp = np.clip(local_t / 0.04, 0.0, 1.0) * np.clip((span - local_t) / 0.06, 0.0, 1.0)
        env[mask] = (syllables * ramp).astype(np.float32)

    voice = (
        0.55 * np.sin(2.0 * np.pi * 165.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 495.0 * t)
    ) * env * 0.72
    stereo = np.stack([voice, voice], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    ffmpeg_exe = find_ffmpeg_binary()
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=1280x720:rate=30:duration={duration_sec:.2f}",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )


def _ffprobe_streams(mp4_path: Path) -> dict:
    ffprobe_exe = find_ffprobe_binary()
    if not ffprobe_exe:
        raise RuntimeError("ffprobe is required to verify the output MP4.")
    proc = subprocess.run(
        [
            ffprobe_exe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return json.loads(proc.stdout)


def main() -> int:
    settings = get_settings(reload=True)
    root = settings.paths.root

    print("=" * 72)
    print("ClipForge-OS Phase 3 End-to-End Verification")
    print("=" * 72)

    # 1. Starter SFX & BGM assets
    asset_summary = ensure_starter_assets(settings.paths.assets_dir)
    import tempfile

    for req_sfx in ("whoosh.wav", "riser.wav", "pop.wav", "boom.wav", "glitch.wav"):
        assert (settings.paths.sfx_dir / req_sfx).is_file(), f"Missing {req_sfx}"
    for mood_dir in ("comedy", "energetic", "dramatic", "podcast"):
        assert (settings.paths.bgm_dir / mood_dir).is_dir(), f"Missing assets/bgm/{mood_dir}/"
        picked = select_bgm_track(mood_dir, settings.paths.bgm_dir, allow_synthetic=False)
        assert picked is not None and picked.suffix.lower() == ".mp3", (
            f"Expected real .mp3 BGM for '{mood_dir}', got {picked}"
        )
        assert picked.parent.name == mood_dir, (
            f"Expected '{mood_dir}' track from subfolder, got {picked}"
        )
    # Also verify ALLOW_SYNTHETIC_BGM=false skips synthetic podcast_default.wav when no real track exists
    with tempfile.TemporaryDirectory() as tmp:
        synth_only = Path(tmp) / "bgm"
        synth_only.mkdir(parents=True, exist_ok=True)
        (synth_only / "podcast_default.wav").write_bytes(b"RIFF")
        assert select_bgm_track("comedy", synth_only, allow_synthetic=False) is None
        assert select_bgm_track("podcast", synth_only, allow_synthetic=False) is None
    print(
        f"[PASS] Starter assets & real mood BGM packs verified "
        f"(font={asset_summary['font_name']}, all 4 moods resolve real .mp3 tracks, "
        "synthetic fallback disabled when no real track exists)."
    )

    # 2. Query simplification check
    fallbacks = build_query_fallbacks("frustrated software developer coding late night")
    assert len(fallbacks) >= 3 and "night" in fallbacks
    print(f"[PASS] B-roll query fallback chain verified: {fallbacks}")

    # 3. Live Pixabay Video API B-roll fetch + 9:16 prep
    broll_cache = settings.paths.work_dir / "cache" / "broll"
    broll_cut = BRollCut(
        start_offset=2.2,
        duration=2.5,
        search_query="technology city night",
        transition="crossfade",
    )
    broll_assets = []
    if is_configured_value(settings.pixabay_api_key):
        asset = fetch_broll_clip(
            cut=broll_cut,
            cache_dir=broll_cache,
            pixabay_api_key=settings.pixabay_api_key,
            pexels_api_key=settings.pexels_api_key,
            target_width=1080,
            target_height=1920,
            fps=30,
        )
        assert asset is not None and asset.local_path.is_file(), "Live Pixabay fetch returned None"
        assert asset.width == 1080 and asset.height == 1920
        broll_assets.append(asset)
        broll_probe = _ffprobe_streams(asset.local_path)
        bv = next(s for s in broll_probe["streams"] if s["codec_type"] == "video")
        assert int(bv["width"]) == 1080 and int(bv["height"]) == 1920
        assert not any(s["codec_type"] == "audio" for s in broll_probe["streams"]), "Prepared B-roll must be muted"
        print(
            f"[PASS] Live Pixabay B-roll fetched & prepped "
            f"(provider={asset.provider}, id={asset.provider_video_id}, "
            f"1080x1920 muted -> {asset.local_path.name})."
        )
    else:
        print("[SKIP] Live Pixabay fetch skipped (PIXABAY_API_KEY not configured).")

    # 4. Generate 8s synthetic test source video + audio
    test_work = settings.paths.work_dir / "phase3_test"
    test_out_dir = settings.paths.output_dir / "phase3_test"
    test_work.mkdir(parents=True, exist_ok=True)
    test_out_dir.mkdir(parents=True, exist_ok=True)

    source_mp4 = test_work / "source_test_16x9.mp4"
    source_wav = test_work / "source_test_speech.wav"
    _generate_synthetic_source_video(source_mp4, source_wav, duration_sec=8.0)
    print(f"[PASS] Generated 8.0s synthetic 1280x720 source video: {source_mp4}")

    # 5. Mock ClipPlan (using model_construct solely for 8s smoke test; prod enforces 25-115s)
    mock_plan = ClipPlan.model_construct(
        clip_id="phase3_smoke_reel",
        start_sec=0.0,
        end_sec=8.0,
        duration_sec=8.0,
        virality_score=95,
        hook_title="Build Automated Reels For Zero Dollars",
        caption_text="Phase 3 transformative render smoke test.",
        hashtags=["#clipforge", "#shorts", "#reels"],
        bgm_mood="podcast",
        broll_cuts=[broll_cut] if broll_assets else [],
        sfx_cues=[
            SFXCue(timestamp_offset=0.1, sfx_type="boom", volume_db=-8.0),
            SFXCue(timestamp_offset=2.1, sfx_type="whoosh", volume_db=-7.0),
            SFXCue(timestamp_offset=5.2, sfx_type="pop", volume_db=-8.0),
        ],
        reasoning="Synthetic Phase 3 end-to-end verification clip.",
    )
    mock_words = [
        WordTimestamp(word="Most", start=0.15, end=0.45),
        WordTimestamp(word="founders", start=0.48, end=0.95),
        WordTimestamp(word="never", start=0.98, end=1.35),
        WordTimestamp(word="automate", start=1.38, end=1.95),
        WordTimestamp(word="their", start=3.02, end=3.35),
        WordTimestamp(word="short-form", start=3.38, end=4.05),
        WordTimestamp(word="video", start=4.08, end=4.55),
        WordTimestamp(word="engine.", start=4.58, end=5.12),
        WordTimestamp(word="Ship", start=6.18, end=6.55),
        WordTimestamp(word="faster", start=6.58, end=7.08),
        WordTimestamp(word="today.", start=7.12, end=7.72),
    ]
    cfg = TransformConfig(
        watermark_text=settings.channel_watermark_text or "@ClipForgeTest",
        allow_synthetic_bgm=True,  # Smoke test explicitly exercises sidechain ducking
    )

    # 6. Reframer keyframes
    keyframes = detect_face_crop_keyframes(
        video_path=source_mp4,
        start_sec=0.0,
        end_sec=8.0,
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        smoothing_window=cfg.face_smoothing_window,
    )
    assert len(keyframes) >= 2
    print(f"[PASS] Reframer computed {len(keyframes)} smoothed 9:16 crop keyframes.")

    # 7. Sidechain-ducked audio + SFX cues
    mixed_wav = mix_clip_audio(
        voice_wav_path=source_wav,
        clip_duration_sec=8.0,
        bgm_mood="podcast",
        sfx_cues=mock_plan.sfx_cues,
        output_audio_path=test_work / "mixed_audio.wav",
        bgm_dir=settings.paths.bgm_dir,
        sfx_dir=settings.paths.sfx_dir,
        config=cfg,
    )
    assert mixed_wav.is_file() and mixed_wav.stat().st_size > 100_000
    print(f"[PASS] Audio mixer rendered 48kHz sidechain-ducked WAV: {mixed_wav.name}")

    # 8. ASS karaoke subtitles + 3s hook banner + watermark
    ass_path = generate_ass_subtitles(
        words=mock_words,
        clip_start_sec=0.0,
        clip_end_sec=8.0,
        output_ass_path=test_work / "captions.ass",
        style=cfg.caption_style,
        hook_title=mock_plan.hook_title,
        watermark_text=cfg.watermark_text,
        canvas_width=cfg.target_width,
        canvas_height=cfg.target_height,
        hook_banner_duration_sec=3.0,
        fonts_dir=settings.paths.fonts_dir,
    )
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "HookBanner" in ass_text and "Karaoke" in ass_text and "Watermark" in ass_text
    print(f"[PASS] ASS karaoke captions + 3s hook banner + watermark generated: {ass_path.name}")

    # 9. Full composite MP4 render (NVENC probe -> auto fallback to libx264)
    nvenc_ok = detect_nvenc_support()
    print(f"[INFO] NVENC hardware encoder available locally: {nvenc_ok}")
    final_mp4 = test_out_dir / "test_reel_1080x1920.mp4"
    rendered = render_transformative_clip(
        source_video_path=source_mp4,
        clip_plan=mock_plan,
        keyframes=keyframes,
        broll_assets=broll_assets,
        mixed_audio_path=mixed_wav,
        ass_subtitle_path=ass_path,
        output_path=final_mp4,
        config=cfg,
        fonts_dir=settings.paths.fonts_dir,
        source_width=1280,
        source_height=720,
        duration_override_sec=8.0,
    )
    assert rendered.output_path.is_file() and rendered.file_size_bytes > 50_000

    # 10. Verify strict platform-compliant output via ffprobe
    info = _ffprobe_streams(rendered.output_path)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    assert v_stream is not None, "Missing video stream"
    assert a_stream is not None, "Missing audio stream"
    assert v_stream.get("codec_name") == "h264", f"Expected h264, got {v_stream.get('codec_name')}"
    assert v_stream.get("pix_fmt") == "yuv420p", f"Expected yuv420p, got {v_stream.get('pix_fmt')}"
    assert int(v_stream.get("width", 0)) == 1080, f"Expected width 1080, got {v_stream.get('width')}"
    assert int(v_stream.get("height", 0)) == 1920, f"Expected height 1920, got {v_stream.get('height')}"
    assert a_stream.get("codec_name") == "aac", f"Expected aac, got {a_stream.get('codec_name')}"
    assert int(a_stream.get("sample_rate", 0)) == 48000, f"Expected 48000Hz, got {a_stream.get('sample_rate')}"
    assert int(a_stream.get("channels", 0)) == 2, f"Expected 2ch stereo, got {a_stream.get('channels')}"
    out_dur = float(info.get("format", {}).get("duration", 0.0))
    assert 7.5 <= out_dur <= 8.5, f"Unexpected duration: {out_dur}"

    print(
        f"[PASS] Output MP4 ffprobe verified: 1080x1920, h264/yuv420p, "
        f"aac/48kHz/stereo, {out_dur:.2f}s, "
        f"{rendered.file_size_bytes / (1024 * 1024):.2f} MB, "
        f"encoder={rendered.encoder_used}, broll={rendered.broll_count}, sfx={rendered.sfx_count}"
    )
    print("-" * 72)
    print(f"TEST REEL PATH: {rendered.output_path}")
    print("=" * 72)
    print("All Phase 3 end-to-end checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
