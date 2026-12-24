"""Phase 3 GPU/CPU composite renderer assembling final 1080x1920 transformative MP4s."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.audio_mixer import mix_clip_audio, select_bgm_track
from core.broll_fetcher import (
    MAX_BROLL_DURATION_SEC,
    MIN_BROLL_DURATION_SEC,
    BRollAsset,
    fetch_broll_for_plan,
)
from core.captions import generate_ass_subtitles
from core.ingest import find_ffmpeg_binary, probe_video_metadata
from core.models import ClipManifest, ClipPlan, TransformConfig
from core.reframer import CropKeyframe, build_reframe_filter, detect_face_crop_keyframes
from core.transcribe import TranscriptResult

logger = logging.getLogger(__name__)

MAX_OUTPUT_DURATION_SEC = 118.0
DEFAULT_MAX_CLIP_SIZE_MB = 44.0
HARD_MAX_CLIP_SIZE_MB = 45.0
REENCODE_TARGET_MB = 38.0
TARGET_AUDIO_BITRATE_KBPS = 128
_NVENC_CACHE: bool | None = None


class RenderedClip(BaseModel):
    """Output descriptor for a finished platform-compliant 1080x1920 MP4 short."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    clip_id: str
    output_path: Path
    duration_sec: float = Field(..., gt=0.0)
    file_size_bytes: int = Field(..., ge=0)
    encoder_used: str
    broll_count: int = Field(default=0, ge=0)
    sfx_count: int = Field(default=0, ge=0)
    plan: ClipPlan


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a pathlib.Path safely for FFmpeg filter options (Windows spaces + drive colon)."""
    posix = path.resolve().as_posix()
    # Inside FFmpeg single-quoted option strings, escape single quotes; escape ':' only if needed.
    # For libass filename='...' on Windows, escaping ':' as '\:' inside unquoted or double-escaped
    # breaks some builds; single quotes with forward slashes + escaped ':' fails on some, so handle cleanly:
    escaped = posix.replace("\\", "/").replace("'", r"\'").replace(":", r"\:")
    return f"'{escaped}'"


def detect_nvenc_support(force_recheck: bool = False) -> bool:
    """Probe FFmpeg + CUDA driver for working ``h264_nvenc`` support (cached)."""
    global _NVENC_CACHE
    if _NVENC_CACHE is not None and not force_recheck:
        return _NVENC_CACHE

    try:
        ffmpeg_exe = find_ffmpeg_binary()
        enc_proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if "h264_nvenc" not in (enc_proc.stdout or ""):
            _NVENC_CACHE = False
            return False

        probe_proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=256x256:r=30:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        _NVENC_CACHE = probe_proc.returncode == 0
        return _NVENC_CACHE
    except Exception:
        _NVENC_CACHE = False
        return False


def _has_custom_fonts(fonts_dir: Path | None) -> bool:
    if fonts_dir is None or not fonts_dir.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".ttf", ".otf"}
        for p in fonts_dir.iterdir()
    )


def compute_max_video_bitrate_kbps(
    duration_sec: float,
    target_mb: float = DEFAULT_MAX_CLIP_SIZE_MB,
    audio_kbps: int = TARGET_AUDIO_BITRATE_KBPS,
) -> int:
    """Compute adaptive max video bitrate (kbps) keeping MP4 safely under Supabase 50 MB cap."""
    safe_dur = max(1.0, float(duration_sec))
    return min(4200, max(1200, int((target_mb * 8192.0 / safe_dur) - audio_kbps - 180)))


def compress_mp4_to_target_size(
    mp4_path: Path,
    duration_sec: float,
    target_mb: float = REENCODE_TARGET_MB,
    audio_kbps: int = TARGET_AUDIO_BITRATE_KBPS,
) -> int:
    """Run one fast FFmpeg re-encode pass targeting ``target_mb`` and overwrite atomically."""
    resolved = mp4_path.resolve()
    ffmpeg_exe = find_ffmpeg_binary()
    safe_dur = max(1.0, float(duration_sec))
    target_video_kbps = max(
        600,
        int((target_mb * 8192.0 / safe_dur) - audio_kbps - 120),
    )
    tmp_reenc = resolved.with_suffix(".reenc.tmp.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(resolved),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-b:v",
        f"{target_video_kbps}k",
        "-maxrate",
        f"{target_video_kbps}k",
        "-bufsize",
        f"{target_video_kbps * 2}k",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        f"{audio_kbps}k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(tmp_reenc),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not tmp_reenc.is_file() or tmp_reenc.stat().st_size == 0:
        if tmp_reenc.exists():
            tmp_reenc.unlink(missing_ok=True)
        stderr_tail = (proc.stderr or "").strip()[-500:]
        raise RuntimeError(
            f"FFmpeg size-cap re-encode failed (exit {proc.returncode}): {stderr_tail}"
        )
    tmp_reenc.replace(resolved)
    return resolved.stat().st_size


def _encoder_args(encoder: str, fps: int, max_video_kbps: int) -> list[str]:
    bufsize_kbps = max_video_kbps * 2
    if encoder == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "26",
            "-maxrate",
            f"{max_video_kbps}k",
            "-bufsize",
            f"{bufsize_kbps}k",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-maxrate",
        f"{max_video_kbps}k",
        "-bufsize",
        f"{bufsize_kbps}k",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
    ]


def _build_composite_filtergraph(
    reframe_filter: str,
    broll_assets: list[BRollAsset],
    ass_subtitle_path: Path,
    fonts_dir: Path | None,
    clip_duration_sec: float,
) -> str:
    """Build full video filtergraph: reframe -> B-roll alpha overlays -> ASS burn-in."""
    filters: list[str] = [f"[0:v]{reframe_filter},format=yuv420p[v_base]"]
    current_label = "v_base"

    for i, asset in enumerate(broll_assets):
        in_idx = i + 1
        start_off = max(0.0, round(asset.cut.start_offset, 3))
        if start_off >= clip_duration_sec - 0.2:
            continue
        dur = min(
            MAX_BROLL_DURATION_SEC,
            round(asset.cut.duration, 3),
            round(clip_duration_sec - start_off, 3),
        )
        if dur < MIN_BROLL_DURATION_SEC and clip_duration_sec - start_off < MIN_BROLL_DURATION_SEC:
            continue
        if dur < 0.3:
            continue
        end_off = round(start_off + dur, 3)
        fade_d = min(0.18, dur * 0.22)
        fade_out_st = max(0.0, dur - fade_d)

        br_label = f"br_{i}"
        out_label = f"ov_{i}"
        filters.append(
            f"[{in_idx}:v]trim=0:{dur:.3f},setpts=PTS-STARTPTS,"
            f"format=yuva420p,"
            f"fade=t=in:st=0:d={fade_d:.2f}:alpha=1,"
            f"fade=t=out:st={fade_out_st:.3f}:d={fade_d:.2f}:alpha=1,"
            f"setpts=PTS+{start_off:.3f}/TB[{br_label}]"
        )
        filters.append(
            f"[{current_label}][{br_label}]overlay=0:0:"
            f"enable='between(t,{start_off:.3f},{end_off:.3f})':eof_action=pass[{out_label}]"
        )
        current_label = out_label

    ass_opt = f"filename={_escape_ffmpeg_filter_path(ass_subtitle_path)}"
    if _has_custom_fonts(fonts_dir):
        assert fonts_dir is not None
        ass_opt += f":fontsdir={_escape_ffmpeg_filter_path(fonts_dir)}"

    filters.append(f"[{current_label}]ass={ass_opt},format=yuv420p[vout]")
    return ";\n".join(filters)


def render_transformative_clip(
    source_video_path: Path,
    clip_plan: ClipPlan,
    keyframes: list[CropKeyframe],
    broll_assets: list[BRollAsset],
    mixed_audio_path: Path,
    ass_subtitle_path: Path,
    output_path: Path,
    config: TransformConfig,
    fonts_dir: Path | None = None,
    source_width: int | None = None,
    source_height: int | None = None,
    duration_override_sec: float | None = None,
    max_clip_size_mb: float | None = None,
) -> RenderedClip:
    """Compose and encode a monetization-safe 1080x1920 H.264/AAC MP4 short."""
    src_resolved = source_video_path.resolve()
    audio_resolved = mixed_audio_path.resolve()
    ass_resolved = ass_subtitle_path.resolve()
    output_resolved = output_path.resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)

    if source_width is None or source_height is None:
        meta = probe_video_metadata(src_resolved)
        source_width = int(meta["width"])
        source_height = int(meta["height"])

    raw_dur = (
        duration_override_sec
        if duration_override_sec is not None
        else (clip_plan.end_sec - clip_plan.start_sec)
    )
    clip_dur = min(MAX_OUTPUT_DURATION_SEC, max(0.5, round(raw_dur, 3)))
    env_max_mb = os.getenv("MAX_CLIP_SIZE_MB", "").strip()
    target_size_mb = (
        float(max_clip_size_mb)
        if max_clip_size_mb is not None
        else (float(env_max_mb) if env_max_mb else DEFAULT_MAX_CLIP_SIZE_MB)
    )
    max_video_kbps = compute_max_video_bitrate_kbps(clip_dur, target_mb=target_size_mb)

    reframe_filter = build_reframe_filter(
        keyframes=keyframes,
        source_width=source_width,
        source_height=source_height,
        target_width=config.target_width,
        target_height=config.target_height,
        duration_sec=clip_dur,
        fps=config.fps,
        enable_ken_burns=True,
    )

    valid_broll = [a for a in broll_assets if a.local_path.is_file()]
    filtergraph = _build_composite_filtergraph(
        reframe_filter=reframe_filter,
        broll_assets=valid_broll,
        ass_subtitle_path=ass_resolved,
        fonts_dir=fonts_dir,
        clip_duration_sec=clip_dur,
    )

    filter_script_path = output_resolved.with_suffix(".video_filter.txt")
    filter_script_path.write_text(filtergraph, encoding="utf-8")

    ffmpeg_exe = find_ffmpeg_binary()
    input_args: list[str] = [
        "-ss",
        f"{clip_plan.start_sec:.3f}",
        "-t",
        f"{clip_dur:.3f}",
        "-i",
        str(src_resolved),
    ]
    for asset in valid_broll:
        input_args.extend(["-i", str(asset.local_path.resolve())])

    audio_input_idx = len(valid_broll) + 1
    input_args.extend(["-i", str(audio_resolved)])

    primary_encoder = (
        "h264_nvenc" if (config.prefer_nvenc and detect_nvenc_support()) else "libx264"
    )
    encoders_to_try = [primary_encoder]
    if primary_encoder == "h264_nvenc":
        encoders_to_try.append("libx264")

    tmp_out = output_resolved.with_suffix(".tmp.mp4")
    encoder_used = primary_encoder
    last_stderr = ""

    try:
        for encoder in encoders_to_try:
            cmd = [
                ffmpeg_exe,
                "-y",
                *input_args,
                "-filter_complex_script",
                str(filter_script_path),
                "-map",
                "[vout]",
                "-map",
                f"{audio_input_idx}:a",
                *_encoder_args(encoder, config.fps, max_video_kbps),
                "-c:a",
                "aac",
                "-b:a",
                f"{TARGET_AUDIO_BITRATE_KBPS}k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-t",
                f"{clip_dur:.3f}",
                str(tmp_out),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
                encoder_used = encoder
                break
            last_stderr = (proc.stderr or "").strip()[-800:]
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
            if encoder == "h264_nvenc":
                logger.warning("h264_nvenc failed; falling back to libx264 CPU encoder.")
        else:
            raise RuntimeError(f"FFmpeg composite render failed: {last_stderr}")
    finally:
        filter_script_path.unlink(missing_ok=True)

    tmp_out.replace(output_resolved)
    final_bytes = output_resolved.stat().st_size
    final_mb = final_bytes / (1024 * 1024)
    if final_mb > HARD_MAX_CLIP_SIZE_MB:
        print(
            f"  [WARN] {output_resolved.name} is {final_mb:.2f} MB (> {HARD_MAX_CLIP_SIZE_MB:.0f} MB cap); "
            f"re-encoding to ~{REENCODE_TARGET_MB:.0f} MB..."
        )
        final_bytes = compress_mp4_to_target_size(
            mp4_path=output_resolved,
            duration_sec=clip_dur,
            target_mb=REENCODE_TARGET_MB,
            audio_kbps=TARGET_AUDIO_BITRATE_KBPS,
        )
        final_mb = final_bytes / (1024 * 1024)

    print(
        f"  [RENDERED] {output_resolved.name} | {clip_dur:.1f}s | {final_mb:.2f} MB | "
        f"encoder={encoder_used} | maxrate={max_video_kbps}k"
    )

    result_kwargs = dict(
        clip_id=clip_plan.clip_id,
        output_path=output_resolved,
        duration_sec=clip_dur,
        file_size_bytes=final_bytes,
        encoder_used=encoder_used,
        broll_count=len(valid_broll),
        sfx_count=len(clip_plan.sfx_cues),
        plan=clip_plan,
    )
    if duration_override_sec is not None:
        # Preserve strict ClipPlan validation in production while allowing short test overrides.
        return RenderedClip.model_construct(**result_kwargs)
    return RenderedClip(**result_kwargs)


def render_job_clips(
    job_id: str,
    source_video_path: Path,
    source_audio_path: Path,
    source_width: int,
    source_height: int,
    transcript: TranscriptResult,
    manifest: ClipManifest,
    work_root: Path,
    output_root: Path,
    bgm_dir: Path,
    sfx_dir: Path,
    fonts_dir: Path,
    pixabay_api_key: Optional[str] = None,
    pexels_api_key: Optional[str] = None,
    hook_banner_duration_sec: float = 3.0,
) -> tuple[list[RenderedClip], Path]:
    """Execute full Phase 3 assembly for every clip in ``manifest`` and save report."""
    broll_cache_dir = work_root.resolve() / "cache" / "broll"
    clip_work_dir = work_root.resolve() / job_id / "render_tmp"
    job_output_dir = output_root.resolve() / job_id
    clip_work_dir.mkdir(parents=True, exist_ok=True)
    job_output_dir.mkdir(parents=True, exist_ok=True)

    config = manifest.transform_config
    env_allow_synth = os.getenv("ALLOW_SYNTHETIC_BGM", "").strip().lower()
    allow_synthetic = (
        config.allow_synthetic_bgm
        if not env_allow_synth
        else env_allow_synth in {"1", "true", "yes", "on"}
    )
    rendered: list[RenderedClip] = []
    bgm_used_by_clip: dict[str, str] = {}
    last_bgm_path: Optional[Path] = None

    for idx, clip_plan in enumerate(manifest.clips, start=1):
        clip_dur = clip_plan.end_sec - clip_plan.start_sec
        clip_mood = clip_plan.mood or clip_plan.bgm_mood
        logger.info(
            "Rendering clip %d/%d: %s (%.1fs, mood=%s)",
            idx,
            len(manifest.clips),
            clip_plan.clip_id,
            clip_dur,
            clip_mood,
        )

        # 1. Stock B-roll fetch + 9:16 prep (cached under work/cache/broll/)
        broll_assets = fetch_broll_for_plan(
            plan=clip_plan,
            cache_dir=broll_cache_dir,
            pixabay_api_key=pixabay_api_key,
            pexels_api_key=pexels_api_key,
            target_width=config.target_width,
            target_height=config.target_height,
            fps=config.fps,
        )

        # 2. Active-speaker face-tracked 9:16 crop keyframes
        keyframes = detect_face_crop_keyframes(
            video_path=source_video_path,
            start_sec=clip_plan.start_sec,
            end_sec=clip_plan.end_sec,
            target_width=config.target_width,
            target_height=config.target_height,
            smoothing_window=config.face_smoothing_window,
        )

        # 3. Mood-matched real BGM selection (no consecutive repeats; skip synthetic on comedy/podcast)
        exclude_set = {last_bgm_path} if last_bgm_path is not None else None
        selected_bgm = select_bgm_track(
            mood=clip_mood,
            bgm_dir=bgm_dir,
            allow_synthetic=allow_synthetic,
            exclude_paths=exclude_set,
        )
        if selected_bgm is not None:
            last_bgm_path = selected_bgm
            bgm_used_by_clip[clip_plan.clip_id] = selected_bgm.name
            print(f"  [AUDIO] Clip {idx} mood={clip_mood} -> BGM: {selected_bgm.name}")
        else:
            bgm_used_by_clip[clip_plan.clip_id] = "none (clean voice + SFX)"
            print(f"  [AUDIO] Clip {idx} mood={clip_mood} -> clean voice + SFX (no synthetic BGM)")

        mixed_audio = mix_clip_audio(
            voice_wav_path=source_audio_path,
            clip_duration_sec=clip_dur,
            bgm_mood=clip_mood,
            sfx_cues=clip_plan.sfx_cues,
            output_audio_path=clip_work_dir / f"clip_{idx:02d}_audio.wav",
            bgm_dir=bgm_dir,
            sfx_dir=sfx_dir,
            config=config.model_copy(update={"allow_synthetic_bgm": allow_synthetic}),
            clip_start_sec=clip_plan.start_sec,
            bgm_track_override=selected_bgm,
        )

        # 4. Styled .ass karaoke captions + top 3s hook banner + watermark
        ass_path = generate_ass_subtitles(
            words=transcript.words,
            clip_start_sec=clip_plan.start_sec,
            clip_end_sec=clip_plan.end_sec,
            output_ass_path=clip_work_dir / f"clip_{idx:02d}.ass",
            style=config.caption_style,
            hook_title=clip_plan.hook_title if config.hook_banner_enabled else None,
            watermark_text=config.watermark_text,
            canvas_width=config.target_width,
            canvas_height=config.target_height,
            hook_banner_duration_sec=hook_banner_duration_sec,
            fonts_dir=fonts_dir,
        )

        # 5. Composite MP4 render
        out_mp4 = job_output_dir / f"clip_{idx:02d}.mp4"
        rendered_clip = render_transformative_clip(
            source_video_path=source_video_path,
            clip_plan=clip_plan,
            keyframes=keyframes,
            broll_assets=broll_assets,
            mixed_audio_path=mixed_audio,
            ass_subtitle_path=ass_path,
            output_path=out_mp4,
            config=config,
            fonts_dir=fonts_dir,
            source_width=source_width,
            source_height=source_height,
        )
        rendered.append(rendered_clip)

    report_path = job_output_dir / "render_report.json"
    report_payload: dict[str, Any] = {
        "job_id": job_id,
        "source_url": manifest.source_url,
        "source_title": manifest.source_title,
        "rendered_at": datetime.now(timezone.utc).isoformat(),
        "clip_count": len(rendered),
        "encoder_used": rendered[0].encoder_used if rendered else "none",
        "clips": [
            {
                "clip_id": r.clip_id,
                "output_path": str(r.output_path),
                "duration_sec": r.duration_sec,
                "file_size_bytes": r.file_size_bytes,
                "file_size_mb": round(r.file_size_bytes / (1024 * 1024), 2),
                "encoder_used": r.encoder_used,
                "broll_count": r.broll_count,
                "sfx_count": r.sfx_count,
                "mood": r.plan.mood,
                "bgm_track": bgm_used_by_clip.get(r.clip_id, "none"),
                "virality_score": r.plan.virality_score,
                "hook_title": r.plan.hook_title,
            }
            for r in rendered
        ],
    }
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return rendered, report_path
