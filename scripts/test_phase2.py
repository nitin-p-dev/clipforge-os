"""Phase 2 verification suite: imports, snapping, chunking, cache, FFmpeg, and live Gemini."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collections import Counter  # noqa: E402
import json  # noqa: E402

from core.audio_mixer import (  # noqa: E402
    _compute_bgm_fade_durations,
    _compute_effective_bgm_volume_db,
    _resolve_opening_sfx_hook,
)
from core.config import get_settings, is_configured_value  # noqa: E402
from core.director import (  # noqa: E402
    DIRECTOR_HARD_MAX_CLIP_SEC,
    END_TAIL_BUFFER_SEC,
    END_TAIL_MAX_SEC,
    END_TAIL_MIN_SEC,
    START_PRE_ROLL_SEC,
    _align_cues_to_snapped_window,
    _ends_on_trailing_connector,
    _parse_and_validate_chunk_response,
    analyze_audio_energy_curve,
    chunk_transcript,
    deduplicate_and_rank_clips,
    detect_laugh_peaks,
    generate_clip_manifest,
    snap_clip_to_word_boundaries,
)
from core.ingest import build_job_id, extract_audio_wav, probe_video_metadata  # noqa: E402
from core.models import BRollCut, ClipManifest, ClipPlan, SFXCue  # noqa: E402
from core.renderer import compute_dynamic_crf  # noqa: E402
from core.transcribe import (  # noqa: E402
    TranscriptResult,
    TranscriptSegment,
    WordTimestamp,
    load_wav_as_float32,
    save_transcript_cache,
    transcribe_audio,
)


def _build_word_stream(sentences: list[tuple[float, str, float]]) -> tuple[list[TranscriptSegment], list[WordTimestamp]]:
    """Build deterministic word-level segments from (start_sec, text, word_dur)."""
    segments: list[TranscriptSegment] = []
    all_words: list[WordTimestamp] = []
    for idx, (seg_start, text, word_dur) in enumerate(sentences):
        tokens = text.split()
        words: list[WordTimestamp] = []
        cursor = seg_start
        for tok in tokens:
            w_start = round(cursor, 3)
            w_end = round(cursor + word_dur, 3)
            wt = WordTimestamp(word=tok, start=w_start, end=w_end, probability=0.98)
            words.append(wt)
            all_words.append(wt)
            cursor = round(w_end + 0.08, 3)
        segments.append(
            TranscriptSegment(
                id=idx,
                start=words[0].start,
                end=words[-1].end,
                text=text,
                words=words,
            )
        )
    return segments, all_words


def test_imports_and_requirements() -> None:
    import core.director  # noqa: F401
    import core.ingest  # noqa: F401
    import core.transcribe  # noqa: F401
    import run_pipeline  # noqa: F401

    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("google-genai", "groq", "yt-dlp", "pydantic", "rich"):
        assert pkg in req_text, f"Missing '{pkg}' in requirements.txt"

    # Verify deterministic job_id works for both URLs and local paths
    yt_job = build_job_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert yt_job.startswith("yt_dQw4w9WgXcQ_".lower()), f"Unexpected job_id: {yt_job}"
    print("[PASS] Imports, requirements.txt, and job_id generation verified.")


def test_word_boundary_snapping() -> None:
    sentences = [
        (0.0, "Most founders waste months building features nobody asked for.", 0.42),
        (5.2, "Here is the exact distribution system that changed everything.", 0.45),
        (10.8, "First you turn one podcast episode into five vertical clips.", 0.46),
        (16.5, "Second you add stock b-roll cuts every six seconds for retention.", 0.45),
        (22.9, "Third you auto-duck background music under every spoken word.", 0.48),
        (29.0, "Within thirty days organic views jumped ten times without ads.", 0.48),
        (35.2, "That single workflow replaced three hours of manual editing daily.", 0.48),
        (42.0, "Stop chasing perfection and ship your distribution engine today.", 0.48),
    ]
    segments, words = _build_word_stream(sentences)
    total_dur = words[-1].end + 0.5

    # Pick mid-sentence start (5.38s) and end (36.10s) and confirm v2 silence/sentence snapping + buffers
    snapped_start, snapped_end = snap_clip_to_word_boundaries(
        start_sec=5.38,
        end_sec=36.10,
        words=words,
        min_duration_sec=30.0,
        max_duration_sec=115.0,
        source_duration_sec=total_dur,
    )
    # Must snap start to sentence start (5.200s) minus 0.20s pre-roll (5.000s)
    assert snapped_start <= 5.200 and abs((5.200 - snapped_start) - START_PRE_ROLL_SEC) < 0.015, (
        f"Unexpected pre-roll start: {snapped_start}"
    )
    # Must extend end past mid-sentence 36.10s to complete sentence end + tail buffer
    assert snapped_end >= 36.10, f"Expected end to extend past mid-sentence cut, got {snapped_end}"
    assert 30.0 <= (snapped_end - snapped_start) <= 115.0

    # Too-short window must auto-expand cleanly to >= 30s along sentence boundaries
    short_s, short_e = snap_clip_to_word_boundaries(
        start_sec=5.2,
        end_sec=12.0,
        words=words,
        min_duration_sec=30.0,
        max_duration_sec=115.0,
        source_duration_sec=total_dur,
    )
    assert (short_e - short_s) >= 30.0, f"Expected >=30s, got {short_e - short_s:.2f}s"
    assert short_e <= total_dur
    print(
        f"[PASS] Word-boundary & pre-roll/tail snapping verified "
        f"(snapped={snapped_start:.3f}s-{snapped_end:.3f}s, "
        f"expanded={short_s:.3f}s-{short_e:.3f}s)."
    )


def test_mid_sentence_silence_snapping_and_broll_guards() -> None:
    # Build a comedy clip transcript with an explicit silence gap (>=0.35s) and punchline finishing +2.6s after target end.
    sentences = [
        (0.0, "Intro filler talking about traffic in Mumbai", 0.35),
        # Silence gap of >0.45s before hook sentence starts at 4.0s
        (4.0, "Bro my manager told me we are like a family.", 0.38),
        (9.2, "So I asked him for a twenty percent raise yesterday.", 0.38),
        (14.5, "He stared at his coffee mug for ten full seconds.", 0.38),
        (20.0, "Then he looked up and slowly nodded like a monk.", 0.38),
        (25.6, "And then he literally transferred me to his uncle's startup", 0.38),
        # Note: sentence finishes WITHOUT trailing punctuation, followed by 0.6s pause before next thought
        (31.2, "to work on weekends for exposure.", 0.38),
        # Next sentence starts after 0.70s silence gap at 35.8s
        (35.8, "Okay moving on to the next listener question.", 0.38),
    ]
    _segs, words = _build_word_stream(sentences)
    total_dur = words[-1].end + 1.0

    # Deliberately request MID-SENTENCE start (6.2s) and MID-PUNCHLINE end (32.2s)
    snapped_s, snapped_e = snap_clip_to_word_boundaries(
        start_sec=6.2,
        end_sec=32.2,
        words=words,
        min_duration_sec=30.0,
        max_duration_sec=115.0,
        source_duration_sec=total_dur,
    )
    # Start must snap back to hook sentence start (4.0s) minus 0.20s pre-roll = 3.80s
    assert abs(snapped_s - (4.0 - START_PRE_ROLL_SEC)) < 0.05, (
        f"Expected start ~{4.0 - START_PRE_ROLL_SEC:.2f}s (sentence start - {START_PRE_ROLL_SEC:.2f}s), got {snapped_s}"
    )
    # End must extend past mid-punchline 32.2s to the end of "exposure." + 1.2s reaction tail (clamped before 35.8s)!
    exposure_word = next(w for w in words if w.word == "exposure.")
    expected_end = round(exposure_word.end + END_TAIL_BUFFER_SEC, 3)
    assert snapped_e > 32.2, f"Expected end to extend past mid-punchline 32.2s, got {snapped_e}"
    assert abs(snapped_e - expected_end) < 0.05, (
        f"Expected punchline end ~{expected_end:.3f}s, got {snapped_e:.3f}s"
    )

    # Verify punchline-safe B-roll guardrails (forbidden in first 3s & last 6s, max 3 cuts, 2-3s each)
    raw_broll = [
        {"start_offset": 1.0, "duration": 2.5, "search_query": "traffic jam cars"},       # FORBIDDEN (hook)
        {"start_offset": 6.5, "duration": 5.5, "search_query": "coffee mug desk"},        # Clamped -> 3.0s
        {"start_offset": 12.0, "duration": 1.2, "search_query": "office laptop typing"},  # Clamped -> 2.0s
        {"start_offset": 18.0, "duration": 2.5, "search_query": "stressed worker desk"},  # Kept (#3)
        {"start_offset": 22.0, "duration": 2.5, "search_query": "extra fourth cut"},      # Dropped (max 3)
        {"start_offset": 29.0, "duration": 2.5, "search_query": "laughing crowd club"},   # FORBIDDEN (punchline)
    ]
    cleaned_broll, _sfx = _align_cues_to_snapped_window(
        raw_broll=raw_broll,
        raw_sfx=[],
        orig_start=snapped_s,
        snapped_start=snapped_s,
        snapped_duration=33.0,
    )
    assert len(cleaned_broll) == 3, f"Expected 3 safe cuts, got {len(cleaned_broll)}: {cleaned_broll}"
    for cut in cleaned_broll:
        assert cut.start_offset >= 3.0, f"Hook safe zone violated: {cut}"
        assert (cut.start_offset + cut.duration) <= (33.0 - 6.0), f"Punchline zone violated: {cut}"
        assert 2.0 <= cut.duration <= 3.0, f"B-roll duration out of [2.0, 3.0]: {cut}"

    print(
        f"[PASS] v2 silence/punchline snapping + B-roll safe zones verified "
        f"(start={snapped_s:.3f}s, end={snapped_e:.3f}s, safe_broll={len(cleaned_broll)})."
    )


def test_long_transcript_chunking_and_dedup() -> None:
    # Build a synthetic 2.5-hour (9000s) transcript with 15-second segments
    segments: list[TranscriptSegment] = []
    for i in range(600):
        s_start = round(i * 15.0, 3)
        s_end = round(s_start + 14.0, 3)
        segments.append(
            TranscriptSegment(
                id=i,
                start=s_start,
                end=s_end,
                text=f"Segment {i} discussing scaling systems and viral hooks.",
                words=[
                    WordTimestamp(word="Segment", start=s_start, end=s_start + 0.5),
                    WordTimestamp(word=str(i), start=s_start + 0.6, end=s_start + 1.0),
                ],
            )
        )
    long_tx = TranscriptResult(
        language="en",
        language_probability=0.99,
        duration_sec=9000.0,
        segments=segments,
    )
    chunks = chunk_transcript(long_tx, chunk_duration_sec=1200.0, overlap_sec=120.0)
    assert len(chunks) >= 8, f"Expected >=8 chunks for 2.5h video, got {len(chunks)}"
    assert chunks[0].start_sec == 0.0
    assert chunks[-1].end_sec == 9000.0
    for prev, curr in zip(chunks, chunks[1:]):
        assert curr.start_sec < prev.end_sec, "Chunks must overlap with zero gaps"

    # Deduplication + virality ranking test
    candidates = [
        ClipPlan(
            clip_id="a",
            start_sec=100.0,
            end_sec=150.0,
            virality_score=84,
            hook_title="First Overlap Winner",
            caption_text="Clip A caption text.",
            bgm_mood="intense",
            broll_cuts=[BRollCut(start_offset=5.0, duration=3.0, search_query="server room")],
            sfx_cues=[SFXCue(timestamp_offset=4.9, sfx_type="whoosh", volume_db=-9.0)],
        ),
        ClipPlan(
            clip_id="b",
            start_sec=108.0,
            end_sec=155.0,  # Heavy overlap with 'a', lower score -> dropped
            virality_score=76,
            hook_title="Lower Overlapping Duplicate",
            caption_text="Clip B caption text.",
            bgm_mood="intense",
        ),
        ClipPlan(
            clip_id="c",
            start_sec=1060.0,
            end_sec=1110.0,  # In overlap boundary zone, distinct winner
            virality_score=95,
            hook_title="Top Viral Breakthrough Moment",
            caption_text="Clip C caption text.",
            bgm_mood="motivational",
        ),
        ClipPlan(
            clip_id="d",
            start_sec=3500.0,
            end_sec=3545.0,
            virality_score=89,
            hook_title="Automation Blueprint Revealed",
            caption_text="Clip D caption text.",
            bgm_mood="podcast",
        ),
    ]
    selected = deduplicate_and_rank_clips(candidates, max_clips=3)
    assert len(selected) == 3
    scores = [c.virality_score for c in selected]
    assert scores == [95, 89, 84], f"Unexpected ranked scores: {scores}"
    assert selected[0].clip_id.startswith("clip_01_")
    print(
        f"[PASS] Chunking & deduplication verified "
        f"(chunks={len(chunks)} across 9000s, ranked_scores={scores})."
    )


def test_cache_and_ffmpeg_space_paths() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        space_dir = Path(tmp) / "clipforge space test"
        space_dir.mkdir(parents=True, exist_ok=True)
        cache_file = space_dir / "transcript.json"
        dummy_audio = space_dir / "audio.wav"
        dummy_audio.write_bytes(b"placeholder")

        segs, words = _build_word_stream([(0.0, "Hello world cache check.", 0.4)])
        sample_tx = TranscriptResult(
            language="en",
            language_probability=0.99,
            duration_sec=words[-1].end,
            model_used="mock",
            device_used="cpu",
            compute_type_used="int8",
            segments=segs,
        )
        save_transcript_cache(sample_tx, cache_file)
        loaded = transcribe_audio(audio_path=dummy_audio, cache_path=cache_file, use_cache=True)
        assert loaded.language == "en"
        assert len(loaded.words) == 4
        assert "start" in cache_file.read_text(encoding="utf-8")

        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            test_mp4 = space_dir / "sample input.mp4"
            out_wav = space_dir / "extracted audio.wav"
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=1:size=320x180:rate=25",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(test_mp4),
                ],
                check=True,
                capture_output=True,
            )
            meta = probe_video_metadata(test_mp4)
            assert meta["width"] == 320 and meta["height"] == 180 and meta["duration_sec"] > 0.5
            wav_path = extract_audio_wav(test_mp4, out_wav, sample_rate=16000)
            assert wav_path.is_file() and wav_path.stat().st_size > 1000
            print("[PASS] Transcript cache + FFmpeg/ffprobe space-path test verified.")
        else:
            print("[PASS] Transcript cache verified (ffmpeg not on PATH; skipped WAV test).")


def test_wav_to_float32_loader() -> None:
    import wave

    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        space_dir = Path(tmp) / "clipforge wav test"
        space_dir.mkdir(parents=True, exist_ok=True)
        mono_wav = space_dir / "mono 16k.wav"

        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        tone = (np.sin(2.0 * np.pi * 440.0 * t) * 0.5 * 32767.0).astype("<i2")
        with wave.open(str(mono_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(tone.tobytes())

        arr = load_wav_as_float32(mono_wav, target_sample_rate=16000)
        assert arr.ndim == 1 and arr.dtype == np.float32
        assert arr.shape[0] == 16000
        assert float(arr.min()) >= -1.0 and float(arr.max()) <= 1.0
        assert float(np.sqrt(np.mean(arr ** 2))) > 0.3

        # Also test stereo 44.1kHz WAV transparent FFmpeg resampling fallback
        if shutil.which("ffmpeg"):
            stereo_wav = space_dir / "stereo 44k.wav"
            sr2 = 44100
            t2 = np.linspace(0.0, 1.0, sr2, endpoint=False)
            tone2 = (np.sin(2.0 * np.pi * 440.0 * t2) * 0.4 * 32767.0).astype("<i2")
            stereo_pcm = np.stack([tone2, tone2], axis=1)
            with wave.open(str(stereo_wav), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr2)
                wf.writeframes(stereo_pcm.tobytes())

            arr2 = load_wav_as_float32(stereo_wav, target_sample_rate=16000)
            assert arr2.ndim == 1 and arr2.dtype == np.float32
            assert 15900 <= arr2.shape[0] <= 16100
            assert float(arr2.min()) >= -1.0 and float(arr2.max()) <= 1.0

    print("[PASS] WAV-to-float32 NumPy loader verified (direct 16k mono + 44.1k stereo resample).")


def test_live_gemini_director() -> None:
    settings = get_settings(reload=True)
    if not is_configured_value(settings.gemini_api_key):
        print("[SKIP] Live Gemini test skipped: GEMINI_API_KEY missing or placeholder.")
        return

    # Realistic ~72-second Hinglish/English podcast transcript to test English B-roll keywords!
    sentences = [
        (0.0, "Bhai agar tum aaj bhi sirf code likh rahe ho bina distribution ke, toh product invisible rahega.", 0.44),
        (8.6, "Ninety percent solo founders spend six months building an app that gets zero users.", 0.45),
        (16.2, "Lekin ek smart system se tum ek single podcast ko paanch viral shorts mein convert kar sakte ho.", 0.44),
        (26.0, "Step one: use AI to catch the exact hook and cut dead silence automatically.", 0.46),
        (34.5, "Step two: har paanch se aath second mein stock b-roll aur fast captions lagao taaki retention drop na ho.", 0.44),
        (46.2, "Step three: add sidechain ducked background music and subtle whoosh sound effects on transitions.", 0.46),
        (55.4, "Within thirty days ek naye channel par organic views ten X tak grow ho gaye bina ek rupee ads ke.", 0.43),
        (66.5, "Stop editing manually and automate your content flywheel starting today.", 0.46),
    ]
    segments, words = _build_word_stream(sentences)
    source_duration = round(words[-1].end + 0.5, 3)
    sample_tx = TranscriptResult(
        language="hi",
        language_probability=0.92,
        duration_sec=source_duration,
        segments=segments,
        words=words,
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_manifest = Path(tmp) / "clip_manifest.json"
        manifest = generate_clip_manifest(
            transcript=sample_tx,
            source_url="https://www.youtube.com/watch?v=test_phase2_demo",
            source_title="How Solo Founders Automate Distribution (Hinglish)",
            source_duration_sec=source_duration,
            max_clips=2,
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            output_path=out_manifest,
        )
        # Re-validate persisted JSON from disk strictly against ClipManifest
        reloaded = ClipManifest.model_validate_json(out_manifest.read_text(encoding="utf-8"))
        assert len(reloaded.clips) >= 1
        word_starts = {w.start for w in words}
        word_ends = {w.end for w in words}

        for clip in reloaded.clips:
            assert 30.0 <= (clip.duration_sec or 0.0) <= 115.0
            assert len(clip.hook_title.split()) <= 8
            assert len(clip.broll_cuts) <= 3, f"Expected max 3 safe B-roll cuts, got {len(clip.broll_cuts)}"
            # Check B-roll search queries are ASCII English keywords inside safe zones
            for cut in clip.broll_cuts:
                assert cut.search_query.isascii(), f"Non-English B-roll query: {cut.search_query}"
                assert 2.0 <= cut.duration <= 3.0
                assert cut.start_offset >= 3.0
                assert (cut.start_offset + cut.duration) <= ((clip.duration_sec or 0.0) - 6.0)

        top = reloaded.clips[0]
        print(
            f"[PASS] Live Gemini Director verified ({settings.gemini_model}) -> "
            f"{len(reloaded.clips)} clip(s) | Top: {top.duration_sec:.1f}s, "
            f"score={top.virality_score}/100, hook='{top.hook_title}', "
            f"broll={len(top.broll_cuts)}, sfx={len(top.sfx_cues)}"
        )
        sample_queries = [c.search_query for c in top.broll_cuts[:4]]
        print(f"       Sample English B-roll queries: {sample_queries}")


def test_segment_id_laugh_peaks_audio_mix_and_dynamic_crf() -> None:
    import wave

    import numpy as np

    sentences = [
        (0.0, "Wait let me tell you a wild airport story.", 0.36),
        (5.0, "The security officer opened my tiny backpack yesterday.", 0.38),
        (11.0, "He pulled out four steel tiffins packed by mom.", 0.38),
        (17.0, "Then he looked at me very seriously and asked.", 0.38),
        (23.0, "Is this a carry on bag or a wedding buffet.", 0.38),
        (29.0, "I told him even terrorists fear my mom's achar!", 0.38),
        # 2.9s pause after S006 (ends ~32.6s -> S007 starts at 35.5s) containing crowd laughter!
        (35.5, "Okay next joke about Delhi traffic.", 0.38),
    ]
    segs, words = _build_word_stream(sentences)
    total_dur = words[-1].end + 1.0
    punch_end = segs[5].end

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wav_path = tmp_path / "comedy_rms.wav"
        sr = 16000
        n = int(sr * total_dur)
        t = np.linspace(0.0, total_dur, n, endpoint=False)
        sig = np.zeros(n, dtype=np.float32)

        # Baseline speech energy during spoken segments
        for seg in segs:
            mask = (t >= seg.start) & (t <= seg.end)
            sig[mask] = 0.18 * np.sin(2.0 * np.pi * 220.0 * t[mask])

        # Crowd laughter spike during [punch_end + 0.1s, punch_end + 1.95s]
        laugh_mask = (t >= punch_end + 0.10) & (t <= punch_end + 1.95)
        sig[laugh_mask] = 0.30 * np.sin(2.0 * np.pi * 520.0 * t[laugh_mask])

        pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        energy = analyze_audio_energy_curve(wav_path)
        assert energy is not None, "Expected valid RMS curve"
        labels = [f"S{i:03d}" for i in range(1, len(segs) + 1)]
        peaks = detect_laugh_peaks(segs, energy, segment_labels=labels)
        assert "S006" in peaks, f"Expected S006 laugh peak, got {peaks}"
        assert "S001" not in peaks and "S002" not in peaks, f"Unexpected false laugh peaks: {peaks}"

        tx = TranscriptResult(
            language="en",
            duration_sec=total_dur,
            segments=segs,
            words=words,
        )
        chunks = chunk_transcript(tx, laugh_peak_labels=peaks)
        rendered_prompt = chunks[0].render_prompt_text()
        assert "[S001 |" in rendered_prompt and "[LAUGH_PEAK]" in rendered_prompt

        # Verify segment-ID resolution, reaction tail extension into laugh peak,
        # legacy float fallback, and detailed rejection counting.
        assert _ends_on_trailing_connector("And then he said aur phir")
        assert _ends_on_trailing_connector("toh...")
        assert not _ends_on_trailing_connector("Is this a wedding buffet!")

        payload = json.dumps(
            {
                "exhausted": False,
                "clips": [
                    {
                        "start_segment_id": "S001",
                        "end_segment_id": "S006",
                        "hook_summary": "Cold open airport tiffin bag story.",
                        "payoff_check": "Complete setup to mom achar punchline + laugh peak.",
                        "virality_score": 92,
                        "hook_title": "Airport Security Found Mom Tiffin Pack",
                        "caption_text": "Every Indian traveler relates to this moment.",
                        "hashtags": ["#standup", "#comedy", "#reels"],
                        "mood": "comedy",
                        "bgm_mood": "comedy",
                        "broll_cuts": [
                            {"start_offset": 6.0, "duration": 2.5, "search_query": "airport security bag", "transition": "crossfade"}
                        ],
                        "sfx_cues": [],
                        "reasoning": "Strong relatable premise and clean punchline.",
                    },
                    {
                        # Invalid segment ID -> must be rejected & counted
                        "start_segment_id": "S999",
                        "end_segment_id": "S999",
                        "hook_summary": "Bad ID",
                        "payoff_check": "N/A",
                        "virality_score": 50,
                        "hook_title": "Bad Segment Id Clip",
                        "caption_text": "Should fail.",
                        "hashtags": ["#fail"],
                        "mood": "comedy",
                        "bgm_mood": "comedy",
                        "broll_cuts": [],
                        "sfx_cues": [],
                        "reasoning": "Bad id test.",
                    },
                    {
                        # Legacy raw float fallback (must still parse cleanly)
                        "start_sec": 0.0,
                        "end_sec": 32.0,
                        "virality_score": 80,
                        "hook_title": "Legacy Float Timestamp Fallback Works",
                        "caption_text": "Backward compatibility check.",
                        "hashtags": ["#comedy", "#shorts"],
                        "mood": "comedy",
                        "bgm_mood": "comedy",
                        "broll_cuts": [],
                        "sfx_cues": [],
                        "reasoning": "Legacy fallback.",
                    },
                    {
                        # Too short (S001..S002 ~9s < 28s) -> must be rejected as duration_out_of_range
                        "start_segment_id": "S001",
                        "end_segment_id": "S002",
                        "hook_summary": "Too short",
                        "payoff_check": "Incomplete",
                        "virality_score": 60,
                        "hook_title": "Too Short Clip Here",
                        "caption_text": "Should reject for duration.",
                        "hashtags": ["#short"],
                        "mood": "comedy",
                        "bgm_mood": "comedy",
                        "broll_cuts": [],
                        "sfx_cues": [],
                        "reasoning": "Short test.",
                    },
                ],
            }
        )
        counts: Counter[str] = Counter()
        baseline = float(np.median([0.18]))
        valid_clips, _exh, proposed = _parse_and_validate_chunk_response(
            raw_text=payload,
            chunk_words=words,
            source_duration_sec=total_dur,
            min_clip_sec=28.0,
            chunk=chunks[0],
            max_clip_sec=DIRECTOR_HARD_MAX_CLIP_SEC,
            energy_curve=energy,
            baseline_rms=baseline,
            rejection_counts=counts,
        )
        assert proposed == 4
        assert len(valid_clips) == 2, f"Expected 2 valid clips, got {len(valid_clips)}"
        assert counts["invalid_segment_id"] == 1
        assert counts["duration_out_of_range"] == 1

        seg_clip = valid_clips[0]
        assert seg_clip.start_sec == 0.0
        # Tail must extend past min 1.2s to cover the 1.95s laugh burst, without passing 35.5 - 0.04
        assert (punch_end + END_TAIL_MIN_SEC) <= seg_clip.end_sec <= min(punch_end + END_TAIL_MAX_SEC, 35.46), (
            f"Unexpected reaction tail end={seg_clip.end_sec:.3f} (punch_end={punch_end:.3f})"
        )
        assert "Hook:" in seg_clip.reasoning and "Payoff:" in seg_clip.reasoning

        # Audio mixer fade/volume/opening-SFX checks
        fade_in, fade_out = _compute_bgm_fade_durations(35.0)
        assert fade_in == 0.30 and 0.80 <= fade_out <= 1.20
        assert _compute_effective_bgm_volume_db("comedy", -16.0) == -18.0
        assert _compute_effective_bgm_volume_db("energetic", -14.0) == -16.0
        empty_sfx = tmp_path / "empty_sfx"
        empty_sfx.mkdir()
        assert _resolve_opening_sfx_hook([], empty_sfx) is None
        pop_sfx = tmp_path / "pop_sfx"
        pop_sfx.mkdir()
        (pop_sfx / "pop.wav").write_bytes(b"RIFF")
        hook = _resolve_opening_sfx_hook([], pop_sfx)
        assert hook is not None and hook[0].timestamp_offset == 0.0 and hook[0].volume_db == -16.0
        assert _resolve_opening_sfx_hook([SFXCue(timestamp_offset=0.1, sfx_type="boom", volume_db=-8.0)], pop_sfx) is None

        # Dynamic CRF checks for <=45 MB longer clips
        assert compute_dynamic_crf(35.0) == 23
        assert compute_dynamic_crf(65.0) == 25
        assert compute_dynamic_crf(85.0) == 26

    print(
        f"[PASS] Segment-ID selection, RMS laugh peaks ({sorted(peaks)}), dynamic reaction tail, "
        f"rejection breakdown ({dict(counts)}), comedy audio mix helpers, and dynamic CRF verified."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ClipForge-OS Phase 2 verification tests.")
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Run live Gemini structured JSON director test using GEMINI_API_KEY from .env.",
    )
    args = parser.parse_args(argv)

    print("=" * 72)
    print("ClipForge-OS Phase 2 Verification Suite")
    print("=" * 72)
    test_imports_and_requirements()
    test_word_boundary_snapping()
    test_mid_sentence_silence_snapping_and_broll_guards()
    test_segment_id_laugh_peaks_audio_mix_and_dynamic_crf()
    test_long_transcript_chunking_and_dedup()
    test_cache_and_ffmpeg_space_paths()
    test_wav_to_float32_loader()
    if args.live_gemini:
        test_live_gemini_director()
    else:
        print("[SKIP] Live Gemini test not requested (pass --live-gemini to enable).")
    print("=" * 72)
    print("All requested Phase 2 checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
