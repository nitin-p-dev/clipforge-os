"""Phase 3 styled .ass karaoke subtitle, viral hook banner, and watermark generator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.models import CaptionStyle
from core.transcribe import WordTimestamp

_PUNCT_BREAK_CHARS = (".", "?", "!", ",", ";", ":", "\u0964")


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100.0))
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    """Escape characters with special meaning inside ASS override blocks."""
    return (
        text.replace("\\", "\\\\")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\r", "")
        .replace("\n", "\\N")
    )


def _resolve_caption_font(fonts_dir: Optional[Path], requested_font: str) -> str:
    """Prefer custom font inside assets/fonts/, else verify a crisp bold fallback."""
    if fonts_dir is not None and fonts_dir.is_dir():
        custom = sorted(
            p
            for p in fonts_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".ttf", ".otf"}
        )
        if custom:
            # Return requested font when filename loosely matches, else clean stem
            stem = custom[0].stem.replace("-", " ").replace("_", " ").strip()
            return stem or requested_font

    if Path(r"C:\Windows\Fonts\arialbd.ttf").is_file():
        return "Arial"
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf").is_file():
        return "DejaVu Sans"
    return requested_font


def _chunk_words(
    words: list[WordTimestamp],
    max_words_per_chunk: int = 3,
    max_chars_per_chunk: int = 18,
    max_gap_sec: float = 0.55,
) -> list[list[WordTimestamp]]:
    """Group words into snappy 2-3 word chunks (~18 chars max) for mobile readability."""
    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    current_chars = 0
    limit_words = max(1, min(3, max_words_per_chunk))

    for word in words:
        token = word.word.strip()
        if not token:
            continue
        added_len = len(token) + (1 if current else 0)
        pause = (word.start - current[-1].end) if current else 0.0

        should_break = False
        if current:
            if len(current) >= limit_words:
                should_break = True
            elif current_chars + added_len > max_chars_per_chunk:
                should_break = True
            elif pause > max_gap_sec:
                should_break = True

        if should_break:
            chunks.append(current)
            current = []
            current_chars = 0

        current.append(word)
        current_chars += len(token) + (1 if len(current) > 1 else 0)

        if token.endswith(_PUNCT_BREAK_CHARS):
            chunks.append(current)
            current = []
            current_chars = 0

    if current:
        chunks.append(current)
    return chunks


def _wrap_hook_title(title: str, max_chars_per_line: int = 22) -> str:
    """Wrap hook banner text into up to 2 balanced lines for top-center display."""
    words = " ".join(title.split()).upper().split()
    if not words:
        return ""
    if len(" ".join(words)) <= max_chars_per_line or len(words) <= 2:
        return " ".join(words)

    best_split = 1
    best_diff = 10_000
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        diff = abs(len(left) - len(right))
        if diff < best_diff:
            best_diff = diff
            best_split = i
    return f"{' '.join(words[:best_split])}\\N{' '.join(words[best_split:])}"


def generate_ass_subtitles(
    words: list[WordTimestamp],
    clip_start_sec: float,
    clip_end_sec: float,
    output_ass_path: Path,
    style: CaptionStyle,
    hook_title: Optional[str] = None,
    watermark_text: str = "",
    canvas_width: int = 1080,
    canvas_height: int = 1920,
    hook_banner_duration_sec: float = 3.0,
    fonts_dir: Optional[Path] = None,
) -> Path:
    """Generate a styled .ass script with active-word karaoke pop, hook banner, and watermark."""
    if clip_end_sec <= clip_start_sec:
        raise ValueError("clip_end_sec must be strictly greater than clip_start_sec.")

    clip_duration = clip_end_sec - clip_start_sec
    font_name = _resolve_caption_font(fonts_dir, style.font_name)

    # Slice word timestamps to [clip_start_sec, clip_end_sec] and shift relative to 0.0s
    rel_words: list[WordTimestamp] = []
    for w in words:
        if w.end <= clip_start_sec or w.start >= clip_end_sec:
            continue
        r_start = max(0.0, w.start - clip_start_sec)
        r_end = min(clip_duration, w.end - clip_start_sec)
        if r_end <= r_start:
            r_end = min(clip_duration, r_start + 0.08)
        token = w.word.strip()
        if token:
            rel_words.append(
                WordTimestamp(
                    word=token,
                    start=round(r_start, 3),
                    end=round(r_end, 3),
                    probability=w.probability,
                )
            )
    rel_words.sort(key=lambda w: (w.start, w.end))

    # Platform safe-zone margins (avoids right-side action icons & bottom caption bar)
    margin_l = 90
    margin_r = 155
    margin_v = style.margin_v

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {canvas_width}",
        f"PlayResY: {canvas_height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Karaoke,{font_name},{style.font_size},"
            f"{style.primary_color},{style.highlight_color},"
            f"{style.outline_color},&H80000000,"
            f"-1,0,0,0,100,100,1,0,1,{max(3.0, style.outline_width):.1f},"
            f"{max(1.5, style.shadow_depth):.1f},"
            f"{style.alignment},{margin_l},{margin_r},{margin_v},1"
        ),
        (
            f"Style: HookBanner,{font_name},{max(46, int(style.font_size * 0.84))},"
            f"&H00FFFFFF,&H0000FFFF,&H00121212,&H18000000,"
            f"-1,0,0,0,100,100,1,0,3,18.0,0.0,"
            f"8,75,75,185,1"
        ),
        (
            f"Style: Watermark,{font_name},28,"
            f"&H88FFFFFF,&H88FFFFFF,&H99000000,&H00000000,"
            f"-1,0,0,0,100,100,0.5,0,1,2.0,1.0,"
            f"7,54,54,90,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []

    # 1. Optional subtle brand watermark (full clip duration, safe top-left corner)
    clean_watermark = watermark_text.strip()
    if clean_watermark:
        events.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(clip_duration)},"
            f"Watermark,,0,0,0,,{_escape_ass_text(clean_watermark)}"
        )

    # 2. Top viral hook banner for first 3.0s (or configured duration)
    if hook_title and hook_title.strip() and hook_banner_duration_sec > 0.0:
        banner_end = min(clip_duration, hook_banner_duration_sec)
        wrapped_hook = _wrap_hook_title(hook_title.strip())
        if wrapped_hook:
            pop_prefix = r"{\fad(120,240)\fscx92\fscy92\t(0,140,\fscx100\fscy100)}"
            events.append(
                f"Dialogue: 3,{_format_ass_time(0.0)},{_format_ass_time(banner_end)},"
                f"HookBanner,,0,0,0,,{pop_prefix}{wrapped_hook}"
            )

    # 3. Dynamic word-by-word karaoke pop chunks
    chunks = _chunk_words(rel_words, max_words_per_chunk=style.max_words_per_line)
    hl_color = style.highlight_color
    prim_color = style.primary_color
    for chunk in chunks:
        display_tokens = [
            _escape_ass_text(w.word.upper() if style.uppercase else w.word)
            for w in chunk
        ]
        if style.karaoke_mode:
            for active_idx, word in enumerate(chunk):
                ev_start = word.start
                if active_idx + 1 < len(chunk):
                    ev_end = max(word.end, chunk[active_idx + 1].start)
                else:
                    ev_end = max(word.end, word.start + 0.12)
                ev_end = min(clip_duration, ev_end)
                if ev_end <= ev_start:
                    continue

                parts: list[str] = []
                for j, tok in enumerate(display_tokens):
                    if j == active_idx:
                        parts.append(
                            rf"{{\c{hl_color}&\fscx114\fscy114\t(0,90,\fscx100\fscy100)}}{tok}{{\c{prim_color}&\fscx100\fscy100}}"
                        )
                    else:
                        parts.append(tok)
                line_text = " ".join(parts)
                events.append(
                    f"Dialogue: 2,{_format_ass_time(ev_start)},{_format_ass_time(ev_end)},"
                    f"Karaoke,,0,0,0,,{line_text}"
                )
        else:
            c_start = chunk[0].start
            c_end = min(clip_duration, max(chunk[-1].end, c_start + 0.25))
            if c_end > c_start:
                events.append(
                    f"Dialogue: 2,{_format_ass_time(c_start)},{_format_ass_time(c_end)},"
                    f"Karaoke,,0,0,0,,{' '.join(display_tokens)}"
                )

    output_resolved = output_ass_path.resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)
    output_resolved.write_text("\n".join(header + events) + "\n", encoding="utf-8")
    return output_resolved
