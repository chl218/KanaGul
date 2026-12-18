"""SRT rendering and writing."""

import math
import re
from pathlib import Path

from audio_tool.common.models import Caption
from audio_tool.common.text import has_words


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm, rounding milliseconds half-up."""
    total_ms = math.floor(seconds * 1000 + 0.5)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(captions: list[Caption]) -> str:
    """Render captions as SRT text with CRLF line endings, numbered from 1."""
    blocks = []
    for index, caption in enumerate(captions, start=1):
        text = caption.text.replace("\n", "\r\n")
        blocks.append(
            f"{index}\r\n"
            f"{format_timestamp(caption.start)} --> {format_timestamp(caption.end)}\r\n"
            f"{text}\r\n\r\n"
        )
    return "".join(blocks)


def write_srt(path: Path, captions: list[Caption], offset_s: float = 0.0) -> None:
    """Write captions to `path` as UTF-8 without BOM, keeping CRLF bytes as rendered.

    `offset_s` is added to every time at write time only (a Resolve timeline starts at 01:00:00).
    """
    if offset_s:
        captions = [Caption(c.start + offset_s, c.end + offset_s, c.text) for c in captions]
    path.write_text(render_srt(captions), encoding="utf-8", newline="")


def apply_lyric_marks(captions: list[Caption], style: str) -> list[Caption]:
    """Wrap each caption as a sung line: `notes` gives ♪ … ♪, `italic` gives <i>…</i>, `none` leaves it.
    A caption without words is not sung, so it is never marked."""
    before, after = {"notes": ("\u266a ", " \u266a"), "italic": ("<i>", "</i>")}.get(style, ("", ""))
    return [Caption(c.start, c.end, f"{before}{c.text}{after}") if has_words(c.text) else c for c in captions]


_TIMELINE_START = re.compile(r"(\d{1,2}):([0-5]\d):([0-5]\d)(?:\.(\d{1,3}))?")


def parse_timeline_start(text: str) -> float:
    """Parse `HH:MM:SS[.mmm]` or `0` to seconds. Frame timecodes (HH:MM:SS:FF) are refused:
    the frame rate is unknown, so the user must give seconds instead."""
    value = text.strip()
    if value == "0":
        return 0.0
    if re.fullmatch(r"\d{1,2}:\d{2}:\d{2}[:;]\d{2}", value):
        raise ValueError(f"'{text}' has a frame count and audio-tool does not know the frame rate; give seconds, as HH:MM:SS or HH:MM:SS.mmm")
    m = _TIMELINE_START.fullmatch(value)
    if m is None:
        raise ValueError(f"'{text}' is not HH:MM:SS, HH:MM:SS.mmm or 0")
    frac = m.group(4)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + (int(frac) / 10 ** len(frac) if frac else 0.0)


# A line of spaces where a blank line belongs: before a caption's number and time.
_SPACED_SEPARATOR = re.compile(r"(?m)^[^\S\n]+$(?=\s*\n[^\S\n]*(?:\d+[^\S\n]*\n[^\S\n]*)?\d+:\d{2}:\d{2}[,.]\d)")
_TIMING_LINE = re.compile(r"(?m)^\s*\d+:\d{2}:\d{2}[,.]\d+\s*-->")
_SRT_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})")


def _srt_seconds(text: str) -> float:
    m = _SRT_TIME.fullmatch(text.strip())
    if m is None:
        raise ValueError(f"bad SRT timestamp: {text!r}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4).ljust(3, "0")) / 1000


def parse_srt(text: str) -> list[Caption]:
    """Parse SRT text (CRLF or LF, optional BOM) back into captions. Position data after the
    end time, which some programs add, is ignored; multi-line text is joined with \\n."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = _SPACED_SEPARATOR.sub("", text).split("\n\n")
    out: list[Caption] = []
    for block in blocks:
        if not block.strip():
            continue
        lines = block.strip("\n").split("\n")
        if "-->" not in lines[0]:
            lines = lines[1:]  # the caption number
        if not lines or "-->" not in lines[0]:
            raise ValueError(f"SRT block without a timing line: {block[:40]!r}")
        if _TIMING_LINE.search("\n".join(lines[1:])):
            raise ValueError(f"no blank line between two SRT captions: {block[:40]!r}")
        start, end = lines[0].split("-->")
        out.append(Caption(_srt_seconds(start), _srt_seconds(end.split()[0] if end.split() else end), "\n".join(lines[1:])))
    return out
