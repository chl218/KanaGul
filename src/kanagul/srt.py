"""SRT rendering and writing."""

import math
from pathlib import Path

from kanagul.models import Caption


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


def write_srt(path: Path, captions: list[Caption]) -> None:
    """Write captions to `path` as UTF-8 without BOM, keeping CRLF bytes as rendered."""
    path.write_text(render_srt(captions), encoding="utf-8", newline="")
