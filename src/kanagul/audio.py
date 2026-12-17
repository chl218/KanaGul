"""ffmpeg / ffprobe wrappers. Always argument lists, never a shell."""

import subprocess
from pathlib import Path


class MediaError(Exception):
    """A media file could not be read or converted."""


def _tail(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", "replace").strip()[-300:]


def _ffprobe(src: Path, entries: str, *select: str) -> str:
    args = [
        "ffprobe", "-v", "error", *select, "-show_entries", entries,
        "-of", "default=noprint_wrappers=1:nokey=1", str(src),
    ]  # fmt: skip
    try:
        proc = subprocess.run(args, capture_output=True, check=False)
    except OSError as e:
        raise MediaError(f"{src.name}: cannot run ffprobe ({e})") from e
    if proc.returncode != 0:
        raise MediaError(f"{src.name}: ffprobe failed: {_tail(proc.stderr)}")
    return proc.stdout.decode("utf-8", "replace").strip()


def probe_duration(src: Path) -> float:
    """Duration in seconds of the first audio stream; MediaError if none or zero."""
    stream = _ffprobe(src, "stream=duration", "-select_streams", "a:0")
    if not stream:  # no audio stream at all (the container may still have a duration)
        raise MediaError(f"{src.name}: no audio stream")
    if stream == "N/A":  # stream reports no duration; use the container's
        stream = _ffprobe(src, "format=duration")
    try:
        seconds = float(stream)
    except ValueError:
        seconds = 0.0
    if seconds <= 0:
        raise MediaError(f"{src.name}: audio has zero or unknown duration")
    return seconds


def extract_audio(src: Path, dst: Path, rate: int, channels: int) -> Path:
    """Decode the first audio stream to 16-bit PCM WAV at the given rate."""
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-map", "0:a:0", "-vn",
        "-ac", str(channels), "-ar", str(rate), "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    try:
        proc = subprocess.run(args, capture_output=True, check=False)
    except OSError as e:
        raise MediaError(f"{src.name}: cannot run ffmpeg ({e})") from e
    if proc.returncode != 0:
        raise MediaError(f"{src.name}: ffmpeg failed: {_tail(proc.stderr)}")
    return dst
