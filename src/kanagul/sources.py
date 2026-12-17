"""Input expansion, matching files, lyrics text reading and published pairing."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

from kanagul.models import Flag, FlagReason, TrackKind

MEDIA_EXTS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf",
}  # fmt: skip

_GLOB_CHARS = set("*?[")


class InputError(Exception):
    """An input path does not exist or matches nothing."""


class TextFileError(Exception):
    """A text file could not be read; the message names the file."""


@dataclass
class Sidecars:
    lyrics: Path | None
    translation: Path | None
    roman: Path | None


def _is_media(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in MEDIA_EXTS


def expand_inputs(args: list[str]) -> list[Path]:
    found: dict[str, Path] = {}
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            matches = [c for c in p.iterdir() if _is_media(c)]
        elif p.exists():
            matches = [p]
        elif _GLOB_CHARS & set(arg):
            matches = [Path(m) for m in glob.glob(arg) if _is_media(Path(m))]
            if not matches:
                raise InputError(f"no media files match: {arg}")
        else:
            raise InputError(f"not found: {arg}")
        for m in matches:
            found.setdefault(os.path.normcase(os.path.abspath(m)), m)
    return sorted(found.values(), key=lambda m: (m.name.casefold(), str(m).casefold()))


def _find_ci(media: Path, suffix: str) -> Path | None:
    """Find media.stem + suffix in the same folder, ignoring case."""
    want = (media.stem + suffix).casefold()
    try:
        for c in media.parent.iterdir():
            if c.name.casefold() == want and c.is_file():
                return c
    except OSError:
        return None
    return None


def find_sidecars(media: Path) -> Sidecars:
    lyrics = _find_ci(media, ".lrc") or _find_ci(media, ".txt")
    return Sidecars(lyrics, _find_ci(media, ".en.txt"), _find_ci(media, ".roman.txt"))


def read_lines(path: Path) -> list[str]:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise TextFileError(f"{path.name}: not UTF-8 text") from e
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line]


def pair_published(
    lines: list[str] | None, expected: int, track: TrackKind, source_name: str
) -> tuple[list[str] | None, Flag | None]:
    if lines is None or len(lines) == expected:
        return lines, None
    detail = f"{source_name}: {len(lines)} lines, expected {expected}"
    return None, Flag(0.0, track, FlagReason.PUBLISHED_IGNORED, "", detail)
