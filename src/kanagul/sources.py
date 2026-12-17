"""Input expansion, matching files, lyrics text reading and published pairing."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

from kanagul.models import Flag, FlagReason, TrackKind
from kanagul.scripts import is_latin_only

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


def _read_text(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise TextFileError(f"{path.name}: not UTF-8 text") from e


def read_lines(path: Path) -> list[str]:
    lines = (line.strip() for line in _read_text(path).splitlines())
    return [line for line in lines if line]


@dataclass
class BilingualText:
    lyrics: list[str]
    translation: list[str]


def split_bilingual_txt(path: Path) -> BilingualText | None:
    """Split an interleaved (native line, English line) text file, or None if it isn't one."""
    blocks: list[list[str]] = [[]]
    for raw in _read_text(path).splitlines():
        line = raw.strip()
        if line:
            blocks[-1].append(line)
        elif blocks[-1]:
            blocks.append([])
    if not blocks[-1]:
        blocks.pop()
    if not blocks or any(len(b) % 2 for b in blocks):
        return None
    lyrics: list[str] = []
    translation: list[str] = []
    for block in blocks:
        for first, second in zip(block[::2], block[1::2]):
            if not is_latin_only(second):
                return None
            if is_latin_only(first) and first.casefold() != second.casefold():
                return None
            lyrics.append(first)
            translation.append(second)
    if all(is_latin_only(x) for x in lyrics):
        return None
    return BilingualText(lyrics, translation)


def pair_published(
    lines: list[str] | None, expected: int, track: TrackKind, source_name: str
) -> tuple[list[str] | None, Flag | None]:
    if lines is None or len(lines) == expected:
        return lines, None
    detail = f"{source_name}: {len(lines)} lines, expected {expected}"
    return None, Flag(0.0, track, FlagReason.PUBLISHED_IGNORED, "", detail)
