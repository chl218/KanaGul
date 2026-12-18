"""Reading the text to translate (.srt, .lrc, .txt) and writing the English in the same format."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from audio_tool.common.config import LEAD_S, LINGER_S, MAX_CHARS_LATIN, MAX_LINES_DERIVED
from audio_tool.common.lrc import LrcLine, parse_lrc, render_lrc
from audio_tool.common.models import Caption, Lang
from audio_tool.common.naming import split_lang_suffix
from audio_tool.common.scripts import detect_text_language
from audio_tool.common.sources import (
    TextFileError,
    find_sidecars,
    read_lines,
    split_bilingual_txt,
    split_trilingual_txt,
    text_blocks,
)
from audio_tool.common.srt import apply_lyric_marks, format_timestamp, parse_srt, write_srt
from audio_tool.common.text import has_words, normalize_for_match, normalize_native, reads_as_english, unwrap_text, wrap_text
from audio_tool.translate.config import STANZA_GAP_S

# An SRT's gaps were shortened by the lead and the linger when it was written, and each end is
# rounded to a millisecond, so a raw gap of STANZA_GAP_S reads back as this much.
_SRT_STANZA_GAP_S = STANZA_GAP_S - LEAD_S - LINGER_S - 0.001


@dataclass
class Document:
    path: Path
    base: Path  # "<folder>/<name without language suffix>.srt": the key for find_sidecars
    fmt: Literal["srt", "lrc", "txt"]
    lang: Lang
    music: bool
    captions: list[Caption]  # native text on one line; a .txt has positions instead of times
    stanza_gap: float = STANZA_GAP_S
    lyric_lines: bool = False  # the captions are the lines of a lyrics file
    lyric_total: int = 0  # lines in those lyrics, which can be more than the captions
    embedded: list[str | None] | None = None  # this file's own English, one entry per caption
    stanza_sizes: list[int] = field(default_factory=list)  # txt only
    warnings: list[str] = field(default_factory=list)

    @property
    def mode(self) -> Literal["speech", "music"]:
        return "music" if self.music else "speech"


@dataclass
class Lyrics:
    captions: list[Caption]
    english: list[str | None] | None = None
    stanza_sizes: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ reading


def _read_lrc(path: Path) -> Lyrics:
    result = parse_lrc("\n".join(read_lines(path)), None)
    english = [t if (t := line.translation) and reads_as_english(t) else None for line in result.lines]
    other = sum(1 for line, e in zip(result.lines, english) if line.translation and e is None)
    if other:
        result.warnings.append(f"{path.name}: {other} translation lines ignored because they are not English")
    captions = [Caption(line.start, line.end, line.text) for line in result.lines]
    return Lyrics(captions, english if any(english) else None, [], result.warnings)


def _read_txt(path: Path) -> Lyrics:
    """Lyric lines at positions 1, 2, ...: a blank line skips one, which makes a gap of STANZA_GAP_S."""
    english: list[str | None] | None = None
    lines_per_lyric = 1
    if (pairs := split_bilingual_txt(path)) is not None:
        natives, english, lines_per_lyric = pairs.lyrics, list(pairs.translation), 2
    elif (triples := split_trilingual_txt(path)) is not None:
        natives, english, lines_per_lyric = triples.lyrics, list(triples.translation), 3
    else:
        natives = read_lines(path)
    sizes = [len(block) // lines_per_lyric for block in text_blocks(path)]
    captions = []
    position, texts = 0.0, iter(natives)
    for size in sizes:
        for _ in range(size):
            position += 1
            captions.append(Caption(position, position, next(texts)))
        position += 1
    return Lyrics(captions, english, sizes)


def read_lyrics(path: Path) -> Lyrics:
    """The lyric lines of a .lrc or .txt file, and any English lines it holds."""
    return _read_lrc(path) if path.suffix.lower() == ".lrc" else _read_txt(path)


def _same_lines(captions: list[Caption], lyrics: Lyrics, lang: Lang, may_stop_early: bool) -> bool:
    """True if the captions are the lyrics' lines in order. Transcribe drops .lrc lines past
    the end of the audio, so an SRT made from one may stop early."""
    ours = [normalize_for_match(c.text) for c in captions]
    theirs = [normalize_for_match(normalize_native(c.text, lang)) for c in lyrics.captions]
    if len(ours) != len(theirs) and not (may_stop_early and len(ours) < len(theirs)):
        return False
    return ours == theirs[: len(ours)]


def read_document(path: Path, *, lang: Lang | None, music: bool) -> Document:
    """Read a .srt, .lrc or .txt file. Errors name the file."""
    name, named_lang = split_lang_suffix(path.stem)
    base = path.with_name(f"{name}.srt")
    fmt = path.suffix.lower().removeprefix(".")
    if fmt == "srt":
        try:
            captions = parse_srt("\n".join(_raw_lines(path)))
        except ValueError as e:
            raise TextFileError(f"{path.name}: {e}") from e
    else:
        lyrics = read_lyrics(path)
        captions = lyrics.captions
    if not captions:
        raise TextFileError(f"{path.name}: nothing to translate in it")
    lang = lang or named_lang or detect_text_language("\n".join(c.text for c in captions))

    if fmt != "srt":
        captions = [Caption(c.start, c.end, normalize_native(c.text, lang)) for c in captions]
        return Document(
            path, base, fmt, lang, True, captions, lyric_lines=True, lyric_total=len(captions),
            embedded=lyrics.english, stanza_sizes=lyrics.stanza_sizes, warnings=lyrics.warnings,
        )  # fmt: skip

    captions = [Caption(c.start, c.end, unwrap_text(c.text, lang)) if has_words(c.text) else c for c in captions]
    doc = Document(path, base, "srt", lang, music, captions, stanza_gap=_SRT_STANZA_GAP_S)
    beside = find_sidecars(base).lyrics
    if beside is not None:
        doc.music = True
        theirs = read_lyrics(beside)
        if _same_lines(captions, theirs, lang, may_stop_early=beside.suffix.lower() == ".lrc"):
            doc.lyric_lines, doc.lyric_total = True, len(theirs.captions)
    return doc


def _raw_lines(path: Path) -> list[str]:
    try:
        return path.read_bytes().decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as e:
        raise TextFileError(f"{path.name}: not UTF-8 text") from e


# ------------------------------------------------------------------ writing


def _name(doc: Document) -> str:
    return doc.base.name.removesuffix(".srt")


def output_path(doc: Document, out: Path | None) -> Path:
    return (out or doc.path.parent) / f"{_name(doc)}.{doc.lang}-en.{doc.fmt}"


def report_path(doc: Document, out: Path | None) -> Path:
    kind = "" if doc.fmt == "srt" else f".{doc.fmt}"
    return (out or doc.path.parent) / f"{_name(doc)}{kind}.translate-report.txt"


def english_captions(doc: Document, english: list[str]) -> list[Caption]:
    """The English at the document's own times, wrapped for an SRT."""
    if doc.fmt == "srt":
        english = [wrap_text(t, MAX_CHARS_LATIN, MAX_LINES_DERIVED) for t in english]
    return [Caption(c.start, c.end, t) for c, t in zip(doc.captions, english, strict=True)]


def write_document(doc: Document, english: list[str], path: Path, lyric_marks: str) -> None:
    captions = english_captions(doc, english)
    if doc.fmt == "srt":
        write_srt(path, apply_lyric_marks(captions, lyric_marks) if doc.music else captions)
        return
    if doc.fmt == "lrc":
        text = render_lrc([LrcLine(c.start, c.end, c.text) for c in captions])
    else:
        lines = iter(english)
        text = "\n\n".join("\n".join(next(lines) for _ in range(size)) for size in doc.stanza_sizes) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def time_label(doc: Document) -> Callable[[float], str]:
    """How the report names a caption's place: its time, or the lyric line number for a .txt."""
    if doc.fmt != "txt":
        return format_timestamp
    numbers = {c.start: n for n, c in enumerate(doc.captions, start=1)}
    return lambda position: f"line {numbers[position]}" if position in numbers else "whole file"
