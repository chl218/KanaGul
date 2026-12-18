"""Finding a published English translation and pairing it with lyric lines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from audio_tool.common.models import Flag, FlagReason, TrackKind
from audio_tool.common.pairing import pair_by_native
from audio_tool.common.sources import find_sibling_text, find_sidecars, pair_published, read_lines
from audio_tool.common.text import normalize_native, reads_as_english
from audio_tool.translate.documents import Document, read_lyrics
from audio_tool.translate.match_translation import read_published


@dataclass
class Published:
    lines: list[str]
    natives: dict[int, str]  # index into `lines` -> native text
    name: str
    per_caption: list[str | None] | None = None  # already one entry per lyric line
    by_count: list[str] | None = None  # every line of an English-only file, to pair by line count
    fallback: Published | None = None  # the next choice for lyric lines, if this one pairs with nothing


def _from_file(path: Path) -> Published:
    lines, natives = read_published(path)
    raw = read_lines(path)
    return Published(lines, natives, path.name, by_count=raw if all(map(reads_as_english, raw)) else None)


def find_published(doc: Document, translation: Path | None) -> Published | None:
    """The English to use, first match wins: the given file, `song.en.txt`, English lines in
    `song.txt`, English lines in `song.lrc`, then the document's own."""
    found = _beside(doc, translation)
    if doc.embedded is not None:
        found.append(Published([], {}, doc.path.name, doc.embedded))
    for pub, following in zip(found, found[1:]):
        pub.fallback = following
    return found[0] if found else None


def _beside(doc: Document, translation: Path | None) -> list[Published]:
    sidecars = find_sidecars(doc.base)
    given = translation or sidecars.translation
    found = [] if given is None else [_from_file(given)]
    beside = dict.fromkeys((find_sibling_text(doc.base), sidecars.lyrics))  # song.txt, then song.lrc if there is one
    for path in beside:
        if path is None or path.resolve() == doc.path.resolve():
            continue
        lyrics = read_lyrics(path)
        if lyrics.english is None:
            continue
        if path == sidecars.lyrics and doc.fmt == "srt" and doc.lyric_lines:  # the captions are this file's lines
            found.append(Published([], {}, path.name, lyrics.english[: len(doc.captions)]))
            continue
        pairs = [(e, c.text) for e, c in zip(lyrics.english, lyrics.captions) if e]
        found.append(Published([e for e, _ in pairs], {i: native for i, (_, native) in enumerate(pairs)}, path.name))
    return found


def pair_lyric_lines(doc: Document, pub: Published) -> tuple[list[str | None] | None, Flag | None]:
    """The published English for each caption of a lyrics document, or None and a flag if the file does not fit."""
    if pub.per_caption is not None:
        return pub.per_caption, None
    if pub.by_count is not None or not pub.natives:
        lines, flag = pair_published(pub.by_count or pub.lines, doc.lyric_total, TrackKind.EN, pub.name)
        return (None, flag) if lines is None else (list(lines[: len(doc.captions)]), None)
    natives = [normalize_native(pub.natives.get(i, ""), doc.lang) for i in range(len(pub.lines))]
    pairing = pair_by_native([c.text for c in doc.captions], natives)
    summary = (
        f"{pub.name}: {pairing.matched} of {len(doc.captions)} lines matched "
        f"({pairing.exact} exact, {pairing.fragments} fragments, {pairing.joined} joined)"
    )
    if not pairing.matched:
        return None, Flag(0.0, TrackKind.EN, FlagReason.PUBLISHED_IGNORED, "", summary)
    doc.warnings.append(summary)
    return pairing.values(pub.lines), None
