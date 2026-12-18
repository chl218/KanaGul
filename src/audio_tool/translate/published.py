"""Finding a published English translation and pairing it with lyric lines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from audio_tool.common.models import Flag, FlagReason, TrackKind
from audio_tool.common.pairing import pair_by_native
from audio_tool.common.sources import find_sibling_text, find_sidecars, pair_published
from audio_tool.common.text import normalize_native
from audio_tool.translate.documents import Document, read_lyrics
from audio_tool.translate.match_translation import read_published


@dataclass
class Published:
    lines: list[str]
    natives: dict[int, str]  # index into `lines` -> native text
    name: str
    per_caption: list[str | None] | None = None  # already one entry per lyric line


def _from_file(path: Path) -> Published:
    lines, natives = read_published(path)
    return Published(lines, natives, path.name)


def find_published(doc: Document, translation: Path | None) -> Published | None:
    """The English to use, first match wins: the given file, `song.en.txt`, English lines in
    `song.txt`, English lines in `song.lrc`, then the document's own."""
    pub = _beside(doc, translation)
    if doc.embedded is None:
        return pub
    if pub is None:
        return Published([], {}, doc.path.name, doc.embedded)
    doc.warnings.append(f"{pub.name} used instead of the English lines in {doc.path.name}")
    return pub


def _beside(doc: Document, translation: Path | None) -> Published | None:
    sidecars = find_sidecars(doc.base)
    given = translation or sidecars.translation
    if given is not None:
        return _from_file(given)
    for path in (find_sibling_text(doc.base), sidecars.lyrics):  # song.txt, then song.lrc if there is one
        if path is None or path.resolve() == doc.path.resolve():
            continue
        lyrics = read_lyrics(path)
        if lyrics.english is None:
            continue
        if path == sidecars.lyrics and doc.fmt == "srt" and doc.lyric_lines:  # the captions are this file's lines
            return Published([], {}, path.name, lyrics.english[: len(doc.captions)])
        pairs = [(e, c.text) for e, c in zip(lyrics.english, lyrics.captions) if e]
        return Published([e for e, _ in pairs], {i: native for i, (_, native) in enumerate(pairs)}, path.name)
    return None


def pair_lyric_lines(doc: Document, pub: Published) -> tuple[list[str | None] | None, Flag | None]:
    """The published English for each caption of a lyrics document, or None and a flag if the file does not fit."""
    if pub.per_caption is not None:
        return pub.per_caption, None
    if not pub.natives:
        lines, flag = pair_published(pub.lines, doc.lyric_total, TrackKind.EN, pub.name)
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
