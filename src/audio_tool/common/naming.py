"""File names the tools write and read back: `song.ja.srt`, `song.ja-romaji.srt`, `song.en.txt`."""

from __future__ import annotations

from pathlib import Path

from audio_tool.common.models import LANGS, Lang

_DERIVED = ("romaji", "pinyin", "yale", "jyutping", "en")
_GENERATED_SUFFIXES = {f"{lang}-{kind}" for lang in LANGS for kind in _DERIVED}


def split_lang_suffix(stem: str) -> tuple[str, Lang | None]:
    """`song.ja` -> (`song`, `ja`); a name without a language suffix comes back whole."""
    name, dot, last = stem.rpartition(".")
    for lang in LANGS:
        if dot and name and last.casefold() == lang:
            return name, lang
    return stem, None


def is_generated(path: Path) -> bool:
    """A romanized or English track, a published `.en.txt` / `.roman.txt`, or a report:
    files that go with a song but are never the text to translate."""
    last = path.stem.rpartition(".")[2].casefold()
    if "." in path.stem and last in _GENERATED_SUFFIXES:
        return True
    if path.suffix.lower() != ".txt":
        return False
    return "." in path.stem and (last in ("en", "roman") or last.endswith("-report"))
