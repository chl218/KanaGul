"""Chinese: Traditional conversion, Mandarin pinyin and Cantonese Yale / Jyutping."""

import re
import unicodedata
from functools import lru_cache
from typing import Literal

_PUNCT = str.maketrans({"，": ",", "。": ".", "！": "!", "？": "?", "、": ",", "；": ";", "：": ":"})
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?;:])")
_RAW = "\x00"
_LATIN_SPLIT = re.compile(r"([A-Za-z0-9']+)")


@lru_cache(maxsize=2)
def _converter(config: str):
    import opencc

    return opencc.OpenCC(config)


def to_traditional(text: str, lang: Literal["zh", "yue"]) -> str:
    """Convert to Traditional: Taiwan phrasing for Mandarin, Hong Kong forms for Cantonese."""
    return _converter("s2twp" if lang == "zh" else "s2hk").convert(text)


def _assemble(parts: list[str]) -> str:
    """Join syllables with spaces; raw runs (marked) keep their own text."""
    pieces = [p[1:].translate(_PUNCT).strip() if p.startswith(_RAW) else p for p in parts]
    out = " ".join(p for p in pieces if p)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", re.sub(r"\s+", " ", out)).strip()


def pinyin(text: str) -> str:
    """Mandarin pinyin with tone marks, one syllable per character; Latin text passes through."""
    from pypinyin import Style, lazy_pinyin

    return _assemble(lazy_pinyin(text, style=Style.TONE, errors=lambda run: _RAW + run))


def _is_letter(ch: str) -> bool:
    return ch.isascii() is False and unicodedata.category(ch).startswith("L")


def cantonese(text: str, style: Literal["yale", "jyutping"]) -> tuple[str, list[str]]:
    """Return (romanized, unknown_chars). Characters without a reading are kept and reported."""
    import pycantonese

    parts: list[str] = []
    unknown: dict[str, None] = {}
    words: list[tuple[str, str | None]] = []
    for run in _LATIN_SPLIT.split(text):  # pycantonese would spell Latin letters out
        if run and _LATIN_SPLIT.fullmatch(run):
            words.append((run, None))
        elif run:
            words.extend(pycantonese.characters_to_jyutping(run))
    for word, jp in words:
        if jp is not None:
            parts.extend(jp.split())
        elif not any(_is_letter(c) for c in word):
            parts.append(_RAW + word)
        else:
            for ch in word:
                reading = pycantonese.characters_to_jyutping(ch)[0][1] if _is_letter(ch) else None
                if reading is not None:
                    parts.extend(reading.split())
                else:
                    parts.append(_RAW + ch)
                    if _is_letter(ch):
                        unknown[ch] = None
    if style == "yale":
        parts = [p if p.startswith(_RAW) else " ".join(pycantonese.jyutping_to_yale(p)) for p in parts]
    return _assemble(parts), list(unknown)
