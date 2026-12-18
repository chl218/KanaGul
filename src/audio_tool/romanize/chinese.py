"""Chinese: Traditional conversion, Mandarin pinyin and Cantonese Yale / Jyutping."""

import re
from functools import lru_cache
from typing import Literal

from audio_tool.scripts import has_han

# Open and close quotes stay distinct (as curly quotes) until spacing is fixed, then become ASCII.
_PUNCT = str.maketrans({
    "，": ",", "。": ".", "！": "!", "？": "?", "、": ",", "；": ";", "：": ":",
    "「": "“", "『": "“", "《": "“", "〈": "“", "」": "”", "』": "”", "》": "”", "〉": "”",
    "（": "(", "）": ")", "…": "...", "－": "-", "—": "-", "―": "-", "～": "~",
})  # fmt: skip
_SPACE_BEFORE_CLOSE = re.compile(r"\s+([,.!?;:)”])")
_SPACE_AFTER_OPEN = re.compile(r"([(“])\s+")
_QUOTES = str.maketrans({"“": '"', "”": '"'})
_SYLLABIC_NG = re.compile(r"^(ng|m)(\d)$")
_NG_YALE = {"1": "n\u0304g", "2": "n\u0301g", "3": "ng", "4": "n\u0300gh", "5": "n\u0301gh", "6": "ngh"}
_RAW = "\x00"
_LATIN_SPLIT = re.compile(r"([A-Za-z0-9'\u00c0-\u024f]+)")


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
    out = _SPACE_AFTER_OPEN.sub(r"\1", _SPACE_BEFORE_CLOSE.sub(r"\1", re.sub(r"\s+", " ", out)))
    return out.translate(_QUOTES).strip()


def pinyin(text: str) -> str:
    """Mandarin pinyin with tone marks, one syllable per character; Latin text passes through."""
    from pypinyin import Style, lazy_pinyin

    return _assemble(lazy_pinyin(text, style=Style.TONE, errors=lambda run: _RAW + run))


def _yale(jyutping: str) -> str:
    """Yale for one syllable. pycantonese puts the tone mark on the wrong letter of syllabic ng."""
    m = _SYLLABIC_NG.match(jyutping)
    if m and m.group(1) == "ng":
        return _NG_YALE[m.group(2)]
    import pycantonese

    return " ".join(pycantonese.jyutping_to_yale(jyutping))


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
        elif not has_han(word):
            parts.append(_RAW + word)
        else:
            for ch in word:
                reading = pycantonese.characters_to_jyutping(ch)[0][1] if has_han(ch) else None
                if reading is not None:
                    parts.extend(reading.split())
                else:
                    parts.append(_RAW + ch)
                    if has_han(ch):
                        unknown[ch] = None
    if style == "yale":
        parts = [p if p.startswith(_RAW) else _yale(p) for p in parts]
    return _assemble(parts), list(unknown)
