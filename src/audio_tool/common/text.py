"""Text helpers both tools use: wrapping, matching keys and Traditional Chinese."""

import unicodedata
from functools import lru_cache
from typing import Literal

from audio_tool.common.models import Lang


def wrap_text(text: str, max_chars: int, max_lines: int) -> str:
    """Wrap at spaces when the text has them, else at character count.

    Never truncates: any overflow goes into the last line.
    """
    if len(text) <= max_chars or max_lines <= 1:
        return text
    if " " not in text:
        lines = [text[i : i + max_chars] for i in range(0, (max_lines - 1) * max_chars, max_chars)]
        lines.append(text[(max_lines - 1) * max_chars :])
        return "\n".join(line for line in lines if line)
    words = text.split(" ")
    lines: list[str] = []
    start = 0  # index of the first word on the line being built
    current = ""
    for idx, word in enumerate(words):
        if len(lines) == max_lines - 1:
            break
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            lines.append(current)
            current, start = word, idx
    else:
        lines.append(current)
        return "\n".join(lines)
    lines.append(" ".join(words[start:]))
    return "\n".join(lines)


def unwrap_text(text: str, lang: Lang) -> str:
    """Undo `wrap_text`: the caption on one line.

    English and Korean are always wrapped at spaces. Japanese and Chinese are wrapped at
    spaces only if the caption has any, else at a character count, so a break becomes a
    space if another space is left or both sides of the break are Latin.
    """
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    if lang in ("en", "ko") or any(" " in line for line in lines):
        return " ".join(lines)
    out = ""
    for line in lines:
        if out and is_latin_char(out[-1]) and is_latin_char(line[0]):
            out += " "
        out += line
    return out


def is_latin_char(ch: str) -> bool:
    """A Latin letter or an ASCII digit."""
    if ch.isascii():
        return ch.isalnum()
    return ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN")


def has_words(text: str) -> bool:
    """False for ♪, numbers, punctuation or nothing at all."""
    return any(ch.isalpha() for ch in text)


def has_native_letters(text: str) -> bool:
    """Any letter that is not Latin: kana, Hangul, Han and so on."""
    return any(ch.isalpha() and not is_latin_char(ch) for ch in text)


def reads_as_english(text: str) -> bool:
    """At least as many Latin letters as others, so "The word 猫" does and "Baby、愛してる" does not."""
    latin = sum(ch.isalpha() and is_latin_char(ch) for ch in text)
    return latin >= sum(ch.isalpha() and not is_latin_char(ch) for ch in text)


def normalize_for_match(text: str) -> str:
    """Casefolded text without whitespace, punctuation (P*) or symbols (S*).

    NFKC first, so full-width and half-width forms compare equal. CJK characters
    are kept and compared one by one.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        ch for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in "PS"
    )


@lru_cache(maxsize=2)
def _converter(config: str):
    import opencc

    return opencc.OpenCC(config)


def to_traditional(text: str, lang: Literal["zh", "yue"]) -> str:
    """Convert to Traditional: Taiwan phrasing for Mandarin, Hong Kong forms for Cantonese."""
    return _converter("s2twp" if lang == "zh" else "s2hk").convert(text)


def normalize_native(text: str, lang: Lang) -> str:
    """Native-track text as written to the SRT (Chinese becomes Traditional)."""
    if lang in ("zh", "yue"):
        return to_traditional(text, lang)
    return text
