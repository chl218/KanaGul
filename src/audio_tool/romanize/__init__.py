"""Romanization dispatch: one entry point per language."""

from audio_tool.models import Lang
from audio_tool.scripts import has_han, has_hangul, has_kana


def _unknown_chars(romanized: str) -> list[str]:
    """Characters still in a non-Latin script, in first-seen order."""
    seen: dict[str, None] = {}
    for ch in romanized:
        if has_kana(ch) or has_han(ch) or has_hangul(ch):
            seen[ch] = None
    return list(seen)


def romanize(text: str, lang: Lang, cantonese_style: str) -> tuple[str, list[str]]:
    """Return (romanized, unknown_chars) for one caption's text."""
    match lang:
        case "en":
            return text, []
        case "ja":
            from audio_tool.romanize.japanese import romaji

            out = romaji(text)
            return out, _unknown_chars(out)
        case "ko":
            from audio_tool.romanize.korean import romanize_korean

            out = romanize_korean(text)
            return out, _unknown_chars(out)
        case "zh":
            from audio_tool.romanize.chinese import pinyin

            out = pinyin(text)
            return out, _unknown_chars(out)
        case "yue":
            from audio_tool.romanize.chinese import cantonese

            style = "jyutping" if cantonese_style == "jyutping" else "yale"
            return cantonese(text, style)
    raise ValueError(f"unknown language: {lang!r}")


def normalize_native(text: str, lang: Lang) -> str:
    """Native-track text as written to the SRT (Chinese becomes Traditional)."""
    if lang in ("zh", "yue"):
        from audio_tool.romanize.chinese import to_traditional

        return to_traditional(text, lang)
    return text
