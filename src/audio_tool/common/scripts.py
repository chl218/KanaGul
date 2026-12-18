"""Script detection (kana, Hangul, Han, Latin) and text language detection."""

from audio_tool.common.models import Lang

CANTONESE_MARKERS = set("係唔嘅咗佢哋冇")

_KANA = ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))
_HANGUL = ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF))
_HAN = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F))


def _in(ch: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ranges)


def has_kana(s: str) -> bool:
    return any(_in(c, _KANA) for c in s)


def has_hangul(s: str) -> bool:
    return any(_in(c, _HANGUL) for c in s)


def has_han(s: str) -> bool:
    return any(_in(c, _HAN) for c in s)


def is_latin_only(s: str) -> bool:
    """True if s has letters and none are kana, Hangul or Han."""
    has_letter = False
    for c in s:
        if _in(c, _KANA) or _in(c, _HANGUL) or _in(c, _HAN):
            return False
        if c.isalpha():
            has_letter = True
    return has_letter


def detect_text_language(text: str) -> Lang:
    """kana -> ja, Hangul -> ko, Han + Cantonese marker -> yue, Han -> zh, else en."""
    if has_kana(text):
        return "ja"
    if has_hangul(text):
        return "ko"
    if has_han(text):
        return "yue" if any(c in CANTONESE_MARKERS for c in text) else "zh"
    return "en"
