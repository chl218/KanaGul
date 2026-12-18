"""Korean Revised Romanization of the pronounced form.

Hangul words go through korean_rules.pronounce (sound changes), then the
Revised Romanization table. Latin runs, spaces and punctuation are kept
exactly as given.
"""

from audio_tool.transcribe.romanize.korean_rules import is_syllable, pronounce

_INITIAL = {
    "ㄱ": "g", "ㄲ": "kk", "ㄴ": "n", "ㄷ": "d", "ㄸ": "tt", "ㄹ": "r", "ㅁ": "m",
    "ㅂ": "b", "ㅃ": "pp", "ㅅ": "s", "ㅆ": "ss", "ㅇ": "", "ㅈ": "j", "ㅉ": "jj",
    "ㅊ": "ch", "ㅋ": "k", "ㅌ": "t", "ㅍ": "p", "ㅎ": "h",
}
_VOWEL = {
    "ㅏ": "a", "ㅐ": "ae", "ㅑ": "ya", "ㅒ": "yae", "ㅓ": "eo", "ㅔ": "e",
    "ㅕ": "yeo", "ㅖ": "ye", "ㅗ": "o", "ㅘ": "wa", "ㅙ": "wae", "ㅚ": "oe",
    "ㅛ": "yo", "ㅜ": "u", "ㅝ": "wo", "ㅞ": "we", "ㅟ": "wi", "ㅠ": "yu",
    "ㅡ": "eu", "ㅢ": "ui", "ㅣ": "i",
}
# After korean_rules every final is one of these seven.
_FINAL = {"": "", "ㄱ": "k", "ㄴ": "n", "ㄷ": "t", "ㄹ": "l", "ㅁ": "m", "ㅂ": "p", "ㅇ": "ng"}


def _romanize_word(word: str) -> str:
    out = ""
    prev_final = ""
    for initial, vowel, final in pronounce(word):
        # ㄹㄹ is written ll (실라 -> silla).
        out += "l" if initial == "ㄹ" and prev_final == "ㄹ" else _INITIAL[initial]
        out += _VOWEL[vowel] + _FINAL[final]
        prev_final = final
    return out


def _runs(text: str):
    """Split text into (is_hangul_word, run) pieces."""
    pieces: list[tuple[bool, str]] = []
    for ch in text:
        ko = is_syllable(ch)
        if pieces and pieces[-1][0] == ko:
            pieces[-1] = (ko, pieces[-1][1] + ch)
        else:
            pieces.append((ko, ch))
    return pieces


def romanize_korean(text: str) -> str:
    out = ""
    for ko, run in _runs(text):
        piece = _romanize_word(run) if ko else run
        if out and piece and out[-1].isalnum() and piece[0].isalnum():
            out += " "
        out += piece
    return out
