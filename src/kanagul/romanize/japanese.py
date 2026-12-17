"""Japanese romaji (modified Hepburn) with macrons for long vowels.

cutlet + fugashi + UniDic do the tokenizing and kana -> romaji mapping.
Macrons are computed per token from its kana reading:

1. Katakana ー lengthens the previous vowel (ā ī ū ē ō).
2. oo and ou -> ō, uu -> ū, within a token, except a final u kana of a
   verb or auxiliary verb (思う -> omou, 言う -> iu).
3. Never merge across tokens.
4. ei, ii, aa and ee stay as written.

Latin runs in the input are kept exactly as given.
"""

import re
from functools import cache

import cutlet
import jaconv
from cutlet.cutlet import CHAR_HIRAGANA, CHAR_KATAKANA

from kanagul.scripts import has_han, has_kana

_MACRON = {"a": "ā", "i": "ī", "u": "ū", "e": "ē", "o": "ō"}
_LONG = re.compile(r"o[ou]|uu")
_VERBS = ("動詞", "助動詞")


def _reading(word) -> str:
    """Katakana reading of a known token, with the fixes song lyrics need."""
    f = word.feature
    kana = f.kana
    # UniDic reads 言う as ユウ (its pronunciation); lyrics write it iu.
    if f.lemma == "言う" and kana.startswith("ユ"):
        kana = "イ" + kana[1:]
    # unidic-lite prefers the formal ワタクシ; songs say watashi.
    if f.lemma == "私-代名詞" and kana == "ワタクシ":
        kana = "ワタシ"
    return kana


class _MacronCutlet(cutlet.Cutlet):
    def __init__(self) -> None:
        super().__init__("hepburn", use_foreign_spelling=False, ensure_ascii=False)
        self.exceptions = {}  # e.g. 東京 -> "Tokyo"; we want tōkyō
        self.use_wo = False  # particle を -> o

    def romaji_word(self, word) -> str:
        f = word.feature
        if word.is_unk:
            if word.char_type not in (CHAR_HIRAGANA, CHAR_KATAKANA):
                return super().romaji_word(word)
            kana = word.surface
        elif (
            word.surface.isascii()
            or f.pos1 == "補助記号"
            or (f.pos1 == "助詞" and f.pron in ("ワ", "エ", "オ"))
            or not f.kana
        ):
            return super().romaji_word(word)
        else:
            kana = _reading(word)
        final_u_kept = (
            not word.is_unk and f.pos1 in _VERBS and kana.endswith("ウ")
        )
        return self._kana_to_romaji(jaconv.kata2hira(kana), final_u_kept)

    def _kana_to_romaji(self, kana: str, final_u_kept: bool) -> str:
        # Rule 1: map the kana between ー marks, then macron the last vowel.
        out = ""
        for i, chunk in enumerate(kana.split("ー")):
            if i and out and out[-1] in _MACRON:
                out = out[:-1] + _MACRON[out[-1]]
            out += self.map_kana(chunk)
        # Rule 2, keeping a verb's final u apart (rule 3 holds: one token).
        tail = ""
        if final_u_kept and out.endswith("u"):
            out, tail = out[:-1], "u"
        out = _LONG.sub(lambda m: _MACRON[m.group()[0]], out)
        return out + tail


@cache
def _cutlet() -> _MacronCutlet:
    return _MacronCutlet()


def _is_japanese(ch: str) -> bool:
    cp = ord(ch)
    return has_kana(ch) or has_han(ch) or 0x3000 <= cp <= 0x303F


def _runs(text: str):
    """Split text into (is_japanese, run) pieces."""
    pieces: list[tuple[bool, str]] = []
    for ch in text:
        ja = _is_japanese(ch)
        if pieces and pieces[-1][0] == ja:
            pieces[-1] = (ja, pieces[-1][1] + ch)
        else:
            pieces.append((ja, ch))
    return pieces


def romaji(text: str) -> str:
    out = ""
    for ja, run in _runs(text):
        piece = _cutlet().romaji(run, capitalize=False).lower() if ja else run
        if out and piece and out[-1].isalnum() and piece[0].isalnum():
            out += " "
        out += piece
    return out
