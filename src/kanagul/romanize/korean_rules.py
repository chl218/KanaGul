"""Korean pronunciation rules applied to one word of Hangul syllables.

Each syllable is split into [initial, vowel, final] compatibility jamo.
Rules run on every syllable boundary, left to right:

1. ㅎ finals (ㅎ ㄶ ㅀ): aspirate a following ㄱ ㄷ ㅈ (좋고 -> 조코),
   drop before a vowel (좋아 -> 조아) and become ㄴ before ㄴ (놓는 -> 논는).
2. ㅎ after an obstruent final aspirates it (축하 -> 추카, 잡혀 -> 자펴).
3. Liaison (연음): a final moves onto a following silent ㅇ (겨울이 -> 겨우리);
   of a double final only the second consonant moves (읽어 -> 일거).
   Palatalization (구개음화): ㄷ ㅌ before 이 become ㅈ ㅊ (같이 -> 가치).
4. Finals before a consonant or at the word end fall to ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅇ
   (닭 -> 닥, 읽다 -> 익다).
5. ㄹ after a final other than ㄴ ㄹ becomes ㄴ (종로 -> 종노);
   ㄴ next to ㄹ becomes ㄹ (신라 -> 실라).
6. Nasalization (비음화): ㄱ ㄷ ㅂ before ㄴ ㅁ become ㅇ ㄴ ㅁ (국물 -> 궁물).

Tensing is not applied: Revised Romanization does not show it.
"""

INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
FINALS = ("", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

_FIRST, _LAST = 0xAC00, 0xD7A3

_DOUBLE = {
    "ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"),
    "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"),
    "ㅄ": ("ㅂ", "ㅅ"),
}
_H_FINALS = {"ㅎ": "", "ㄶ": "ㄴ", "ㅀ": "ㄹ"}
_ASPIRATED = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅈ": "ㅊ", "ㅂ": "ㅍ"}
_NEUTRAL = {
    "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ",
    "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ", "ㅍ": "ㅂ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
    "ㄻ": "ㅁ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ", "ㄿ": "ㅂ",
    "ㅄ": "ㅂ",
}
_NASAL = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}


def is_syllable(ch: str) -> bool:
    return _FIRST <= ord(ch) <= _LAST


def decompose(ch: str) -> list[str]:
    i = ord(ch) - _FIRST
    return [INITIALS[i // 588], VOWELS[i // 28 % 21], FINALS[i % 28]]


def _neutral(syl: list[str], following: str) -> str:
    """The final of syl as said before the consonant `following` ("" at word end)."""
    f = syl[2]
    if f == "ㄺ":
        return "ㄹ" if following == "ㄱ" else "ㄱ"  # 맑게 -> 말게, 닭 -> 닥
    if f == "ㄼ" and syl[:2] == ["ㅂ", "ㅏ"]:
        return "ㅂ"  # 밟다 -> 밥다
    return _NEUTRAL.get(f, f)


def _join(a: list[str], b: list[str]) -> None:
    """Apply the rules across the boundary between syllables a and b."""
    if not a[2]:
        return
    if a[2] in _H_FINALS:
        rest = _H_FINALS[a[2]]
        if b[0] in _ASPIRATED:
            a[2], b[0] = rest, _ASPIRATED[b[0]]
            return
        a[2] = rest or ("ㄴ" if b[0] == "ㄴ" else "" if b[0] in "ㅇㅅ" else "ㄷ")
        if not a[2]:
            return
    f, c = a[2], b[0]
    if c == "ㅎ" and f not in "ㄴㄹㅁㅇ":
        first, last = ("", _NEUTRAL[f]) if f in "ㄳㅄ" else _DOUBLE.get(f, ("", f))
        if last not in _ASPIRATED:
            last = _NEUTRAL.get(last, last)
        if last in _ASPIRATED:
            palatal = last == "ㄷ" and b[1] == "ㅣ"  # 굳히다 -> 구치다
            a[2], b[0] = first, "ㅊ" if palatal else _ASPIRATED[last]
            return
    if c == "ㅇ":
        if f == "ㅇ":
            return
        if f in "ㄷㅌ" and b[1] == "ㅣ":
            a[2], b[0] = "", "ㅈ" if f == "ㄷ" else "ㅊ"
            return
        a[2], b[0] = _DOUBLE.get(f, ("", f))
        return
    f = a[2] = _neutral(a, c)
    if c == "ㄹ" and f not in "ㄴㄹ":
        c = b[0] = "ㄴ"
    if f == "ㄴ" and c == "ㄹ":
        a[2] = "ㄹ"
    elif f == "ㄹ" and c == "ㄴ":
        b[0] = "ㄹ"
    elif c in "ㄴㅁ":
        a[2] = _NASAL.get(f, f)


def pronounce(word: str) -> list[list[str]]:
    """[initial, vowel, final] per syllable of a word, as pronounced."""
    syls = [decompose(ch) for ch in word]
    for a, b in zip(syls, syls[1:]):
        _join(a, b)
    if syls:
        syls[-1][2] = _neutral(syls[-1], "")
    return syls
