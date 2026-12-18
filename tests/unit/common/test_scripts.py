from audio_tool.common.scripts import (
    CANTONESE_MARKERS,
    detect_text_language,
    has_han,
    has_hangul,
    has_kana,
    is_latin_only,
)


def test_detect_text_language():
    assert detect_text_language("最後のキスは") == "ja"
    assert detect_text_language("東京") == "zh"  # Han only, no kana
    assert detect_text_language("我係香港人") == "yue"
    assert detect_text_language("사랑해 baby") == "ko"
    assert detect_text_language("hello, world!") == "en"


def test_is_latin_only():
    assert is_latin_only("I love you, baby!") and not is_latin_only("I love 你")
    assert not is_latin_only("...")  # no letters
    assert not is_latin_only("123")


def test_script_predicates():
    assert has_kana("ひらがな") and has_kana("カタカナ") and not has_kana("漢字")
    assert has_hangul("사랑") and not has_hangul("愛")
    assert has_han("愛") and not has_han("abc")


def test_cantonese_markers():
    assert set("係唔嘅咗佢哋冇") == CANTONESE_MARKERS
