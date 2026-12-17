from kanagul.config import MAX_CHARS_CJK, MAX_CHARS_LATIN, MAX_LINES_NATIVE
from kanagul.models import Word
from kanagul.segment import build_captions, native_limits, wrap_text


def w(t, s, e):
    return Word(s, e, t, 0.9)


def test_speech_caption_breaks_at_max_duration():
    words = [w(f"word{i} ", i * 0.5, i * 0.5 + 0.4) for i in range(30)]
    caps = build_captions(words, "en", "speech")
    assert all(c.end - c.start <= 6.0 for c in caps)
    assert "".join(c.text.replace("\n", " ") + " " for c in caps).split() == [
        f"word{i}" for i in range(30)
    ]


def test_breaks_prefer_pause_and_punctuation():
    words = [w("Hello, ", 0, 0.4), w("there. ", 0.5, 0.9), w("Next ", 2.5, 2.9), w("line ", 3.0, 3.4)]
    assert [c.text for c in build_captions(words, "en", "speech")] == ["Hello, there.", "Next line"]


def test_overflow_breaks_at_last_punctuation():
    words = [w("a" * 20 + ", ", 0, 0.3)] + [w(c * 20 + " ", 0.3 * i, 0.3 * i + 0.3) for i, c in enumerate("bcde", 1)]
    caps = build_captions(words, "en", "speech")
    assert [c.text.replace("\n", " ") for c in caps][0] == "a" * 20 + ","
    assert len(caps) == 2


def test_music_allows_8s_and_min_1s():
    words = [w("ら", i * 1.0, i * 1.0 + 0.9) for i in range(8)]
    caps = build_captions(words, "ja", "music")
    assert len(caps) == 1 and caps[0].end - caps[0].start <= 8.0
    assert all(c.end - c.start >= 1.0 for c in build_captions([w("あ", 0, 0.2)], "ja", "music"))


def test_short_caption_extends_only_to_next_start():
    # a 0.7 s pause forces a break; the short first caption stops at the next start
    words = [w("あ", 0, 0.2), w("い", 0.9, 1.9)]
    caps = build_captions(words, "ja", "speech")
    assert [c.text for c in caps] == ["あ", "い"]
    assert caps[0].end == 0.9


def test_cjk_joins_without_spaces_korean_keeps_spaces():
    assert build_captions([w("東", 0, 0.3), w("京", 0.3, 0.6)], "ja", "speech")[0].text == "東京"
    assert build_captions([w(" 사랑", 0, 0.3), w(" 해", 0.3, 0.6)], "ko", "speech")[0].text == "사랑 해"


def test_empty_input():
    assert build_captions([], "en", "speech") == []


def test_wrap_text_lines_and_overflow():
    assert wrap_text("a" * 10, 16, 2) == "a" * 10
    assert wrap_text("one two three four", 9, 2) == "one two\nthree four"
    assert wrap_text("aa bb cc dd ee ff", 5, 2) == "aa bb\ncc dd ee ff"
    assert wrap_text("東" * 40, 16, 2).split("\n") == ["東" * 16, "東" * 24]


def test_native_limits():
    assert native_limits("en") == (MAX_CHARS_LATIN, MAX_LINES_NATIVE)
    assert native_limits("ja") == (MAX_CHARS_CJK, MAX_LINES_NATIVE)


def test_wrapped_lines_stay_within_per_line_limit():
    words = [w(" " + "a" * 13, 0, 0.3), w(" " + "b" * 14, 0.3, 0.6), w(" " + "c" * 2, 0.6, 0.9)]
    caps = build_captions(words, "ko", "speech")
    for c in caps:
        lines = c.text.split("\n")
        assert len(lines) <= MAX_LINES_NATIVE
        assert all(len(line) <= MAX_CHARS_CJK for line in lines)


def test_single_stretched_word_is_capped_at_max_duration():
    caps = build_captions([w("long ", 10.0, 31.0)], "en", "speech")
    assert (caps[0].start, caps[0].end) == (10.0, 16.0)
    caps = build_captions([w("long ", 10.0, 31.0)], "en", "music")
    assert caps[0].end == 18.0
