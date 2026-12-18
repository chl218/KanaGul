import pytest

from audio_tool.transcribe.romanize.korean import romanize_korean


@pytest.mark.parametrize("src,expected", [
    ("같이", "gachi"), ("감사합니다", "gamsahamnida"), ("국물", "gungmul"),
    ("사랑해", "saranghae"), ("사랑해 baby", "saranghae baby"),
    ("좋아요", "joayo"), ("겨울이 왔어요", "gyeouri wasseoyo"),
])
def test_romanize_korean(src, expected):
    assert romanize_korean(src) == expected


@pytest.mark.parametrize("src,expected", [
    ("닭", "dak"), ("읽다", "ikda"), ("없어", "eopseo"), ("맑은", "malgeun"),
    ("신라", "silla"), ("놓다", "nota"), ("좋고", "joko"), ("먹는", "meongneun"),
    ("종로", "jongno"), ("굳이", "guji"),
])
def test_romanize_korean_sound_changes(src, expected):
    assert romanize_korean(src) == expected


def test_romanize_korean_keeps_latin_and_punctuation():
    assert romanize_korean("Hello, 세상!") == "Hello, sesang!"
