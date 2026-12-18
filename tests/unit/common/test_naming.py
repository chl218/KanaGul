from pathlib import Path

import pytest

from audio_tool.common.naming import is_generated, split_lang_suffix


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("song.ja", ("song", "ja")),
        ("song.JA", ("song", "ja")),
        ("BIGBANG.-.Blue.ko", ("BIGBANG.-.Blue", "ko")),
        ("movie", ("movie", None)),
        ("my.trip-en", ("my.trip-en", None)),
        ("ja", ("ja", None)),
        (".ja", (".ja", None)),
    ],
)
def test_split_lang_suffix(stem, expected):
    assert split_lang_suffix(stem) == expected


@pytest.mark.parametrize(
    "name, generated",
    [
        ("song.ja-romaji.srt", True),
        ("song.yue-jyutping.srt", True),
        ("SONG.JA-EN.SRT", True),
        ("song.ja-en.lrc", True),
        ("song.en.txt", True),
        ("song.roman.txt", True),
        ("song.translate-report.txt", True),
        ("song.kanagul-report.txt", True),
        ("song.ja.srt", False),
        ("song.en.srt", False),
        ("my.trip-en.srt", False),
        ("song.txt", False),
    ],
)
def test_is_generated(name, generated):
    assert is_generated(Path(name)) is generated
