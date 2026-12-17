import pytest

from kanagul.romanize import ChineseNotBuilt, normalize_native, romanize


def test_dispatch_en_and_chinese_not_built():
    assert romanize("hello", "en", "yale") == ("hello", [])
    with pytest.raises(ChineseNotBuilt): romanize("我愛你", "zh", "yale")
    with pytest.raises(ChineseNotBuilt): normalize_native("我爱你", "yue")
    assert normalize_native("東京", "ja") == "東京"


def test_chinese_not_built_message():
    with pytest.raises(ChineseNotBuilt, match="^Chinese support is not built yet$"):
        romanize("我愛你", "yue", "yale")


def test_dispatch_ja_returns_romaji_and_no_unknowns():
    assert romanize("東京", "ja", "yale") == ("tōkyō", [])


def test_dispatch_ja_reports_unreadable_chars():
    assert romanize("사랑東京", "ja", "yale") == ("사랑 tōkyō", ["사", "랑"])
