from audio_tool.common.text import normalize_native
from audio_tool.transcribe.romanize import romanize


def test_dispatch_en_and_chinese():
    assert romanize("hello", "en", "yale") == ("hello", [])
    assert romanize("我愛你", "zh", "yale") == ("wǒ ài nǐ", [])
    assert romanize("我愛你", "yue", "yale") == ("ngóh oi néih", [])
    assert romanize("我愛你", "yue", "jyutping") == ("ngo5 oi3 nei5", [])
    assert romanize("我𠮷", "yue", "jyutping")[1] == ["𠮷"]
    assert normalize_native("我爱你", "yue") == "我愛你"
    assert normalize_native("我爱你", "zh") == "我愛你"
    assert normalize_native("東京", "ja") == "東京"


def test_dispatch_ja_returns_romaji_and_no_unknowns():
    assert romanize("東京", "ja", "yale") == ("tōkyō", [])


def test_dispatch_ja_reports_unreadable_chars():
    assert romanize("사랑東京", "ja", "yale") == ("사랑 tōkyō", ["사", "랑"])


def test_dispatch_ko_returns_romanization_and_no_unknowns():
    assert romanize("사랑해 baby", "ko", "yale") == ("saranghae baby", [])


def test_dispatch_ko_reports_unreadable_chars():
    assert romanize("사랑 ㅋㅋ", "ko", "yale") == ("sarang ㅋㅋ", ["ㅋ"])


def test_dispatch_zh_reports_unreadable_chars():
    assert romanize("我𠮷", "zh", "yale") == ("wǒ 𠮷", ["𠮷"])
