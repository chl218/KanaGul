from audio_tool.common.models import TrackKind, track_suffixes


def test_track_suffixes():
    assert track_suffixes("en", "yale") == {TrackKind.NATIVE: "en"}
    assert track_suffixes("ja", "yale") == {TrackKind.NATIVE: "ja", TrackKind.ROMAN: "ja-romaji", TrackKind.EN: "ja-en"}
    assert track_suffixes("ko", "yale")[TrackKind.ROMAN] == "ko-romaji"
    assert track_suffixes("zh", "yale")[TrackKind.ROMAN] == "zh-pinyin"
    assert track_suffixes("yue", "yale")[TrackKind.ROMAN] == "yue-yale"
    assert track_suffixes("yue", "jyutping")[TrackKind.ROMAN] == "yue-jyutping"
