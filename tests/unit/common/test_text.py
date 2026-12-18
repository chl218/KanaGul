import pytest

from audio_tool.common.text import unwrap_text


@pytest.mark.parametrize(
    "wrapped, lang, expected",
    [
        ("君の声が\n聞こえる", "ja", "君の声が聞こえる"),
        ("tell me\nwhy", "ja", "tell me why"),
        ("tell\nme", "ja", "tell me"),
        ("夜の I need\nあなた", "ja", "夜の I need あなた"),
        ("너의 목소리가\n들려", "ko", "너의 목소리가 들려"),
        ("我聽到\n你的聲音", "zh", "我聽到你的聲音"),
        ("one line", "ja", "one line"),
        ("", "ja", ""),
    ],
)
def test_unwrap_text(wrapped, lang, expected):
    assert unwrap_text(wrapped, lang) == expected
