from audio_tool.common.text import to_traditional
from audio_tool.transcribe.romanize.chinese import cantonese, pinyin


def test_to_traditional():
    assert to_traditional("我爱你", "zh") == "我愛你"
    assert to_traditional("我爱你", "yue") == "我愛你"


def test_pinyin_tone_marks_spaces_and_passthrough():
    assert pinyin("我愛你") == "wǒ ài nǐ"
    assert pinyin("我愛你 baby") == "wǒ ài nǐ baby"
    assert pinyin("你好，世界") == "nǐ hǎo, shì jiè"
    assert pinyin("真的嗎？好！") == "zhēn de ma? hǎo!"


def test_cantonese_yale_and_jyutping():
    assert cantonese("我愛你", "yale") == ("ngóh oi néih", [])
    assert cantonese("我愛你", "jyutping") == ("ngo5 oi3 nei5", [])
    assert cantonese("一齊唱", "yale")[0] == "yāt chàih cheung"


def test_cantonese_unknown_chars_reported():
    text, unknown = cantonese("我𠮷", "jyutping")
    assert text.startswith("ngo5") and unknown == ["𠮷"]


def test_cantonese_latin_and_punctuation_pass_through():
    assert cantonese("我愛你 baby，好", "jyutping") == ("ngo5 oi3 nei5 baby, hou2", [])


def test_yale_syllabic_ng_and_m_tone_marks_sit_on_the_first_letter():
    from audio_tool.transcribe.romanize.chinese import _yale

    expected = {
        "ng1": "n\u0304g", "ng2": "n\u0301g", "ng3": "ng", "ng4": "n\u0300gh", "ng5": "n\u0301gh", "ng6": "ngh",
        "m4": "m\u0300h", "m5": "\u1e3fh", "m6": "mh",
    }  # fmt: skip
    for jp, yale in expected.items():
        assert _yale(jp) == yale, jp
    assert cantonese("五", "yale")[0] == "n\u0301gh"
    assert cantonese("吳", "yale")[0] == "n\u0300gh"


def test_cantonese_accented_latin_passes_through():
    assert cantonese("café", "jyutping") == ("café", [])


def test_pinyin_cjk_quotes_brackets_and_dashes():
    assert pinyin("「你好」") == '"nǐ hǎo"'
    assert pinyin("你（好）") == "nǐ (hǎo)"
    assert pinyin("你…好") == "nǐ... hǎo"
    assert cantonese("《我愛你》", "jyutping")[0] == '"ngo5 oi3 nei5"'


def test_import_loads_no_chinese_library_for_other_languages():
    import subprocess
    import sys

    code = (
        "import sys; from audio_tool.transcribe.romanize import romanize; romanize('hello','en','yale');"
        "bad=[m for m in ('pypinyin','pycantonese','opencc') if m in sys.modules]; print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
