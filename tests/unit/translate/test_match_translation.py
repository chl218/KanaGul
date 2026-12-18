import json

from audio_tool.translate.config import MATCH_MARGIN, MATCH_NATIVE_SIM
from audio_tool.translate.match_translation import match_published, split_published
from audio_tool.common.models import Caption, FlagReason, TrackKind
from audio_tool.translate.ollama_client import OllamaUnavailable


class FakeClient:
    """Returns scripted replies in order; records each call's user prompt, temperature and schema."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        self.calls.append({"system": system, "user": user, "temperature": temperature, "schema": schema})
        out = self.replies.pop(0)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else json.dumps(out)


def matches(*pairs):
    return {"matches": [{"n": n, "lines": lines} for n, lines in pairs]}


def caps(natives):
    return [Caption(float(i), float(i) + 0.9, t) for i, t in enumerate(natives)]


def run(natives, file_lines, replies, file_natives=None, mode="music"):
    client = FakeClient(replies)
    drafts = [f"draft {i + 1}" for i in range(len(natives))]
    out = match_published(client, "m", caps(natives), list(natives), drafts, file_lines, "ja", mode, file_natives=file_natives)
    return out, client


FILE4 = ["Line one", "Line two", "Line three", "Line four"]


def test_config_values():
    assert MATCH_MARGIN == 6
    assert MATCH_NATIVE_SIM == 0.6


def test_one_to_one():
    out, client = run(["あ", "い", "う", "え"], FILE4, [matches((1, [1]), (2, [2]), (3, [3]), (4, [4]))])
    assert out.texts == FILE4
    assert out.from_file == [True] * 4
    assert out.flags == []
    assert len(client.calls) == 1
    user = client.calls[0]["user"]
    assert "1: あ | draft: draft 1" in user
    assert "L3: Line three" in user
    assert client.calls[0]["schema"] is not None


def test_merge_joins_two_lines():
    out, _ = run(["あい", "う"], ["Line one", "Line two", "Line three"], [matches((1, [1, 2]), (2, [3]))])
    assert out.texts == ["Line one Line two", "Line three"]
    assert out.from_file == [True, True]


def test_split_shares_one_line():
    out, _ = run(["あ", "い", "う"], ["Line one", "Line two"], [matches((1, [1]), (2, [1]), (3, [2]))])
    assert out.texts == ["Line one", "Line one", "Line two"]
    assert out.from_file == [True, True, True]


def test_backward_jump_falls_back_to_draft_with_flag():
    out, _ = run(["あ", "い", "う"], FILE4, [matches((1, [3]), (2, [1]), (3, [4]))])
    assert out.texts == ["Line three", "draft 2", "Line four"]
    assert out.from_file == [True, False, True]
    assert out.proposed == [[2], [0], [3]]  # 0-based lines before the forward check, for diagnosis
    [flag] = out.flags
    assert flag.reason == FlagReason.PUBLISHED_UNMATCHED
    assert flag.track == TrackKind.EN
    assert flag.time == 1.0 and flag.text == "い" and flag.detail == "draft 2"
    assert FlagReason.PUBLISHED_UNMATCHED.value == "not from the published translation"


def test_chorus_reuses_earlier_english_when_file_wrote_it_once():
    natives = ["さび", "あ", "さび！"]  # the same text once punctuation is normalized away
    out, _ = run(natives, ["Chorus", "Verse"], [matches((1, [1]), (2, [2]), (3, [1]))])
    assert out.texts == ["Chorus", "Verse", "Chorus"]
    assert out.from_file == [True, True, True]
    assert out.flags == []


def test_chorus_with_empty_match_also_reuses():
    out, _ = run(["さび", "あ", "さび"], ["Chorus", "Verse"], [matches((1, [1]), (2, [2]), (3, []))])
    assert out.texts == ["Chorus", "Verse", "Chorus"]


def test_empty_match_falls_back_with_flag():
    out, _ = run(["あ", "い"], ["Line one", "Line two"], [matches((1, [1]), (2, []))])
    assert out.texts == ["Line one", "draft 2"]
    assert out.from_file == [True, False]
    assert [f.reason for f in out.flags] == [FlagReason.PUBLISHED_UNMATCHED]


def test_invalid_reply_retries_once_then_falls_back():
    out, client = run(["あ", "い"], ["Line one", "Line two"], ["not json", matches((1, [1]))])  # second misses n=2
    assert len(client.calls) == 2
    assert client.calls[0]["temperature"] == 0.2 and client.calls[1]["temperature"] == 0.1
    assert out.texts == ["draft 1", "draft 2"]
    assert out.from_file == [False, False]
    assert len(out.flags) == 2


def test_invalid_then_valid_retry_is_used():
    out, client = run(["あ", "い"], ["Line one", "Line two"], [matches((1, [1]), (1, [2])), matches((1, [1]), (2, [2]))])
    assert len(client.calls) == 2
    assert out.texts == ["Line one", "Line two"]


def test_line_outside_window_is_rejected():
    # 3 stanzas of 1 caption over a 30-line file: stanza 1's window is lines 1..16 (share 1..10, plus 6)
    natives = ["あ", "い", "う"]
    cs = [Caption(0.0, 1.0, "あ"), Caption(10.0, 11.0, "い"), Caption(20.0, 21.0, "う")]
    lines = [f"Line {k}" for k in range(1, 31)]
    client = FakeClient([matches((1, [17])), matches((1, [17])), matches((1, [15])), matches((1, [25]))])
    out = match_published(client, "m", cs, natives, ["d1", "d2", "d3"], lines, "ja", "music")
    assert out.texts == ["d1", "Line 15", "Line 25"]
    assert "L16: Line 16" in client.calls[0]["user"] and "L17:" not in client.calls[0]["user"]
    assert len(client.calls) == 4  # stanza 1 retried once


def test_native_assist_matches_without_llm():
    file_lines = ["Line one", "Line two", "Line three"]
    file_natives = {0: "こんにちは世界", 1: "さようなら", 2: "ありがとう"}
    out, client = run(["こんにちは世界!", "さようなら", "ありがと"], file_lines, [], file_natives=file_natives)
    assert out.texts == file_lines
    assert client.calls == []


def test_native_assist_sends_only_the_rest_to_llm():
    file_lines = ["Line one", "Line two"]
    file_natives = {0: "こんにちは世界"}
    out, client = run(["こんにちは世界", "まったく別"], file_lines, [matches((1, [2]))], file_natives=file_natives)
    assert out.texts == file_lines
    [call] = client.calls
    assert "こんにちは世界 |" not in call["user"] and "1: まったく別 | draft: draft 2" in call["user"]
    assert "native: こんにちは世界" in call["user"]


def test_ollama_down_falls_back_to_drafts():
    out, _ = run(["あ", "い"], ["Line one", "Line two"], [OllamaUnavailable("down")])
    assert out.texts == ["draft 1", "draft 2"]
    assert len(out.flags) == 2


def test_split_published_separates_native_lines():
    english, natives = split_published(["こんにちは", "Hello", "世界", "World", "Extra"])
    assert english == ["Hello", "World", "Extra"]
    assert natives == {0: "こんにちは", 1: "世界"}


def test_split_published_english_only_and_native_after():
    assert split_published(["Hello", "World"]) == (["Hello", "World"], {})
    english, natives = split_published(["Hello", "こんにちは"])
    assert english == ["Hello"] and natives == {0: "こんにちは"}


def test_read_published_uses_bilingual_pairs_and_plain_files(tmp_path):
    from audio_tool.translate.match_translation import read_published

    bi = tmp_path / "bi.en.txt"
    bi.write_text("\ufeffこんにちは\r\nHello\r\n\r\n世界\r\nWorld\r\n", encoding="utf-8")
    assert read_published(bi) == (["Hello", "World"], {0: "こんにちは", 1: "世界"})
    plain = tmp_path / "plain.en.txt"
    plain.write_text("Hello\n\nWorld\n", encoding="utf-8")
    assert read_published(plain) == (["Hello", "World"], {})
