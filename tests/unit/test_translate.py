import json

from kanagul.config import TRANSLATION_FAILED
from kanagul.models import Caption, FlagReason, TrackKind
from kanagul.ollama_client import OllamaUnavailable
from kanagul.translate import translate_captions, validate_reply


class FakeClient:
    """Records (system, user) prompts. `script` maps a call to a reply or raises."""

    def __init__(self, script=None):
        self.calls: list[tuple[str, str]] = []
        self.script = script or self.echo

    @staticmethod
    def echo(call_no, system, user):
        return reply_for(numbered_ids(user))

    def chat_json(self, model, system, user, temperature=0.2):
        self.calls.append((system, user))
        out = self.script(len(self.calls), system, user)
        if isinstance(out, Exception):
            raise out
        return out


def numbered_ids(user: str) -> list[int]:
    ids = []
    for line in user.splitlines():
        if line.startswith("[") and "]" in line:
            ids.append(int(line[1 : line.index("]")]))
    return ids


def reply_for(ids: list[int]) -> str:
    return json.dumps({"translations": [{"n": n, "en": f"T{n}"} for n in ids]})


def caps(n: int, prefix: str = "歌") -> list[Caption]:
    return [Caption(float(i), float(i) + 1.0, f"{prefix}{i + 1}") for i in range(n)]


def test_validate_reply():
    ok = '{"translations":[{"n":1,"en":"Hi"},{"n":2,"en":"Bye"}]}'
    assert validate_reply(ok, [1, 2]) == {1: "Hi", 2: "Bye"}
    assert validate_reply('{"translations":[{"n":1,"en":"Hi"}]}', [1, 2]) is None
    assert validate_reply('{"translations":[{"n":1,"en":"Hi"},{"n":3,"en":"x"}]}', [1]) is None
    assert validate_reply("not json", [1]) is None


def test_validate_reply_rejects_bad_shapes():
    assert validate_reply('{"translations":[{"n":1,"en":""}]}', [1]) is None
    assert validate_reply('{"translations":[{"n":1,"en":5}]}', [1]) is None
    assert validate_reply('{"translations":[{"n":"1","en":"a"}]}', [1]) is None
    assert validate_reply('{"translations":[{"n":1,"en":"a"},{"n":1,"en":"b"}]}', [1]) is None
    assert validate_reply('[1,2]', [1]) is None
    assert validate_reply('{"translations":5}', [1]) is None


def test_batches_of_20_with_context():
    client = FakeClient()
    translate_captions(client, "m", caps(45), "ja", "speech")
    assert len(client.calls) == 3
    user2 = client.calls[1][1]
    assert numbered_ids(user2) == list(range(21, 41))
    ctx = [ln for ln in user2.splitlines() if ln.startswith("context:")]
    assert ctx == [f"context: 歌{n}" for n in [16, 17, 18, 19, 20, 41, 42, 43, 44, 45]]
    assert not any(ln.startswith("[16]") or ln.startswith("[41]") for ln in user2.splitlines())


def test_output_aligned_and_same_length():
    out = translate_captions(FakeClient(), "m", caps(45), "ja", "speech")
    assert out.texts == [f"T{i}" for i in range(1, 46)]
    assert out.flags == []


def test_latin_lines_skip_llm():
    cs = [Caption(0, 1, "歌1"), Caption(1, 2, "I love you"), Caption(2, 3, "歌3")]
    client = FakeClient()
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert out.texts == ["T1", "I love you", "T3"]
    assert numbered_ids(client.calls[0][1]) == [1, 3]
    assert all("[2]" not in user for _, user in client.calls)


def test_all_latin_makes_no_calls():
    client = FakeClient()
    out = translate_captions(client, "m", [Caption(0, 1, "Hello")], "ja", "speech")
    assert out.texts == ["Hello"]
    assert client.calls == []


def test_music_mode_translates_repeats_once():
    a, b = "同じ歌詞", "別の歌詞"
    cs = [Caption(0, 1, a), Caption(1, 2, b), Caption(2, 3, f" {a} "), Caption(3, 4, a)]
    client = FakeClient()
    out = translate_captions(client, "m", cs, "ja", "music")
    assert numbered_ids(client.calls[0][1]) == [1, 2]
    assert out.texts[0] == out.texts[2] == out.texts[3] == "T1"
    assert out.texts[1] == "T2"


def test_speech_mode_does_not_dedupe():
    cs = [Caption(0, 1, "同じ"), Caption(1, 2, "同じ")]
    client = FakeClient()
    translate_captions(client, "m", cs, "ja", "speech")
    assert numbered_ids(client.calls[0][1]) == [1, 2]


def test_retry_then_per_caption_then_placeholder():
    cs = caps(3)

    def script(call_no, system, user):
        ids = numbered_ids(user)
        if len(ids) == 3:  # batch attempts (first and retry) are invalid
            return "garbage"
        if ids == [2]:
            return "still garbage"
        return reply_for(ids)

    client = FakeClient(script)
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert len(client.calls) == 2 + 3
    assert out.texts == ["T1", TRANSLATION_FAILED, "T3"]
    by_reason = {(f.reason, f.time) for f in out.flags}
    assert by_reason == {
        (FlagReason.TRANSLATION_RETRIED, cs[0].start),
        (FlagReason.TRANSLATION_FAILED, cs[1].start),
        (FlagReason.TRANSLATION_RETRIED, cs[2].start),
    }
    failed = next(f for f in out.flags if f.reason == FlagReason.TRANSLATION_FAILED)
    assert failed.track == TrackKind.EN
    assert failed.text == "歌2"


def test_retry_succeeds_on_second_batch_attempt():
    def script(call_no, system, user):
        return "garbage" if call_no == 1 else reply_for(numbered_ids(user))

    client = FakeClient(script)
    out = translate_captions(client, "m", caps(2), "ja", "speech")
    assert out.texts == ["T1", "T2"]
    assert len(client.calls) == 2
    assert {f.reason for f in out.flags} == {FlagReason.TRANSLATION_RETRIED}


def test_client_dies_mid_run_fills_placeholders():
    def script(call_no, system, user):
        if call_no >= 2:
            return OllamaUnavailable("gone")
        return reply_for(numbered_ids(user))

    cs = caps(45)
    client = FakeClient(script)
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert out.texts[:20] == [f"T{i}" for i in range(1, 21)]
    assert out.texts[20:] == [TRANSLATION_FAILED] * 25
    failed = [f for f in out.flags if f.reason == FlagReason.TRANSLATION_FAILED]
    assert [f.time for f in failed] == [c.start for c in cs[20:]]
    assert len(client.calls) == 2  # nothing is sent after the client died


def test_batch_callback():
    seen = []
    translate_captions(FakeClient(), "m", caps(45), "ja", "speech", on_batch=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_prompt_mentions_style_and_english_passthrough():
    client = FakeClient()
    translate_captions(client, "m", caps(1), "ko", "speech")
    speech_system = client.calls[0][0]
    for word in ("faithful", "plain", "concise subtitle English"):
        assert word in speech_system
    assert "unchanged" in speech_system
    assert "lyrics" not in speech_system

    client = FakeClient()
    translate_captions(client, "m", caps(1), "ko", "music")
    assert "lyrics" in client.calls[0][0]


def test_reference_pairs_are_in_the_system_prompt():
    client = FakeClient()
    ref = [("元の一", "Original one"), ("元の二", "Original two")]
    translate_captions(client, "m", caps(2), "ja", "music", reference=ref)
    system = client.calls[0][0]
    assert "Published translation of this song" in system
    assert "元の一 -> Original one" in system and "元の二 -> Original two" in system
    assert '"translations"' in system


def test_no_reference_leaves_prompt_unchanged():
    a, b = FakeClient(), FakeClient()
    translate_captions(a, "m", caps(2), "ja", "music")
    translate_captions(b, "m", caps(2), "ja", "music", reference=[])
    assert a.calls == b.calls
    assert "Published translation" not in a.calls[0][0]


def test_reference_is_truncated_to_200_pairs():
    client = FakeClient()
    ref = [(f"歌{n}", f"Line {n}") for n in range(250)]
    translate_captions(client, "m", caps(1), "ja", "music", reference=ref)
    system = client.calls[0][0]
    assert "歌199 -> Line 199" in system
    assert "歌200 -> Line 200" not in system
