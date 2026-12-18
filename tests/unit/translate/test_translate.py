import json

from audio_tool.translate.config import TRANSLATION_FAILED
from audio_tool.common.models import Caption, FlagReason, TrackKind
from audio_tool.translate.ollama_client import OllamaUnavailable
from audio_tool.translate.translator import (
    format_english,
    plan_groups,
    reading_speed_flags,
    translate_captions,
    validate_reply,
)


class FakeClient:
    """Records (system, user) prompts. `script` maps a call to a reply or raises."""

    def __init__(self, script=None):
        self.calls: list[tuple[str, str]] = []
        self.meta: list[dict] = []  # temperature and schema of each call
        self.script = script or self.echo

    @staticmethod
    def echo(call_no, system, user):
        if '"summary"' in system:
            return MEANING
        return reply_for(numbered_ids(user))

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        self.calls.append((system, user))
        self.meta.append({"temperature": temperature, "schema": schema})
        out = self.script(len(self.calls), system, user)
        if isinstance(out, Exception):
            raise out
        return out


MEANING = json.dumps(
    {"summary": "A farewell in the rain.", "perspective": "I to you", "notes": [{"n": 2, "note": "rain means tears"}]}
)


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


def test_validate_reply_keeps_only_valid_expected_numbers():
    ok = '{"translations":[{"n":1,"en":"Hi"},{"n":2,"en":"Bye"}]}'
    assert validate_reply(ok, [1, 2]) == {1: "Hi", 2: "Bye"}
    assert validate_reply('{"translations":[{"n":1,"en":"Hi"}]}', [1, 2]) == {1: "Hi"}
    assert validate_reply('{"translations":[{"n":1,"en":"Hi"},{"n":3,"en":"x"}]}', [1]) == {1: "Hi"}
    assert validate_reply("not json", [1]) == {}


def test_validate_reply_rejects_bad_shapes():
    assert validate_reply('{"translations":[{"n":1,"en":""}]}', [1]) == {}
    assert validate_reply('{"translations":[{"n":1,"en":5}]}', [1]) == {}
    assert validate_reply('{"translations":[{"n":"1","en":"a"}]}', [1]) == {}
    assert validate_reply('{"translations":[{"n":true,"en":"a"}]}', [1]) == {}
    assert validate_reply('{"translations":[{"n":1,"en":"a"},{"n":1,"en":"b"}]}', [1]) == {}
    assert validate_reply('[1,2]', [1]) == {}
    assert validate_reply('{"translations":5}', [1]) == {}


def test_plan_groups_stanzas_by_gap_and_max():
    cs = [Caption(0, 1, "a"), Caption(1.5, 2.5, "b"), Caption(4.5, 5, "c"), Caption(5, 6, "d")]
    assert plan_groups(cs, [0, 1, 2, 3], "music") == [[0, 1], [2, 3]]  # gap of exactly 2.0 s starts one
    long = [Caption(float(i), i + 1.0, "x") for i in range(30)]
    assert [len(g) for g in plan_groups(long, list(range(30)), "music")] == [12, 12, 6]
    assert [len(g) for g in plan_groups(long, list(range(30)), "speech")] == [20, 10]


def test_plan_groups_gap_is_measured_across_skipped_captions():
    cs = [Caption(0, 1, "a"), Caption(1, 2, "b"), Caption(2.5, 3, "c")]
    assert plan_groups(cs, [0, 2], "music") == [[0, 2]]  # b (a repeat or English) fills the gap


def test_speech_batches_of_20_numbered_from_1_without_context_lines():
    client = FakeClient()
    translate_captions(client, "m", caps(45), "ja", "speech")
    assert len(client.calls) == 3
    assert [numbered_ids(u) for _, u in client.calls] == [list(range(1, 21)), list(range(1, 21)), list(range(1, 6))]
    for _, user in client.calls:
        assert not any(ln.startswith("context:") for ln in user.splitlines())
    first, second = client.calls[0][1], client.calls[1][1]
    assert "Already translated" not in first
    assert "Already translated" in second and "do not output" in second
    assert "- T20" in second  # the previous batch's English is the reference
    assert "[1] \u6b4c21" in second  # numbering restarts, text is the 21st caption


def test_output_aligned_and_same_length():
    out = translate_captions(FakeClient(), "m", caps(45), "ja", "speech")
    assert out.texts == [f"T{n % 20 or 20}" for n in range(1, 46)]
    assert out.flags == []


def test_schema_is_passed_with_exact_count():
    client = FakeClient()
    translate_captions(client, "m", caps(3), "ja", "speech")
    schema = client.meta[0]["schema"]
    arr = schema["properties"]["translations"]
    assert arr["minItems"] == arr["maxItems"] == 3
    assert arr["items"]["properties"]["n"]["enum"] == [1, 2, 3]
    assert client.meta[0]["temperature"] == 0.2


def test_latin_lines_skip_llm():
    cs = [Caption(0, 1, "歌1"), Caption(1, 2, "I love you"), Caption(2, 3, "歌3")]
    client = FakeClient()
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert out.texts == ["T1", "I love you", "T2"]
    assert numbered_ids(client.calls[0][1]) == [1, 2]
    assert "love" not in client.calls[0][1]


def test_all_latin_makes_no_calls():
    client = FakeClient()
    out = translate_captions(client, "m", [Caption(0, 1, "Hello")], "ja", "music")
    assert out.texts == ["Hello"]
    assert client.calls == []


def test_music_mode_translates_repeats_once_and_numbers_without_gaps():
    a, b = "同じ歌詞", "別の歌詞"
    cs = [Caption(0, 1, a), Caption(1, 2, b), Caption(2, 3, f" {a} "), Caption(3, 4, "別の"), Caption(4, 5, a)]
    client = FakeClient()
    out = translate_captions(client, "m", cs, "ja", "music")
    pass2 = [u for s, u in client.calls if '"translations"' in s]
    assert [numbered_ids(u) for u in pass2] == [[1, 2, 3]]
    assert out.texts[0] == out.texts[2] == out.texts[4] == "T1"
    assert out.texts[1] == "T2" and out.texts[3] == "T3"


def test_numbers_map_back_across_stanzas():
    cs = [Caption(0, 1, "歌1"), Caption(1, 2, "歌2"), Caption(10, 11, "歌3"), Caption(11, 12, "歌4")]
    client = FakeClient()
    out = translate_captions(client, "m", cs, "ja", "music")
    pass2 = [u for s, u in client.calls if '"translations"' in s]
    assert [numbered_ids(u) for u in pass2] == [[1, 2], [1, 2]]
    assert out.texts == ["T1", "T2", "T1", "T2"]
    assert "- T1" in pass2[1] and "- T2" in pass2[1]  # stanza 1's English is the reference


def test_speech_mode_does_not_dedupe_and_is_single_pass():
    cs = [Caption(0, 1, "同じ"), Caption(1, 2, "同じ")]
    client = FakeClient()
    translate_captions(client, "m", cs, "ja", "speech")
    assert len(client.calls) == 1
    assert numbered_ids(client.calls[0][1]) == [1, 2]


def test_reply_with_extra_context_like_items_is_ignored_by_number():
    def script(call_no, system, user):
        return json.dumps({"translations": [{"n": n, "en": f"T{n}"} for n in (1, 2, 3, 4, 5)]})

    client = FakeClient(script)
    out = translate_captions(client, "m", caps(2), "ja", "speech")
    assert out.texts == ["T1", "T2"]
    assert len(client.calls) == 1
    assert out.flags == []


def test_partial_reply_retries_only_missing_inside_the_stanza():
    cs = caps(4)

    def script(call_no, system, user):
        ids = numbered_ids(user)
        if call_no == 1:
            return reply_for([1, 3])  # 2 and 4 are missing
        return reply_for(ids)

    client = FakeClient(script)
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert len(client.calls) == 2
    first, retry = client.calls[0][1], client.calls[1][1]
    assert numbered_ids(retry) == [2, 4]
    assert retry != first
    assert "- T1" in retry and "- T3" in retry  # the finished ones are reference only
    assert client.meta[1]["temperature"] == 0.1
    assert client.meta[1]["schema"]["properties"]["translations"]["items"]["properties"]["n"]["enum"] == [2, 4]
    assert out.texts == ["T1", "T2", "T3", "T4"]
    assert {(f.reason, f.time) for f in out.flags} == {
        (FlagReason.TRANSLATION_RETRIED, cs[1].start),
        (FlagReason.TRANSLATION_RETRIED, cs[3].start),
    }


def test_unusable_reply_retries_everything_once_then_placeholders():
    cs = caps(3)

    def script(call_no, system, user):
        return "garbage" if call_no == 1 or numbered_ids(user) == [2] else reply_for(numbered_ids(user))

    client = FakeClient(script)
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert len(client.calls) == 2  # one retry, never isolated lines
    assert client.calls[1][1] != client.calls[0][1] or client.meta[1] != client.meta[0]
    assert out.texts == ["T1", "T2", "T3"]

    client = FakeClient(lambda c, s, u: "garbage")
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert len(client.calls) == 2
    assert out.texts == [TRANSLATION_FAILED] * 3
    assert {f.reason for f in out.flags} == {FlagReason.TRANSLATION_FAILED}
    failed = out.flags[1]
    assert failed.track == TrackKind.EN and failed.text == "歌2"


def test_still_missing_after_retry_gets_placeholder_and_flag():
    cs = caps(3)

    def script(call_no, system, user):
        return reply_for([n for n in numbered_ids(user) if n != 2])

    client = FakeClient(script)
    out = translate_captions(client, "m", cs, "ja", "speech")
    assert len(client.calls) == 2
    assert out.texts == ["T1", TRANSLATION_FAILED, "T3"]
    assert {(f.reason, f.time) for f in out.flags} == {(FlagReason.TRANSLATION_FAILED, cs[1].start)}


def test_retry_succeeds_on_second_attempt():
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


def test_batch_callback_counts_stanzas_in_music_mode():
    seen = []
    translate_captions(FakeClient(), "m", caps(45), "ja", "speech", on_batch=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 3), (2, 3), (3, 3)]
    seen.clear()
    translate_captions(FakeClient(), "m", caps(25), "ja", "music", on_batch=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 3), (2, 3), (3, 3)]  # 12 + 12 + 1


def test_two_pass_meaning_goes_into_stanza_prompts():
    client = FakeClient()
    translate_captions(client, "m", caps(3), "ko", "music")
    assert len(client.calls) == 2
    pass1_system, pass1_user = client.calls[0]
    assert numbered_ids(pass1_user) == [1, 2, 3]  # the whole song at once
    assert client.meta[0]["schema"]["required"] == ["summary", "perspective", "notes"]
    system = client.calls[1][0]
    assert "A farewell in the rain." in system
    assert "Perspective: I to you" in system
    assert "[2] rain means tears" in system
    assert "rain means" not in client.calls[1][1]


def test_notes_are_mapped_to_the_stanza_numbers():
    cs = [Caption(0, 1, "歌1"), Caption(1, 2, "歌2"), Caption(10, 11, "歌3"), Caption(11, 12, "歌4")]
    meaning = json.dumps({"summary": "S", "perspective": "P", "notes": [{"n": 4, "note": "fourth"}, {"n": 9, "note": "off"}]})

    def script(call_no, system, user):
        return meaning if '"summary"' in system else reply_for(numbered_ids(user))

    client = FakeClient(script)
    translate_captions(client, "m", cs, "ja", "music")
    assert "fourth" not in client.calls[1][0]
    assert "[2] fourth" in client.calls[2][0]  # caption 4 is item 2 of the second stanza
    assert "off" not in client.calls[2][0]


def test_pass_one_failure_still_runs_pass_two_without_notes():
    for bad in ("garbage", '{"summary":"x"}', OllamaUnavailable("once")):

        def script(call_no, system, user, bad=bad):
            if call_no == 1:
                return bad
            return reply_for(numbered_ids(user))

        client = FakeClient(script)
        out = translate_captions(client, "m", caps(2), "ja", "music")
        assert out.texts == ["T1", "T2"], bad
        assert out.flags == []
        assert "Song summary" not in client.calls[1][0] and "Perspective" not in client.calls[1][0]


def test_speech_mode_has_no_meaning_pass():
    client = FakeClient()
    translate_captions(client, "m", caps(2), "ja", "speech")
    assert len(client.calls) == 1
    assert '"summary"' not in client.calls[0][0]


def test_music_formatting_applied_to_generated_lines_only():
    def script(call_no, system, user):
        if '"summary"' in system:
            return MEANING
        return json.dumps({"translations": [{"n": 1, "en": "the rain keeps falling."}, {"n": 2, "en": "Still waiting..."}]})

    cs = [Caption(0, 1, "歌1"), Caption(1, 2, "歌2"), Caption(2, 3, "sing it loud.")]
    out = translate_captions(FakeClient(script), "m", cs, "ja", "music")
    assert out.texts == ["The rain keeps falling", "Still waiting...", "sing it loud."]
    speech = translate_captions(FakeClient(script), "m", cs[:2], "ja", "speech")
    assert speech.texts == ["the rain keeps falling.", "Still waiting..."]


def test_format_english_rules():
    assert format_english("don't go.") == "Don't go"
    assert format_english("where are you?") == "Where are you?"
    assert format_english("stay!") == "Stay!"
    assert format_english("stay\u2026") == "Stay\u2026"
    assert format_english("wait...") == "Wait..."
    assert format_english("Hello. Bye.") == "Hello. Bye"
    assert format_english('"hush," she said.') == '"Hush," she said'
    assert format_english("1, 2, 3.") == "1, 2, 3"
    assert format_english(TRANSLATION_FAILED) == "[Translation failed]"  # callers never format placeholders


def test_placeholders_are_not_formatted():
    out = translate_captions(FakeClient(lambda c, s, u: "garbage" if '"summary"' not in s else MEANING), "m", caps(1), "ja", "music")
    assert out.texts == [TRANSLATION_FAILED]


def test_reading_speed_flags():
    native = [Caption(0, 1, "歌1"), Caption(1, 3, "歌2"), Caption(3, 4, "歌3")]
    english = [
        Caption(0, 1, "x" * 21),
        Caption(1, 3, "y" * 20 + "\n" + "z" * 20),  # 40 characters over 2 s is exactly 20 per second
        Caption(3, 4, TRANSLATION_FAILED + "!" * 30),
    ]
    flags = reading_speed_flags(native, english)
    assert [(f.time, f.reason, f.track) for f in flags] == [
        (0, FlagReason.READING_SPEED, TrackKind.EN),
        (3, FlagReason.READING_SPEED, TrackKind.EN),
    ]
    assert flags[0].text == "歌1" and "21.0" in flags[0].detail
    assert reading_speed_flags(native[:1], [Caption(0, 1, TRANSLATION_FAILED)]) == []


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
    music = client.calls[1][0]
    assert "lyrics" in music and "unchanged" in music
    for rule in ("imagery", "gender", "perspective", "42 characters", "rhymes", "wordplay", "speech level"):
        assert rule in music


def test_known_english_is_not_sent_and_not_flagged():
    client = FakeClient()
    out = translate_captions(client, "m", caps(3), "ja", "speech", known=["Pub", None, None])
    assert out.texts == ["Pub", "T1", "T2"]
    [(_, user)] = client.calls
    assert "歌1" not in user and "歌2" in user


def test_known_english_gets_no_failed_flag_when_the_client_dies():
    client = FakeClient(lambda *a: OllamaUnavailable("down"))
    out = translate_captions(client, "m", caps(3), "ja", "music", known=[None, "Pub", None])
    assert out.texts[1] == "Pub"
    assert [f.time for f in out.flags] == [0.0, 2.0]
    assert out.flagged == [0, 2]


def test_flagged_gives_the_caption_index_of_each_flag():
    def script(n, system, user):
        ids = numbered_ids(user)
        return reply_for(ids[1:]) if n == 1 else reply_for(ids)  # item 1 is missing on the first try

    out = translate_captions(FakeClient(script), "m", caps(3), "ja", "speech")
    assert [f.reason for f in out.flags] == [FlagReason.TRANSLATION_RETRIED]
    assert out.flagged == [0]


def test_model_english_is_flattened_to_one_line():
    reply = json.dumps({"translations": [{"n": 1, "en": "a\n\nb"}, {"n": 2, "en": " c \r\n d "}]})
    assert validate_reply(reply, [1, 2]) == {1: "a b", 2: "c d"}
