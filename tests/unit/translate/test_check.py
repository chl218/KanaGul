import json

from audio_tool.common.models import Caption, FlagReason, TrackKind
from audio_tool.translate.ollama_client import OllamaUnavailable
from audio_tool.translate.check import check_translations


class FakeClient:
    def __init__(self, script):
        self.calls: list[tuple[str, str]] = []
        self.meta: list[dict] = []
        self.script = script

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        self.calls.append((system, user))
        self.meta.append({"temperature": temperature, "schema": schema})
        out = self.script(len(self.calls), system, user)
        if isinstance(out, Exception):
            raise out
        return out


def numbered_ids(user: str) -> list[int]:
    return [int(line[1 : line.index("]")]) for line in user.splitlines() if line.startswith("[")]


def results(items) -> str:
    return json.dumps({"results": [{"n": n, "ok": ok, "reason": r} for n, ok, r in items]})


def full(items) -> str:
    return json.dumps(
        {"results": [{"n": n, "ok": True, "reason": "", "perspective_flip": f, "stiff": st} for n, f, st in items]}
    )


def caps(n):
    return [Caption(float(i), float(i) + 1.0, f"歌{i + 1}") for i in range(n)]


def all_ok(call_no, system, user):
    return results([(n, True, "") for n in numbered_ids(user)])


def test_check_flags_mismatch_and_skips():
    def script(call_no, system, user):
        return results([(n, n != 2, "" if n != 2 else "says goodbye, not hello") for n in numbered_ids(user)])

    client = FakeClient(script)
    english = ["Hello", "Hello", "Sky"]
    flags = check_translations(client, "m", caps(3), english, set())
    assert len(flags) == 1
    f = flags[0]
    assert (f.time, f.track, f.reason, f.detail) == (1.0, TrackKind.EN, FlagReason.CHECK_MISMATCH, "says goodbye, not hello")
    assert f.text == "歌2"
    assert english == ["Hello", "Hello", "Sky"]

    client2 = FakeClient(script)
    flags2 = check_translations(client2, "m", caps(3), english, {2})
    assert numbered_ids(client2.calls[0][1]) == [1, 2]  # numbered per request, caption 2 is left out
    assert "歌2" not in client2.calls[0][1] and "歌3" in client2.calls[0][1]
    assert [(f.time, f.text) for f in flags2] == [(2.0, "歌3")]  # request item 2 maps back to caption 3


def test_check_batches_numbered_from_1_without_context_lines():
    client = FakeClient(all_ok)
    batches = []
    check_translations(client, "m", caps(25), ["x"] * 25, set(), on_batch=lambda b, t: batches.append((b, t)))
    assert [numbered_ids(u) for _, u in client.calls] == [list(range(1, 21)), list(range(1, 6))]
    assert not any(line.startswith("context:") for _, u in client.calls for line in u.splitlines())
    assert batches == [(1, 2), (2, 2)]
    schema = client.meta[0]["schema"]["properties"]["results"]
    assert schema["minItems"] == schema["maxItems"] == 20
    assert {"perspective_flip", "stiff"} <= set(schema["items"]["properties"])


def test_check_music_mode_checks_by_stanza_and_maps_back():
    cs = [Caption(0, 1, "歌1"), Caption(1, 2, "歌2"), Caption(10, 11, "歌3")]

    def script(call_no, system, user):
        ids = numbered_ids(user)
        return results([(n, not (call_no == 2 and n == 1), "off") for n in ids])

    client = FakeClient(script)
    flags = check_translations(client, "m", cs, ["a", "b", "c"], set(), mode="music")
    assert [numbered_ids(u) for _, u in client.calls] == [[1, 2], [1]]
    assert [(f.time, f.reason, f.text) for f in flags] == [(10, FlagReason.CHECK_MISMATCH, "歌3")]


def test_check_perspective_and_stiff_flags_in_music_mode():
    def script(call_no, system, user):
        return full([(1, True, False), (2, False, True), (3, True, True)])

    flags = check_translations(FakeClient(script), "m", caps(3), ["a", "b", "c"], set(), mode="music")
    assert [(f.time, f.reason, f.track) for f in flags] == [
        (0.0, FlagReason.PERSPECTIVE_FLIP, TrackKind.EN),
        (1.0, FlagReason.STIFF_ENGLISH, TrackKind.EN),
        (2.0, FlagReason.PERSPECTIVE_FLIP, TrackKind.EN),
        (2.0, FlagReason.STIFF_ENGLISH, TrackKind.EN),
    ]
    assert check_translations(FakeClient(script), "m", caps(3), ["a", "b", "c"], set()) == []  # speech: not asked


def test_check_prompt_has_ambiguity_rule():
    client = FakeClient(all_ok)
    check_translations(client, "m", caps(1), ["x"], set())
    system = client.calls[0][0].lower()
    for word in ("subject", "pronoun", "gender", "number", "perspective_flip", "stiff"):
        assert word in system


def test_check_partial_reply_retries_only_missing():
    def script(call_no, system, user):
        return results([(1, True, "")]) if call_no == 1 else results([(n, True, "") for n in numbered_ids(user)])

    client = FakeClient(script)
    assert check_translations(client, "m", caps(3), ["a", "b", "c"], set()) == []
    assert numbered_ids(client.calls[1][1]) == [2, 3]
    assert client.meta[1]["temperature"] == 0.1


def test_check_prompt_treats_captions_as_data():
    client = FakeClient(all_ok)
    check_translations(client, "m", caps(1), ["x"], set())
    system = client.calls[0][0].lower()
    assert "data" in system and "ignore" in system


def test_check_invalid_once_then_valid_has_no_flag():
    def script(call_no, system, user):
        return "nope" if call_no == 1 else all_ok(call_no, system, user)

    client = FakeClient(script)
    assert check_translations(client, "m", caps(2), ["a", "b"], set()) == []
    assert len(client.calls) == 2


def test_check_invalid_twice_gives_check_failed():
    client = FakeClient(lambda c, s, u: "nope")
    flags = check_translations(client, "m", caps(25), ["x"] * 25, set())
    assert [(f.reason, f.detail, f.time, f.track) for f in flags[:1]] == [
        (FlagReason.CHECK_FAILED, "captions 1–20", 0.0, TrackKind.EN)
    ]
    assert [f.detail for f in flags] == ["captions 1–20", "captions 21–25"]
    assert len(client.calls) == 4


def test_check_rejects_bad_types():
    bad = [
        '{"results":[{"n":true,"ok":true,"reason":""}]}',
        '{"results":[{"n":1,"ok":"yes","reason":""}]}',
        '{"results":[{"n":1,"ok":1,"reason":""}]}',
        '{"results":[{"n":1,"ok":true,"reason":5}]}',
        '{"results":[{"n":1,"ok":true,"reason":""},{"n":1,"ok":true,"reason":""}]}',
        '{"results":[{"n":2,"ok":true,"reason":""}]}',
        '{"results":[]}',
        "[]",
    ]
    for reply in bad:
        flags = check_translations(FakeClient(lambda c, s, u, r=reply: r), "m", caps(1), ["x"], set())
        assert [f.reason for f in flags] == [FlagReason.CHECK_FAILED], reply


def test_check_ollama_dies_mid_run():
    def script(call_no, system, user):
        return all_ok(call_no, system, user) if call_no == 1 else OllamaUnavailable("down")

    client = FakeClient(script)
    flags = check_translations(client, "m", caps(65), ["x"] * 65, set())
    assert [(f.reason, f.detail) for f in flags] == [
        (FlagReason.CHECK_FAILED, "captions 21–40"),
        (FlagReason.CHECK_FAILED, "captions 41–60"),
        (FlagReason.CHECK_FAILED, "captions 61–65"),
    ]
    assert len(client.calls) == 2
