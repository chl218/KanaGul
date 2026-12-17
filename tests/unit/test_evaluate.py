"""The accuracy metrics, on invented data."""

import json

import pytest

from kanagul import evaluate as ev
from kanagul.models import Caption
from kanagul.ollama_client import OllamaUnavailable


def test_module_imports_nothing_heavy_at_top_level():
    src = open(ev.__file__, encoding="utf-8").read()
    head = src.split("\ndef ", 1)[0]
    for heavy in ("torch", "stable_whisper", "faster_whisper", "opencc", "kanagul.cli"):
        assert f"import {heavy}" not in head and f"from {heavy}" not in head, heavy


# ------------------------------------------------------------------ spans and formatting


def test_constants():
    assert ev.ONSET_EARLY_S == 0.1 and ev.ACCURACY_TARGET == 0.98


def test_sung_spans_cap_at_eight_seconds_or_next_start():
    assert ev.sung_spans([10.0, 12.0, 30.0]) == [(10.0, 12.0), (12.0, 20.0), (30.0, 38.0)]
    assert ev.sung_spans([]) == []


def test_time_formats():
    assert ev.fmt_time(75.34) == "01:15.3"
    assert ev.fmt_signed(0.42) == "+0.42 s"
    assert ev.fmt_signed(-0.1) == "-0.10 s"
    assert ev.fmt_stamp(75.34, 0.42) == "01:15.3 (+0.42 s)"


# ------------------------------------------------------------------ onset


def test_onset_window_edges():
    refs = [10.0, 20.0, 30.0, 40.0, 50.0]
    caps = [10.0, 19.9, 30.001, 39.85, 50.5]  # exact, exactly 0.1 early, 1 ms late, 0.15 early, late
    r = ev.onset_accuracy(refs, caps)
    assert r.total == 5 and r.hits == 2
    assert r.pct == pytest.approx(0.4)
    assert [round(e, 3) for _, e in r.late] == [0.001, 0.5]
    assert [t for t, _ in r.late] == [30.0, 50.0]
    assert [round(e, 3) for _, e in r.too_early] == [-0.15]


def test_onset_uses_the_caption_nearest_to_the_window():
    r = ev.onset_accuracy([10.0], [9.6, 10.2])  # 0.3 early vs 0.2 late: the late one is nearer
    assert r.hits == 0 and r.late == [(10.0, pytest.approx(0.2))]
    r = ev.onset_accuracy([10.0], [9.6, 9.95, 10.2])  # one inside the window beats the others
    assert r.hits == 1 and r.errors == [pytest.approx(-0.05)]


def test_onset_median_and_empty():
    r = ev.onset_accuracy([1.0, 2.0, 3.0], [0.9, 2.0, 2.8])
    assert r.median_error == pytest.approx(-0.1)
    assert ev.onset_accuracy([], [1.0]).pct == 1.0
    none = ev.onset_accuracy([1.0], [])
    assert none.hits == 0 and none.median_error is None


# ------------------------------------------------------------------ coverage


def test_coverage_and_uncovered_stretches():
    spans = [(0.0, 4.0), (4.0, 12.0)]
    caps = [Caption(0.0, 3.0, "a"), Caption(2.5, 4.0, "b"), Caption(8.0, 9.0, "c")]
    r = ev.vocal_coverage(spans, caps)
    assert r.total_s == 12.0
    assert r.covered_s == pytest.approx(5.0)
    assert r.pct == pytest.approx(5 / 12)
    assert r.uncovered == [(4.0, 8.0), (9.0, 12.0)]


def test_coverage_ignores_short_gaps_and_clips_to_spans():
    spans = [(0.0, 10.0)]
    caps = [Caption(-5.0, 4.5, "a"), Caption(5.2, 20.0, "b")]
    r = ev.vocal_coverage(spans, caps)
    assert r.uncovered == []  # the 0.7 s gap is under 1.0 s
    assert r.covered_s == pytest.approx(9.3)
    assert ev.vocal_coverage([], caps).pct == 1.0


# ------------------------------------------------------------------ CER


def test_levenshtein_known_cases():
    assert ev.levenshtein("kitten", "sitting") == 3
    assert ev.levenshtein("", "abc") == 3
    assert ev.levenshtein("abc", "") == 3
    assert ev.levenshtein("same", "same") == 0
    assert ev.levenshtein(["a", "b"], ["a", "c", "b"]) == 1


def test_transcription_accuracy():
    assert ev.transcription_accuracy(["Hello, World"], ["hello world"]) == 1.0  # normalized
    assert ev.transcription_accuracy(["abcd"], ["abxd"]) == pytest.approx(0.75)
    assert ev.transcription_accuracy([], ["abc"]) == 0.0
    assert ev.transcription_accuracy([], []) == 1.0
    assert ev.transcription_accuracy(["zzzzzzzz"], ["ab"]) == 0.0  # CER above 1 clamps to 0
    assert ev.transcription_accuracy(["ab", "cd"], ["abc", "d"]) == 1.0  # compared concatenated


def test_transcription_accuracy_converts_the_reference_to_traditional():
    table = {"爱": "愛"}

    def conv(text):
        return "".join(table.get(c, c) for c in text)

    assert ev.transcription_accuracy(["愛你"], ["爱你"], convert=conv) == 1.0
    assert ev.transcription_accuracy(["愛你"], ["爱你"]) == pytest.approx(0.5)


def test_roman_accuracy_is_syllable_based_and_ignores_tone_marks():
    ref = ["Néih hóu", "ngóh"]
    assert ev.roman_accuracy(["neih hou ngoh"], ref) == 1.0
    assert ev.roman_accuracy(["neih-hou"], ref) == pytest.approx(2 / 3)
    assert ev.roman_accuracy([], []) == 1.0


# ------------------------------------------------------------------ English pairing and judging


def test_english_units_group_fragments_and_count_unplaced():
    spans = [(0,), (0,), None, (1, 2), (3,)]
    line_spans = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 9.0), (9.0, 12.0)]
    english = ["zero", "one", "two", "three"]
    native = ["n0", "n1", "n2", "n3"]
    units, unplaced = ev.english_units(spans, line_spans, english, native)
    assert unplaced == 1
    assert [(u.start, u.end, u.reference, u.source) for u in units] == [
        (0.0, 4.0, "zero", "n0"), (6.0, 9.0, "one two", "n1 n2"), (9.0, 12.0, "three", "n3"),
    ]  # fmt: skip
    assert ev.expand_reference(spans, native) == ["n0", "n1 n2", "n3"]


V = ev.Verdict


def _fake_judge(items):
    out = []
    for ours, _ref, _src in items:
        if ours.startswith("ok"):
            out.append(V(True, False, False, False, True))
        elif ours.startswith("img"):
            out.append(V(True, False, True, True, True))
        elif ours.startswith("lost"):
            out.append(V(True, False, True, False, True))
        else:
            out.append(V(False, True, False, False, False))
    return out


def test_translation_accuracy_with_a_fake_judge():
    units = [ev.EnglishUnit(0.0, 4.0, "r1", "s1"), ev.EnglishUnit(4.0, 8.0, "r2", "s2"),
             ev.EnglishUnit(8.0, 12.0, "r3", "s3"), ev.EnglishUnit(12.0, 16.0, "r4", "s4"),
             ev.EnglishUnit(16.0, 20.0, "r5", "s5"), ev.EnglishUnit(20.0, 24.0, "r6", "s6")]  # fmt: skip
    caps = [
        Caption(0.0, 2.0, "ok one"), Caption(2.0, 4.0, "ok two"),  # joined for unit 1
        Caption(4.0, 8.0, "bad"),                                  # judged different, distorted, unnatural
        Caption(8.0, 12.0, ev.TRANSLATION_FAILED),                 # all-bad without asking the judge
        # nothing overlaps unit 4
        Caption(16.0, 20.0, "img kept"), Caption(20.0, 24.0, "lost it"),
    ]
    asked = []

    def judge(items):
        asked.extend(items)
        return _fake_judge(items)

    r = ev.translation_accuracy(units, caps, judge)
    assert asked[0] == ("ok one ok two", "r1", "s1") and len(asked) == 4
    assert (r.total, r.failed_units, r.missing_units) == (6, 1, 1)
    assert r.same_emotion == 4 - 1 and r.distortions == 3  # bad + failed + missing
    assert r.imagery_lines == 2 and r.imagery_kept == 1
    assert r.natural == 3
    assert r.same_emotion_pct == pytest.approx(3 / 6)
    assert r.clean_pct == pytest.approx(3 / 6)
    assert r.imagery_pct is None  # fewer than 3 imagery lines
    assert r.natural_pct == pytest.approx(3 / 6)
    assert ev.translation_accuracy([], caps, judge).same_emotion_pct == 1.0


def test_literal_f1_is_report_only_and_token_based():
    assert ev.word_f1("The rain, falls", "the rain falls") == 1.0
    assert ev.word_f1("rain", "sun") == 0.0
    assert ev.word_f1("a b c d", "a b x y") == pytest.approx(0.5)
    units = [ev.EnglishUnit(0, 4, "a b", "s")]
    r = ev.translation_accuracy(units, [Caption(0, 4, "a b")], _fake_judge)
    assert r.literal_f1 == 1.0


def test_readability_counts_characters_per_second():
    caps = [Caption(0, 2, "x" * 40), Caption(2, 4, "y" * 41), Caption(4, 6, "a\nb")]
    assert ev.readable_pct(caps) == pytest.approx(2 / 3)
    assert ev.readable_pct([]) == 1.0
    assert ev.readable_pct([Caption(0, 0, "x")]) == 0.0


def test_count_failed_captions():
    caps = [Caption(0, 1, ev.TRANSLATION_FAILED), Caption(1, 2, "x"), Caption(2, 3, ev.TRANSLATION_FAILED)]
    assert ev.count_failed(caps) == 2


def test_judge_prompt_carries_the_song_translation_rules():
    p = ev.JUDGE_SYSTEM.lower()
    for needle in ("subject", "pronoun", "omits", "number", "gender", "neutral", "missing you", "i miss you",
                   "same_emotion", "distortion", "has_imagery", "imagery_kept", "natural", "negation",
                   "json"):  # fmt: skip
        assert needle in p, needle


def test_judge_user_prompt_has_numbered_items_only_no_context():
    user = ev.judge_user_prompt([("a one", "b one", "s one"), ("a two", "b two", "s two")])
    assert user.splitlines() == ["[1] SOURCE: s one", "[1] A: a one", "[1] B: b one",
                                 "[2] SOURCE: s two", "[2] A: a two", "[2] B: b two"]  # fmt: skip
    assert "context" not in user.lower()


class _Client:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat_json(self, model, system, user, temperature=0.2):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _reply(*flags, n_offset=0):
    return json.dumps({"results": [
        {"n": i + n_offset, "same_emotion": f, "distortion": not f, "has_imagery": f, "imagery_kept": f,
         "natural": f} for i, f in enumerate(flags, 1)]})  # fmt: skip


T = [("a", "b", "s"), ("c", "d", "t")]


def test_ollama_judge_parses_batches_and_retries_on_500():
    sleeps = []
    client = _Client([OllamaUnavailable("HTTP 500"), _reply(True, False)])
    stats = ev.JudgeStats()
    out = ev.judge_with_ollama(client, "m", T, sleep=sleeps.append, stats=stats)
    assert out == [V(True, False, True, True, True), V(False, True, False, False, False)]
    assert client.calls == 2 and len(sleeps) == 1
    assert stats.invalid_replies == 0 and stats.server_retries == 1


def test_ollama_judge_lenient_by_n_and_counts_invalid_replies():
    one = json.dumps({"results": [{"n": 1, "same_emotion": True, "distortion": False, "has_imagery": False,
                                   "imagery_kept": False, "natural": True}]})  # fmt: skip
    client = _Client([one, _reply(True, False)])  # a missing n is invalid -> retried
    stats = ev.JudgeStats()
    out = ev.judge_with_ollama(client, "m", T, sleep=lambda s: None, stats=stats)
    assert [v.same_emotion for v in out] == [True, False] and stats.invalid_replies == 1


def test_ollama_judge_bad_reply_is_all_bad_after_three_tries():
    client = _Client(["not json", _reply(True), "{}"])
    stats = ev.JudgeStats()
    out = ev.judge_with_ollama(client, "m", T, sleep=lambda s: None, stats=stats)
    assert out == [V(False, True, False, False, False)] * 2 and client.calls == 3 and stats.invalid_replies == 3


def test_ollama_judge_gives_up_after_four_server_errors():
    client = _Client([OllamaUnavailable("x")] * 4)
    with pytest.raises(OllamaUnavailable):
        ev.judge_with_ollama(client, "m", T[:1], sleep=lambda s: None)
    assert client.calls == 4


def test_ollama_judge_batches_of_five():
    client = _Client([_reply(*[True] * 5), _reply(True)])
    out = ev.judge_with_ollama(client, "m", T[:1] * 6, sleep=lambda s: None)
    assert len(out) == 6 and client.calls == 2


# ------------------------------------------------------------------ timing rules


def test_timing_rules():
    spans = [(0.0, 4.0), (6.0, 14.0)]
    caps = [Caption(0.0, 0.8, "a"), Caption(0.85, 4.5, "b"), Caption(4.5, 5.0, "c"), Caption(6.0, 14.4, "d")]
    r = ev.timing_rules(caps, spans)
    assert r.short == [(0.0, pytest.approx(0.8)), (4.5, pytest.approx(0.5))]
    assert r.tight_gaps == [(0.85, pytest.approx(0.05)), (4.5, pytest.approx(0.0))]
    assert r.median_linger == pytest.approx(0.45)
    # a gap of exactly 0.084 s is fine, an overlap is not
    ok = ev.timing_rules([Caption(0.0, 2.0, "a"), Caption(2.084, 4.0, "b"), Caption(3.9, 6.0, "c")], [])
    assert ok.tight_gaps == [(3.9, pytest.approx(-0.1))]
    assert ev.timing_rules([], []).median_linger is None


# ------------------------------------------------------------------ result formatting


def _result(**kw):
    base = dict(
        stem="x", lang="ja", captions=1, seconds=12.0, return_code=0,
        onset=ev.onset_accuracy([1.0], [1.0]), coverage=ev.vocal_coverage([(0.0, 2.0)], [Caption(0, 2, "t")]),
        transcription=0.99, expanded_transcription=None,
        translation=ev.translation_accuracy([ev.EnglishUnit(0, 2, "r", "s")], [Caption(0, 2, "ok")], _fake_judge),
        readable=1.0, unplaced_lrc=0, failed_captions=0, retried=0, judge=ev.JudgeStats(),
        timing=ev.timing_rules([Caption(0, 2, "t")], [(0.0, 2.0)]), roman=None,
    )  # fmt: skip
    base.update(kw)
    return ev.SongResult(**base)


def test_formatted_result_has_numbers_only_and_the_f1_band():
    res = _result()
    text = ev.format_result(res)
    assert "onset 100.0 %" in text and "coverage 100.0 %" in text and "transcription 99.0 %" in text
    assert "same emotion 100.0 %" in text and "70-85 %" in text
    assert ev.meets_target(res) is True
    assert ev.meets_target(_result(transcription=0.5)) is False
    assert ev.meets_target(_result(readable=0.9)) is False
    bad = ev.translation_accuracy([ev.EnglishUnit(0, 2, "r", "s")], [Caption(0, 2, "zzz")], _fake_judge)
    assert ev.meets_target(_result(translation=bad)) is False


def test_imagery_target_is_skipped_below_three_lines():
    t = ev.TranslationResult(total=10, same_emotion=10, distortions=0, natural=10, imagery_lines=2, imagery_kept=0,
                             failed_units=0, missing_units=0)  # fmt: skip
    assert ev.translation_targets_met(t, 1.0) is True
    t.imagery_lines = 3
    assert ev.translation_targets_met(t, 1.0) is False
