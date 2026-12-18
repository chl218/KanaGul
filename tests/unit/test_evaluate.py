"""The accuracy metrics, on invented data."""

import json
from pathlib import Path

import pytest

from audio_tool import evaluate as ev
from audio_tool.common.models import Caption
from audio_tool.translate.ollama_client import OllamaUnavailable


def test_module_imports_nothing_heavy_at_top_level():
    src = open(ev.__file__, encoding="utf-8").read()
    head = src.split("\ndef ", 1)[0]
    for heavy in ("torch", "stable_whisper", "faster_whisper", "opencc", "audio_tool.cli"):
        assert f"import {heavy}" not in head and f"from {heavy}" not in head, heavy


# ------------------------------------------------------------------ spans and formatting


def test_constants():
    assert ev.ONSET_EARLY_S == 0.3 and ev.ONSET_LATE_S == 0.2 and ev.ACCURACY_TARGET == 0.98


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
    refs = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    caps = [10.0, 19.75, 30.15, 39.65, 50.25, 59.7]  # exact, 0.25 early, 0.15 late, 0.35 early, 0.25 late, 0.3 early
    r = ev.onset_accuracy(refs, caps)
    assert r.total == 6 and r.hits == 4
    assert r.pct == pytest.approx(4 / 6)
    assert [t for t, _ in r.late] == [50.0] and [round(e, 3) for _, e in r.late] == [0.25]
    assert [t for t, _ in r.too_early] == [40.0] and [round(e, 3) for _, e in r.too_early] == [-0.35]


def test_onset_uses_the_caption_nearest_to_the_window():
    r = ev.onset_accuracy([10.0], [9.6, 10.25])  # 0.4 early vs 0.25 late: the late one is nearer
    assert r.hits == 0 and r.late == [(10.0, pytest.approx(0.25))]
    r = ev.onset_accuracy([10.0], [9.6, 9.95, 10.25])  # one inside the window beats the others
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


def test_raw_cer_is_not_clamped_and_accuracy_is():
    assert ev.transcription_cer(["zzzzzzzz"], ["ab"]) == 4.0
    assert ev.transcription_accuracy(["zzzzzzzz"], ["ab"]) == 0.0
    assert ev.transcription_cer([], []) == 0.0 and ev.transcription_cer(["a"], []) == 1.0


def test_transcription_result_lrc_and_aligned_reference():
    hyp = ["abc", "abc", "def"]
    lrc = ev.transcription_result(hyp, ["abc", "abc", "def"], 1.0, ["abc", "def"], "lrc")
    assert lrc.cer == 0.0 and lrc.accuracy == 1.0 and lrc.reliable
    assert lrc.txt_only_accuracy == pytest.approx(1 - 3 / 6)  # the .txt omits the repeat
    aligned = ev.transcription_result(hyp, ["abc", "def"], 0.2, ["abc", "def"], "aligned")
    assert aligned.aligned_fraction == pytest.approx(0.2) and not aligned.reliable
    ok = ev.transcription_result(hyp, ["abc", "abc", "def"], 1.0, ["abc", "def"], "aligned")
    assert ok.reliable


def test_transcription_accuracy_converts_the_reference_to_traditional():
    table = {"爱": "愛"}

    def conv(text):
        return "".join(table.get(c, c) for c in text)

    assert ev.transcription_accuracy(["愛你"], ["爱你"], convert=conv) == 1.0
    assert ev.transcription_accuracy(["愛你"], ["爱你"]) == pytest.approx(0.5)


def test_align_lines_exact_fuzzy_monotone_and_reuse():
    pub = ["annyeong haseyo", "saranghae yo", "gidarilge", "annyeong haseyo"]
    lrc = ["annyeong haseyo", "saranghae yo", "gidarilgeh", "saranghae", "zzzzzzzzzz", "annyeong haseyoo", "annyeong haseyo"]
    spans = ev.align_lines(lrc, pub)
    assert spans[0] == (0,) and spans[1] == (1,)
    assert spans[2] == (2,)  # fuzzy: ratio >= 0.7
    assert spans[4] is None  # nothing similar
    assert spans[5] is not None and spans[6] is not None  # repeated lines reuse published lines
    # prefers the next unused index among near-equal candidates
    assert ev.align_lines(["abcdefgh1", "abcdefgh2"], ["abcdefgh", "abcdefgh"]) == [(0,), (1,)]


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
    srcs = ["alpha bravo", "charlie delta", "echo foxtrot", "golf hotel", "india juliet", "kilo lima"]
    units = [ev.EnglishUnit(4.0 * i, 4.0 * i + 4.0, f"r{i + 1}", src) for i, src in enumerate(srcs)]
    native = [srcs[0], srcs[0], srcs[1], srcs[2], srcs[4], srcs[5]]  # captions: unit 1 twice, then 2, 3, 5, 6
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

    r = ev.translation_accuracy(units, caps, judge, native)
    assert asked[0] == ("ok one ok two", "r1", "alpha bravo") and len(asked) == 4
    assert (r.total, r.failed_units, r.missing_units) == (6, 1, 1)
    assert r.same_emotion == 4 - 1 and r.distortions == 3  # bad + failed + missing
    assert r.imagery_lines == 2 and r.imagery_kept == 1
    assert r.natural == 3
    assert r.same_emotion_pct == pytest.approx(3 / 6)
    assert r.clean_pct == pytest.approx(3 / 6)
    assert r.imagery_pct is None  # fewer than 3 imagery lines
    assert r.natural_pct == pytest.approx(3 / 6)
    assert ev.translation_accuracy([], caps, judge, native).same_emotion_pct == 1.0


def test_unjudged_items_leave_every_denominator():
    srcs = ["alpha bravo", "charlie delta", "echo foxtrot"]
    units = [ev.EnglishUnit(4 * i, 4 * i + 4, f"r{i + 1}", src) for i, src in enumerate(srcs)]
    caps = [Caption(0, 4, "ok a"), Caption(4, 8, "ok b"), Caption(8, 12, "ok c")]
    r = ev.translation_accuracy(units, caps, lambda items: [_fake_judge(items)[0], None, _fake_judge(items)[2]], srcs)
    assert (r.total, r.unjudged, r.same_emotion, r.natural) == (2, 1, 2, 2)
    assert r.same_emotion_pct == 1.0 and r.literal_f1 is not None


def test_aligned_fraction_counts_lrc_lines_not_merged_fragments():
    lrc = ["annyeong ha", "seyo", "gidarilge"]
    pub = ["annyeong haseyo", "gidarilge"]
    spans = ev.align_lines(lrc, pub)
    assert spans == [(0,), (0,), (1,)]
    reference = ev.expand_reference(spans, pub)
    assert len(reference) == 2  # the fragments merge into one published line
    fraction = sum(sp is not None for sp in spans) / len(spans)
    assert fraction == 1.0
    res = ev.transcription_result(["annyeonghaseyo", "gidarilge"], reference, fraction, pub, "aligned")
    assert res.aligned_fraction == 1.0 and res.reliable and res.cer == 0.0


SRC = ["alpha bravo charlie", "delta echo foxtrot", "golf hotel india", "juliet kilo lima", "mike november oscar"]


def _units(starts, sources=SRC):
    return [ev.EnglishUnit(s, s + 3.0, f"r{i}", src) for i, (s, src) in enumerate(zip(starts, sources))]


def _names(owned):
    return [[c.text for c in o] for o in owned]


def test_caption_starting_well_before_its_line_is_paired_by_text_not_time():
    units = _units([0.0, 4.0, 8.0])
    caps = [Caption(2.5, 5.0, "e1")]  # starts 1.5 s before unit 2, inside unit 1's span
    owned, unowned = ev.assign_captions(units, caps, ["delta echo foxtrot"])
    assert _names(owned) == [[], ["e1"], []] and unowned == 0


def test_repeated_chorus_pairs_with_the_nearby_occurrence():
    units = [ev.EnglishUnit(30.0, 33.0, "r", "golf hotel india"), ev.EnglishUnit(120.0, 123.0, "r", "golf hotel india")]
    owned, _ = ev.assign_captions(units, [Caption(119.0, 122.0, "chorus")], ["golf hotel india"])
    assert _names(owned) == [[], ["chorus"]]
    owned, _ = ev.assign_captions(units, [Caption(29.0, 32.0, "chorus")], ["golf hotel india"])
    assert _names(owned) == [["chorus"], []]


def test_caption_joining_two_lines_is_owned_by_both():
    units = _units([0.0, 4.0, 8.0, 12.0, 16.0])
    caps = [Caption(8.0, 14.0, "merged")]
    owned, unowned = ev.assign_captions(units, caps, ["golf hotel india juliet kilo lima"])
    assert _names(owned) == [[], [], ["merged"], ["merged"], []] and unowned == 0


def test_caption_with_unrelated_text_is_owned_by_no_unit():
    units = _units([0.0, 4.0])
    owned, unowned = ev.assign_captions(units, [Caption(0.0, 3.0, "x")], ["qqqq zzzz wwww"])
    assert _names(owned) == [[], []] and unowned == 1
    owned, unowned = ev.assign_captions(units, [Caption(0.0, 3.0, "x")], [""])
    assert unowned == 1


def test_only_units_near_the_caption_are_candidates():
    units = [ev.EnglishUnit(0.0, 3.0, "r", "golf hotel india"), ev.EnglishUnit(100.0, 103.0, "r", "alpha bravo charlie")]
    owned, unowned = ev.assign_captions(units, [Caption(50.0, 52.0, "far")], ["golf hotel india"])
    assert _names(owned) == [[], []] and unowned == 1  # the matching unit is 47 s away


def test_equal_similarity_goes_to_the_unit_nearest_in_start():
    units = [ev.EnglishUnit(0.0, 3.0, "r", "golf hotel india"), ev.EnglishUnit(6.0, 9.0, "r", "golf hotel india")]
    owned, _ = ev.assign_captions(units, [Caption(5.0, 8.0, "t")], ["golf hotel india"])
    assert _names(owned) == [[], ["t"]]


def test_text_is_normalized_and_converted_like_the_cer():
    units = _units([0.0], ["Golf, Hotel India!"])
    owned, _ = ev.assign_captions(units, [Caption(0.0, 3.0, "x")], ["golf hotel india"])
    assert _names(owned) == [["x"]]
    owned, _ = ev.assign_captions(units, [Caption(0.0, 3.0, "x")], ["GOLF-hotel-INDIA"], convert=str.lower)
    assert _names(owned) == [["x"]]


def test_merged_caption_is_judged_against_the_joined_reference():
    units = _units([0.0, 4.0])
    seen = []

    def judge(items):
        seen.extend(items)
        return _fake_judge(items)

    r = ev.translation_accuracy(units, [Caption(0.0, 7.0, "ok both")], judge, ["alpha bravo charlie delta echo foxtrot"])
    assert seen == [("ok both", "r0 r1", "alpha bravo charlie delta echo foxtrot")] * 2
    assert (r.total, r.missing_units, r.unowned_captions) == (2, 0, 0)


def test_a_lingering_caption_does_not_give_the_next_unit_a_caption_and_orphans_are_counted():
    units = [ev.EnglishUnit(0.0, 4.0, "r1", "alpha bravo charlie"), ev.EnglishUnit(6.0, 10.0, "r2", "delta echo foxtrot")]
    r = ev.translation_accuracy(
        units, [Caption(0.0, 7.0, "ok long"), Caption(12.0, 14.0, "ok stray")], _fake_judge,
        ["alpha bravo charlie", "qqqq zzzz"],
    )  # fmt: skip
    assert r.missing_units == 1 and r.total == 2 and r.unowned_captions == 1


def test_literal_f1_is_report_only_and_token_based():
    assert ev.word_f1("The rain, falls", "the rain falls") == 1.0
    assert ev.word_f1("rain", "sun") == 0.0
    assert ev.word_f1("a b c d", "a b x y") == pytest.approx(0.5)
    units = [ev.EnglishUnit(0, 4, "a b", "s")]
    r = ev.translation_accuracy(units, [Caption(0, 4, "a b")], _fake_judge, ["s"])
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

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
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


def _entry(n, **kw):
    base = {"n": n, "same_emotion": True, "distortion": False, "has_imagery": False, "imagery_kept": False,
            "natural": True}  # fmt: skip
    base.update(kw)
    return base


def test_ollama_judge_accepts_string_booleans_and_ignores_extra_entries():
    reply = json.dumps({"results": [_entry(1, same_emotion="true", distortion="False"), _entry(7)]})
    out = ev.judge_with_ollama(_Client([reply]), "m", T[:1], sleep=lambda s: None)
    assert out == [V(True, False, False, False, True)]
    assert ev._parse_judge(json.dumps({"results": [_entry(1, natural="maybe")]}), 1) == {}


def test_ollama_judge_retries_unanswered_items_in_smaller_batches():
    partial = json.dumps({"results": [_entry(1)]})  # n=2 is missing
    client = _Client([partial, _reply(True), _reply(False)])  # then each item alone
    stats = ev.JudgeStats()
    out = ev.judge_with_ollama(client, "m", T, sleep=lambda s: None, stats=stats)
    assert [v.same_emotion for v in out] == [True, False]
    assert client.calls == 3 and stats.invalid_replies == 1 and stats.unjudged == 0


def test_ollama_judge_item_that_stays_unparseable_is_unjudged_not_bad():
    client = _Client(["junk", "junk", "{}", _reply(True)])  # batch, item 1 twice, item 2 alone
    stats = ev.JudgeStats()
    out = ev.judge_with_ollama(client, "m", T, sleep=lambda s: None, stats=stats)
    assert out[0] is None and out[1].same_emotion is True
    assert stats.unjudged == 1 and stats.invalid_replies == 3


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
        transcription=ev.TranscriptionResult(cer=0.01, aligned_fraction=1.0, txt_only_accuracy=0.5, reference_kind="lrc"),
        translation=ev.translation_accuracy([ev.EnglishUnit(0, 2, "r", "s")], [Caption(0, 2, "ok")], _fake_judge, ["s"]),
        readable=1.0, lrc_lines=10, unplaced_lrc=1, failed_captions=0, retried=0, judge=ev.JudgeStats(),
        timing=ev.timing_rules([Caption(0, 2, "t")], [(0.0, 2.0)]), roman=None,
    )  # fmt: skip
    base.update(kw)
    return ev.SongResult(**base)


def test_formatted_result_has_numbers_only_and_the_f1_band():
    res = _result()
    text = ev.format_result(res)
    assert "onset 100.0 %" in text and "coverage 100.0 %" in text and "transcription 99.0 %" in text
    assert "CER 0.010 raw" in text and ".txt-only 50.0 %" in text and "placed 90.0 %" in text
    assert "same emotion 100.0 %" in text and "70-85 %" in text
    assert ev.meets_target(res) is True and ev.failures(res) == []


def test_failures_name_every_miss_with_the_required_messages():
    bad = ev.translation_accuracy([ev.EnglishUnit(0, 2, "r", "s")], [Caption(0, 2, "zzz")], _fake_judge, ["s"])
    assert any("same emotion" in m for m in ev.failures(_result(translation=bad)))
    assert any("transcription 50.0 %" in m for m in ev.failures(_result(
        transcription=ev.TranscriptionResult(0.5, 1.0, 0.5, "lrc"))))  # fmt: skip
    unreliable = ev.TranscriptionResult(0.0, 0.5, 0.5, "aligned")
    msgs = ev.failures(_result(transcription=unreliable))
    assert msgs == ["transcription reference unreliable: only 50 % of .lrc lines aligned"]
    assert ev.failures(_result(unplaced_lrc=3)) == ["placement unreliable: only 70 % of .lrc lines placed"]
    assert any("readable" in m for m in ev.failures(_result(readable=0.9)))
    unjudged = ev.translation_accuracy([ev.EnglishUnit(0, 2, "r", "s")], [Caption(0, 2, "ok")], lambda i: [None], ["s"])
    assert any("unjudged" in m for m in ev.failures(_result(translation=unjudged)))


def test_imagery_target_is_skipped_below_three_lines():
    t = ev.TranslationResult(total=10, same_emotion=10, distortions=0, natural=10, imagery_lines=2, imagery_kept=0,
                             failed_units=0, missing_units=0)  # fmt: skip
    assert ev.translation_targets_met(t, 1.0) is True
    t.imagery_lines = 3
    assert ev.translation_targets_met(t, 1.0) is False


# ------------------------------------------------------------------ run_song with a fake CLI


class _AutoClient:
    def __init__(self):
        self.unloaded = []

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        count = user.count("A: ")
        return json.dumps({"results": [_entry(n) for n in range(1, count + 1)]})

    def unload(self, model):
        self.unloaded.append(model)


def _fake_samples(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "song.mp3").write_bytes(b"x")
    (samples / "song.lrc").write_text("[00:01.00]こんにちは\n[00:05.00]ありがとう\n", encoding="utf-8")
    (samples / "song.txt").write_text("こんにちは\nHello\n\nありがとう\nThank you\n", encoding="utf-8")
    return samples


def _fake_cli(monkeypatch, english=("Hello", "Thank you"), report="Flags: 0\n", transcribe_code=0, seen=None):
    """Stands in for `audio-tool`: each tool writes its own tracks. Returns the recorded command lines."""
    from audio_tool import cli
    from audio_tool.common.srt import render_srt

    calls = []
    spans = [(0.95, 5.0), (4.95, 13.0)]

    def write(out, suffix, lines):
        caps = [Caption(start, end, text) for (start, end), text in zip(spans, lines)]
        (out / f"song.{suffix}.srt").write_text(render_srt(caps), encoding="utf-8", newline="")

    def fake_main(argv):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        if argv[0] == "transcribe":
            assert [f.name for f in Path(argv[1]).parent.iterdir()] == ["song.mp3"]  # audio only, no sidecars
            if transcribe_code == 0:
                write(out, "ja", ("こんにちは", "ありがとう"))
                write(out, "ja-romaji", ("konnichiwa", "arigatou"))
            return transcribe_code
        assert Path(argv[1]).is_file()
        if seen is not None:
            seen["path"] = Path(argv[argv.index("--translation") + 1])
            seen["lines"] = seen["path"].read_text(encoding="utf-8").splitlines()
        write(out, "ja-en", english)
        (out / "song.translate-report.txt").write_text(report, encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    return calls


def _run(tmp_path, monkeypatch, keep, offset=0.0):
    _fake_cli(monkeypatch)
    spec = ev.SongSpec("song", "ja", "ja-romaji", ref_offset_s=offset)
    work = tmp_path / "work"
    res = ev.run_song(spec, _fake_samples(tmp_path), work, _AutoClient(), keep=keep)
    return res, work


def test_run_song_runs_transcribe_then_translate(tmp_path, monkeypatch):
    calls = _fake_cli(monkeypatch, report="00:00:01,000  [en]  translation retried\n")
    spec = ev.SongSpec("song", "ja", "ja-romaji", ("--lang", "ja"))
    res = ev.run_song(spec, _fake_samples(tmp_path), tmp_path / "work", _AutoClient())
    folder = tmp_path / "work" / "song"
    out = str(folder / "out")
    assert calls == [
        ["transcribe", str(folder / "in" / "song.mp3"), "--music", "--out", out, "--timeline-start", "0", "--quiet", "--lang", "ja"],
        ["translate", str(folder / "out" / "song.ja.srt"), "--music", "--out", out, "--quiet", "--lang", "ja"],
    ]
    assert res.return_code == 0 and res.retried == 1


def test_run_song_skips_translate_when_transcribe_fails(tmp_path, monkeypatch):
    calls = _fake_cli(monkeypatch, transcribe_code=1)
    res = ev.run_song(ev.SongSpec("song", "ja", "ja-romaji"), _fake_samples(tmp_path), tmp_path / "work", _AutoClient())
    assert [c[0] for c in calls] == ["transcribe"]
    assert res.return_code == 1


def test_run_song_scores_and_deletes_outputs_unless_keep(tmp_path, monkeypatch):
    res, work = _run(tmp_path, monkeypatch, keep=False)
    assert res.onset.pct == 1.0 and res.transcription.accuracy == 1.0 and res.transcription.reference_kind == "lrc"
    assert res.placed_fraction == 1.0 and res.translation.total == 2 and res.translation.unjudged == 0
    assert ev.failures(res) == [] and res.notes == []
    assert not (work / "song").exists()
    kept = tmp_path / "k"
    kept.mkdir()
    _, work2 = _run(kept, monkeypatch, keep=True)
    assert (work2 / "song" / "out" / "song.ja.srt").is_file()


def test_english_captions_take_the_native_text_that_starts_nearest():
    en = [Caption(1.0, 2.0, "e1"), Caption(5.0, 6.0, "e2")]
    nat = [Caption(1.02, 2.0, "n1"), Caption(4.9, 6.0, "n2")]
    assert ev._native_texts(en, nat) == ["n1", "n2"]
    assert ev._native_texts(en, []) == ["", ""]


def test_the_report_says_translation_is_paired_by_text():
    assert "paired with reference lines by text" in ev.format_result(_result())


def test_song_spec_offset_defaults_to_zero_and_songs_use_the_measured_values():
    assert ev.SongSpec("s", "ja", "ja-romaji").ref_offset_s == 0.0
    offsets = {sp.stem: sp.ref_offset_s for sp in ev.SONGS}
    assert offsets == {
        "BIGBANG.-.Blue": 0.40,
        "Utada.Hikaru.-.First.Love": 0.0,
        "Jacky.Cheung.-.Li.Xiang.Lan": -0.18,
        "Linda.Wong.-.Bie.Wen.Wo.Shi.Shui": -1.16,
    }


def test_load_references_shifts_every_reference_time_by_the_offset(tmp_path):
    samples = _fake_samples(tmp_path)
    assert ev.load_references(samples, "song", "ja").starts == [1.0, 5.0]
    assert ev.load_references(samples, "song", "ja", -1.0).starts == pytest.approx([0.0, 4.0])


def test_run_song_scores_against_the_shifted_reference(tmp_path, monkeypatch):
    res, _ = _run(tmp_path, monkeypatch, keep=False, offset=-1.0)  # reference 0.0 and 4.0; captions 0.95 and 4.95
    assert res.onset.hits == 0 and res.ref_offset_s == -1.0
    assert [round(e, 2) for _, e in res.onset.late] == [0.95, 0.95]
    text = ev.format_result(res)
    assert "reference offset -1.00 s" in text and "-0.3 s to +0.2 s" in text


# ------------------------------------------------------------------ --published: matching a published translation


def test_published_match_counts_captions_with_the_correct_reference_line():
    units = [
        ev.EnglishUnit(0.0, 3.0, "Alpha line", "alpha bravo"),
        ev.EnglishUnit(4.0, 7.0, "Charlie line", "charlie delta"),
        ev.EnglishUnit(8.0, 11.0, "Echo line", "echo foxtrot"),
    ]
    caps = [
        Caption(0.0, 1.5, "Alpha line"),  # fragment of unit 1: gets the whole line
        Caption(1.5, 3.0, "Alpha\nline"),  # wrapped
        Caption(4.0, 11.0, "Charlie line Echo line"),  # merged run of units 2 and 3
        Caption(12.0, 13.0, "Wrong"),  # owned by unit 3, wrong English
        Caption(30.0, 31.0, "Ad lib"),  # owned by no unit
    ]
    native = ["alpha", "bravo", "charlie delta echo foxtrot", "echo foxtrot", "zzzz qqqq"]
    m = ev.published_match(units, caps, native)
    assert (m.correct, m.owned, m.captions) == (3, 4, 5)
    assert m.pct == pytest.approx(0.75)


def test_published_counts_come_from_the_report_sources_line():
    report = "audio-tool report: x\nSources: native=transcribed, roman=generated, en=published (31/36 captions from p.en.txt)\n"
    assert ev.published_counts(report) == (31, 5)
    assert ev.published_counts("Sources: native=transcribed, en=generated\n") == (0, 0)


def test_run_song_published_passes_english_only_file_and_deletes_it(tmp_path, monkeypatch):
    seen = {}
    report = "Sources: en=published (1/2 captions from published.en.txt)\n"
    calls = _fake_cli(monkeypatch, english=("Hello", "Thanks"), report=report, seen=seen)
    spec = ev.SongSpec("song", "ja", "ja-romaji")
    res = ev.run_song(spec, _fake_samples(tmp_path), tmp_path / "work", _AutoClient(), keep=True, published=True)
    assert "--translation" not in calls[0] and "samples" not in seen["path"].parts
    assert seen["lines"] == ["Hello", "Thank you"]
    assert not seen["path"].exists()
    p = res.published
    assert (p.correct, p.owned, p.captions, p.from_file, p.fallback) == (1, 2, 2, 1, 1)
    text = ev.format_result(res)
    assert "published match 50.0 % (1/2 captions with the correct reference line" in text
    assert "from file 1, fallback 1" in text


def test_run_song_without_published_has_no_published_result(tmp_path, monkeypatch):
    res, _ = _run(tmp_path, monkeypatch, keep=False)
    assert res.published is None
    assert "published match" not in ev.format_result(res)


def test_judge_500_is_retried_then_the_songs_items_are_unjudged_and_the_run_continues(tmp_path, monkeypatch):
    class Down(_AutoClient):
        calls = 0

        def chat_json(self, model, system, user, temperature=0.2, schema=None):
            Down.calls += 1
            raise OllamaUnavailable("Ollama answered HTTP 500 for /api/chat")

        def unload(self, model):
            raise OllamaUnavailable("down")

    sleeps = []
    _run(tmp_path, monkeypatch, keep=False)  # installs the fake CLI and the sample files
    spec = ev.SongSpec("song", "ja", "ja-romaji")
    samples = tmp_path / "s2"
    samples.mkdir()
    for f in (tmp_path / "samples").iterdir():
        (samples / f.name).write_bytes(f.read_bytes())
    res = ev.run_song(spec, samples, tmp_path / "w2", Down(), judge_sleep=sleeps.append)
    assert Down.calls == 4 and len(sleeps) == 3  # the usual server retries
    assert res is not None and res.translation.unjudged == 2 and res.translation.total == 0
    assert any("judge unavailable" in n for n in res.notes)
    assert any("unjudged" in m for m in ev.failures(res))
