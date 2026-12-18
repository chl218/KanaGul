from audio_tool.common.lrc import LrcLine, parse_lrc, render_lrc
from audio_tool.common.models import FlagReason


def test_metadata_with_space_after_colon_is_ignored():
    r = parse_lrc("[ar: Someone]\n[ti: Title]\n[length: 03:53]\n[00:01.00]こんにちは\n", 10.0)
    assert [l.text for l in r.lines] == ["こんにちは"]


def test_end_is_next_start_capped_at_8s():
    r = parse_lrc("[00:01.00]一\n[00:03.50]二\n[00:20.00]三\n", 40.0)
    assert [(l.start, l.end) for l in r.lines] == [(1.0, 3.5), (3.5, 11.5), (20.0, 28.0)]


def test_last_line_ends_at_audio_end_if_sooner():
    assert parse_lrc("[00:01.00]一\n", 5.0).lines[0].end == 5.0


def test_last_line_without_audio_duration_ends_after_8s():
    assert parse_lrc("[00:01.00]一\n", None).lines[0].end == 9.0


def test_empty_line_is_a_break():
    r = parse_lrc("[00:01.00]一\n[00:02.00]\n[00:09.00]二\n", 20.0)
    assert [(l.text, l.end) for l in r.lines] == [("一", 2.0), ("二", 17.0)]


def test_empty_line_sharing_timestamp_is_not_translation():
    r = parse_lrc("[00:01.00]一\n[00:05.00]\n[00:05.00]二\n", 20.0)
    assert [(l.text, l.start, l.translation) for l in r.lines] == [("一", 1.0, None), ("二", 5.0, None)]
    assert r.lines[0].end == 5.0


def test_multiple_timestamps_expand_and_sort():
    r = parse_lrc("[00:10.00][00:02.00]サビ\n[00:05.00]間\n", 30.0)
    assert [(l.start, l.text) for l in r.lines] == [(2.0, "サビ"), (5.0, "間"), (10.0, "サビ")]


def test_offset_tag_shifts_earlier():
    assert parse_lrc("[offset:+500]\n[00:02.00]一\n", 10.0).lines[0].start == 1.5


def test_enhanced_word_tags_are_stripped():
    assert parse_lrc("[00:01.00]<00:01.00>我<00:01.50>愛<00:02.00>你\n", 9.0).lines[0].text == "我愛你"


def test_bilingual_and_trilingual_groups():
    r = parse_lrc("[00:01.00]我愛你\n[00:01.00]I love you\n[00:04.00]你好\n[00:04.00]nei hou\n[00:04.00]Hello\n", 9.0)
    assert (r.lines[0].translation, r.lines[0].roman) == ("I love you", None)
    assert (r.lines[1].roman, r.lines[1].translation) == ("nei hou", "Hello")


def test_latin_line_on_own_timestamp_is_a_lyric():
    r = parse_lrc("[00:01.00]사랑해\n[00:03.00]I love you baby\n", 9.0)
    assert [l.text for l in r.lines] == ["사랑해", "I love you baby"] and r.lines[0].translation is None


def test_malformed_lines_skipped_with_warning():
    r = parse_lrc("garbage\n[xx:yy]bad\n[00:01.00]一\n", 9.0)
    assert [l.text for l in r.lines] == ["一"] and len(r.warnings) == 2


def test_lines_after_audio_end_are_dropped_and_flagged():
    r = parse_lrc("[00:01.00]一\n[00:12.00]二\n", 10.0)
    assert [l.text for l in r.lines] == ["一"] and r.lines[0].end == 9.0
    assert r.flags[0].reason == FlagReason.LRC_OVER_SILENCE and r.flags[0].time == 12.0


def test_crlf_lines_are_stripped():
    r = parse_lrc("[00:01.00]一\r\n[00:03.00]二\r\n", 10.0)
    assert [l.text for l in r.lines] == ["一", "二"]


def test_latin_only_group_keeps_first_and_warns_about_extras():
    r = parse_lrc("[00:01.00]one\n[00:01.00]two\n[00:01.00]three\n[00:01.00]four\n", 9.0)
    assert [(l.text, l.roman, l.translation) for l in r.lines] == [("one", None, None)]
    assert len(r.warnings) == 1 and "3" in r.warnings[0]


def test_two_line_latin_only_group_has_no_translation():
    r = parse_lrc("[00:01.00]hello there\n[00:01.00]hello again\n", 9.0)
    assert [(l.text, l.roman, l.translation) for l in r.lines] == [("hello there", None, None)]
    assert len(r.warnings) == 1 and "1" in r.warnings[0]


def test_break_just_after_lyric_does_not_end_it():
    r = parse_lrc("[00:10.00]一\n[00:10.20]\n[00:20.00]二\n", 40.0)
    assert [(l.start, l.end) for l in r.lines] == [(10.0, 18.0), (20.0, 28.0)]


def test_break_listed_before_lyric_out_of_order_does_not_end_it():
    r = parse_lrc("[00:10.24]\n[00:10.02]一\n[00:14.00]二\n", 40.0)
    assert [(l.start, l.end) for l in r.lines] == [(10.02, 14.0), (14.0, 22.0)]


def test_break_three_seconds_after_lyric_still_ends_it():
    r = parse_lrc("[00:10.00]一\n[00:13.00]\n[00:30.00]二\n", 60.0)
    assert r.lines[0].end == 13.0


def test_short_caption_is_extended_to_min_without_overlap():
    r = parse_lrc("[00:10.00]一\n[00:10.40]二\n[00:12.00]三\n[00:20.00]四\n", 60.0)
    assert r.lines[0].end == 10.4  # next caption starts sooner than 1.0 s later
    assert r.lines[1].end == 12.0


def test_short_caption_extended_up_to_one_second():
    r = parse_lrc("[00:10.00]一\n[00:10.30]\n[00:10.90]\n[00:30.00]二\n", 60.0)
    assert r.lines[0].end == 11.0


def test_render_lrc_marks_breaks():
    lines = [LrcLine(1.0, 3.0, "One"), LrcLine(5.0, 6.0, "Two"), LrcLine(6.0, 8.0, "Three")]
    assert render_lrc(lines) == "[00:01.00]One\n[00:03.00]\n[00:05.00]Two\n[00:06.00]Three\n"


def test_render_lrc_rounds_to_hundredths_and_passes_an_hour():
    assert render_lrc([LrcLine(59.999, 61.0, "a"), LrcLine(61.0, 62.0, "b"), LrcLine(3661.5, 3662.0, "c")]) == (
        "[01:00.00]a\n[01:01.00]b\n[01:02.00]\n[61:01.50]c\n"
    )
