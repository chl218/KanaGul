from audio_tool.common.models import Caption
from audio_tool.common.srt import format_timestamp, parse_srt, render_srt, write_srt


def test_format_timestamp():
    assert format_timestamp(0) == "00:00:00,000"
    assert format_timestamp(3723.4567) == "01:02:03,457"


def test_render_srt_crlf_numbering_and_multiline():
    out = render_srt([Caption(1.0, 2.5, "a"), Caption(3.0, 4.0, "b\nc")])
    assert out == "1\r\n00:00:01,000 --> 00:00:02,500\r\na\r\n\r\n2\r\n00:00:03,000 --> 00:00:04,000\r\nb\r\nc\r\n\r\n"


def test_write_srt_utf8_no_bom(tmp_path):
    p = tmp_path / "x.ja.srt"
    write_srt(p, [Caption(0, 1, "東京")])
    data = p.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf") and "東京".encode() in data


def test_format_timestamp_past_one_hour():
    assert format_timestamp(3600 + 8.2) == "01:00:08,200"


def test_write_srt_offset_applies_at_write_time(tmp_path):
    caps = [Caption(8.2, 9.5, "a")]
    p = tmp_path / "x.srt"
    write_srt(p, caps, 3600.0)
    assert "01:00:08,200 --> 01:00:09,500" in p.read_bytes().decode("utf-8")
    assert caps[0].start == 8.2  # the captions themselves are untouched


def test_parse_timeline_start():
    from audio_tool.common.srt import parse_timeline_start

    assert parse_timeline_start("01:00:00") == 3600.0
    assert parse_timeline_start("0") == 0.0
    assert parse_timeline_start("00:00:10.5") == 10.5
    for bad in ("01:00:00:00", "01:00:00;12", "abc", "1:99:00", "-5", ""):
        try:
            parse_timeline_start(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_parse_srt_round_trips_render_srt():
    caps = [Caption(1.0, 2.5, "a"), Caption(3.0, 4.25, "b\nc"), Caption(3723.457, 3725.0, "d")]
    assert parse_srt(render_srt(caps)) == caps
    assert parse_srt("\ufeff" + render_srt(caps).replace("\r\n", "\n")) == caps
    assert parse_srt("") == []


def test_apply_lyric_marks():
    from audio_tool.common.srt import apply_lyric_marks

    caps = [Caption(0, 1, "One"), Caption(1, 2, "Two\nlines")]
    assert apply_lyric_marks(caps, "none") == caps
    assert [c.text for c in apply_lyric_marks(caps, "notes")] == ["\u266a One \u266a", "\u266a Two\nlines \u266a"]
    assert [c.text for c in apply_lyric_marks(caps, "italic")] == ["<i>One</i>", "<i>Two\nlines</i>"]
    assert [(c.start, c.end) for c in apply_lyric_marks(caps, "notes")] == [(0, 1), (1, 2)]


def test_parse_srt_accepts_other_programs_files():
    text = "\ufeff1\n00:00:01,000 --> 00:00:02,500  X1:10 X2:20 Y1:5 Y2:9\nこんにちは\n"
    assert parse_srt(text) == [Caption(1.0, 2.5, "こんにちは")]


def test_parse_srt_keeps_empty_captions():
    caps = [Caption(1.0, 2.0, "a"), Caption(3.0, 4.0, ""), Caption(5.0, 6.0, "b")]
    assert parse_srt(render_srt(caps)) == caps
