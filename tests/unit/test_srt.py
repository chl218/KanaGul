from kanagul.models import Caption
from kanagul.srt import format_timestamp, render_srt, write_srt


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
