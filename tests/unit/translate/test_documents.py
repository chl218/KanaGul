import json
from pathlib import Path

import pytest

from audio_tool.common.models import Caption
from audio_tool.common.srt import parse_srt, render_srt
from audio_tool.translate.documents import output_path, read_document, report_path, time_label, write_document
from audio_tool.translate.translator import plan_groups

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "translate_requests.json"


def put(folder, name, content):
    p = folder / name
    if isinstance(content, list):
        content = render_srt([Caption(i * 4.0, i * 4.0 + 2.0, t) for i, t in enumerate(content)])
    p.write_bytes(content.encode("utf-8"))
    return p


def read(path, lang=None, music=False):
    return read_document(path, lang=lang, music=music)


def groups(doc):
    return plan_groups(doc.captions, list(range(len(doc.captions))), "music", stanza_gap=doc.stanza_gap)


def timing(path):
    return [line for line in path.read_text("utf-8").splitlines() if "-->" in line]


def test_srt_stanza_gap_matches_raw_gap(tmp_path):
    """The fixture's SRT was written from raw gaps of 1.98, 2.00 and 3.00 s."""
    srt = json.loads(FIXTURE.read_text("utf-8"))["ja_song"]["srt"]
    doc = read(put(tmp_path, "song.ja.srt", srt), music=True)
    assert groups(doc) == [[0, 1], [2], [3], [4]]


def test_language_order(tmp_path):
    p = put(tmp_path, "song.yue.srt", ["小貓回家"])
    assert read(p, lang="zh").lang == "zh"
    assert read(p).lang == "yue"
    assert read(put(tmp_path, "movie.srt", ["小貓回家"])).lang == "zh"
    assert read(put(tmp_path, "other.srt", ["猫がいる"])).lang == "ja"


def test_song_or_speech(tmp_path):
    speech = put(tmp_path, "talk.ja.srt", ["猫がいる"])
    assert read(speech).music is False
    assert read(speech, music=True).music is True
    assert read(put(tmp_path, "a.lrc", "[00:01.00]猫がいる\n")).music is True
    assert read(put(tmp_path, "b.txt", "猫がいる\n")).music is True
    assert read(put(tmp_path, "a.ja.srt", ["別の猫"])).music is True  # a.lrc is beside it
    assert read(put(tmp_path, "b.ja.srt", ["別の猫"])).music is True  # b.txt is beside it


def test_lyric_lines_detected(tmp_path):
    put(tmp_path, "s.txt", "小猫坐在门口\n等着下雨\n")  # Simplified; transcribe writes Traditional
    assert read(put(tmp_path, "s.zh.srt", ["小貓坐在門口", "等著下雨"])).lyric_lines is True
    assert read(put(tmp_path, "s.zh.srt", ["小貓坐在門口", "等著下雪"])).lyric_lines is False
    assert read(put(tmp_path, "s.zh.srt", ["小貓坐在門口"])).lyric_lines is False  # stops early

    put(tmp_path, "l.lrc", "[00:01.00]猫がいる\n[00:05.00]傘をさす\n[00:09.00]歩く\n")
    doc = read(put(tmp_path, "l.ja.srt", ["猫がいる", "傘をさす"]))  # the .lrc ran past the audio
    assert (doc.lyric_lines, doc.lyric_total) == (True, 3)
    assert read(put(tmp_path, "none.ja.srt", ["猫がいる"])).lyric_lines is False


def test_lyrics_files_are_lyric_lines_with_their_own_english(tmp_path):
    doc = read(put(tmp_path, "a.lrc", "[00:01.00]猫がいる\n[00:01.00]A cat\n[00:05.00]傘をさす\n"))
    assert (doc.lyric_lines, doc.lyric_total, doc.embedded) == (True, 2, ["A cat", None])
    doc = read(put(tmp_path, "b.txt", "猫がいる\nA cat\n傘をさす\nAn umbrella\n"))
    assert doc.embedded == ["A cat", "An umbrella"] and [c.text for c in doc.captions] == ["猫がいる", "傘をさす"]
    assert read(put(tmp_path, "c.txt", "猫がいる\n")).embedded is None


def test_txt_blank_lines_are_stanzas(tmp_path):
    plain = read(put(tmp_path, "a.txt", "猫がいる\n傘をさす\n\n歩く\n"))
    pairs = read(put(tmp_path, "b.txt", "猫がいる\nA cat\n傘をさす\nAn umbrella\n\n歩く\nWalking\n"))
    assert groups(plain) == groups(pairs) == [[0, 1], [2]]


def test_txt_lines_are_labelled_by_lyric_line(tmp_path):
    doc = read(put(tmp_path, "a.txt", "猫がいる\n傘をさす\n\n歩く\n"))
    assert [time_label(doc)(c.start) for c in doc.captions] == ["line 1", "line 2", "line 3"]
    srt = read(put(tmp_path, "a.ja.srt", ["猫"]))
    assert time_label(srt)(61.5) == "00:01:01,500"


def test_srt_round_trip(tmp_path):
    caps = [Caption(3599.999, 3601.234, "猫がいる"), Caption(3601.318, 3604.0, "傘を\nさす"), Caption(3600.5, 3602.0, "歩く")]
    src = put(tmp_path, "s.ja.srt", render_srt(caps))
    doc = read(src)
    assert [c.text for c in doc.captions] == ["猫がいる", "傘をさす", "歩く"]
    out = tmp_path / "out.srt"
    write_document(doc, ["A cat", "word " * 20 + "end", "Walking"], out, "none")
    assert timing(out) == timing(src)
    got = parse_srt(out.read_text("utf-8"))
    assert got[0].text == "A cat" and len(got[1].text.split("\n")) == 3


def test_lyric_marks_only_on_srt_songs(tmp_path):
    out = tmp_path / "o"
    src = put(tmp_path, "s.ja.srt", ["猫"])
    write_document(read(src, music=True), ["Cat"], out, "notes")
    assert "\u266a Cat \u266a" in out.read_text("utf-8")
    write_document(read(src), ["Cat"], out, "notes")
    assert "\u266a" not in out.read_text("utf-8")


def test_lrc_round_trip(tmp_path):
    doc = read(put(tmp_path, "s.lrc", "[ti:x]\n[offset:500]\n[00:01.50]猫がいる\n[00:03.50]\n[00:10.00]傘をさす\n[00:12.00]歩く\n"))
    out = tmp_path / "o.lrc"
    write_document(doc, ["A cat", "An umbrella", "Walking"], out, "none")
    assert out.read_text("utf-8") == "[00:01.00]A cat\n[00:03.00]\n[00:09.50]An umbrella\n[00:11.50]Walking\n"


def test_txt_round_trip(tmp_path):
    doc = read(put(tmp_path, "s.txt", "猫がいる\n傘をさす\n\n\n歩く\n"))
    out = tmp_path / "o.txt"
    write_document(doc, ["A cat", "An umbrella", "Walking"], out, "none")
    assert out.read_text("utf-8") == "A cat\nAn umbrella\n\nWalking\n"


def test_chinese_lyrics_become_traditional(tmp_path):
    assert read(put(tmp_path, "s.txt", "小猫坐在门口\n")).captions[0].text == "小貓坐在門口"


@pytest.mark.parametrize(
    "name, output, report",
    [
        ("song.ja.srt", "song.ja-en.srt", "song.translate-report.txt"),
        ("movie.srt", "movie.ja-en.srt", "movie.translate-report.txt"),
        ("song.lrc", "song.ja-en.lrc", "song.lrc.translate-report.txt"),
        ("song.txt", "song.ja-en.txt", "song.txt.translate-report.txt"),
    ],
)
def test_output_names(tmp_path, name, output, report):
    content = ["猫がいる"] if name.endswith(".srt") else "[00:01.00]猫がいる\n" if name.endswith(".lrc") else "猫がいる\n"
    doc = read(put(tmp_path, name, content))
    assert output_path(doc, None) == tmp_path / output and report_path(doc, None) == tmp_path / report
    assert output_path(doc, tmp_path / "x") == tmp_path / "x" / output


@pytest.mark.parametrize(
    "name, raw",
    [
        ("a.srt", "猫".encode("shift-jis")),
        ("b.srt", "not an srt".encode()),
        ("c.srt", b""),
        ("d.lrc", b"[ti:nothing]\n"),
        ("e.txt", b"\n\n"),
    ],
)
def test_bad_files(tmp_path, name, raw):
    (tmp_path / name).write_bytes(raw)
    with pytest.raises(Exception, match=name):
        read(tmp_path / name)
