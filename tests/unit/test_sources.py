from pathlib import Path

import pytest

from kanagul.models import FlagReason, TrackKind
from kanagul.sources import (
    InputError,
    TextFileError,
    expand_inputs,
    find_sidecars,
    pair_published,
    read_lines,
)


def test_sidecars_lrc_wins_and_en_txt_not_lyrics(tmp_path):
    for n in ["song.mp3", "song.txt", "song.lrc", "song.en.txt", "song.roman.txt"]:
        (tmp_path / n).write_text("x", "utf-8")
    s = find_sidecars(tmp_path / "song.mp3")
    assert (s.lyrics.name, s.translation.name, s.roman.name) == ("song.lrc", "song.en.txt", "song.roman.txt")


def test_sidecars_txt_only_and_none(tmp_path):
    (tmp_path / "a.mp3").write_text("x", "utf-8")
    (tmp_path / "a.txt").write_text("x", "utf-8")
    (tmp_path / "b.mp3").write_text("x", "utf-8")
    s = find_sidecars(tmp_path / "a.mp3")
    assert s.lyrics.name == "a.txt" and s.translation is None and s.roman is None
    s = find_sidecars(tmp_path / "b.mp3")
    assert (s.lyrics, s.translation, s.roman) == (None, None, None)


def test_sidecars_for_dotted_and_unicode_names(tmp_path):
    for n in ["BIGBANG.-.Blue.mp3", "BIGBANG.-.Blue.lrc", "宇多田 & 友.mp3", "宇多田 & 友.txt"]:
        (tmp_path / n).write_text("x", "utf-8")
    assert find_sidecars(tmp_path / "BIGBANG.-.Blue.mp3").lyrics.name == "BIGBANG.-.Blue.lrc"
    assert find_sidecars(tmp_path / "宇多田 & 友.mp3").lyrics.name == "宇多田 & 友.txt"


def test_sidecars_ignore_case(tmp_path):
    (tmp_path / "Song.MP3").write_text("x", "utf-8")
    (tmp_path / "song.LRC").write_text("x", "utf-8")
    assert find_sidecars(tmp_path / "Song.MP3").lyrics.name == "song.LRC"


def test_expand_inputs_folder_one_level_and_skips_text(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"")
    (tmp_path / "a.lrc").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.mp3").write_bytes(b"")
    assert expand_inputs([str(tmp_path)]) == [tmp_path / "a.mp3"]


def test_expand_inputs_glob_dedupe_and_sort(tmp_path):
    for n in ["b.mp3", "a.mp3", "c.txt"]:
        (tmp_path / n).write_bytes(b"")
    got = expand_inputs([str(tmp_path / "*.mp3"), str(tmp_path / "a.mp3")])
    assert got == [tmp_path / "a.mp3", tmp_path / "b.mp3"]


def test_expand_inputs_missing_raises(tmp_path):
    with pytest.raises(InputError, match="nope.mp3"):
        expand_inputs([str(tmp_path / "nope.mp3")])
    with pytest.raises(InputError):
        expand_inputs([str(tmp_path / "*.flac")])


def test_read_lines_strips_bom_and_crlf(tmp_path):
    p = tmp_path / "l.txt"
    p.write_bytes(b"\xef\xbb\xbf\xe4\xb8\x80\r\n\r\n\xe4\xba\x8c\r\n")
    assert read_lines(p) == ["一", "二"]


def test_read_lines_non_utf8_raises_named_error(tmp_path):
    p = tmp_path / "sjis.txt"
    p.write_bytes("最後のキス".encode("shift_jis"))
    with pytest.raises(TextFileError, match="sjis.txt"):
        read_lines(p)


def test_pair_published_match_and_none():
    assert pair_published(["a", "b"], 2, TrackKind.EN, "s.en.txt") == (["a", "b"], None)
    assert pair_published(None, 2, TrackKind.EN, "s.en.txt") == (None, None)


def test_pair_published_mismatch_flags():
    lines, flag = pair_published(["a", "b"], 3, TrackKind.EN, "song.en.txt")
    assert lines is None and flag.reason == FlagReason.PUBLISHED_IGNORED and "expected 3" in flag.detail


def test_expand_inputs_dedupes_relative_and_absolute(tmp_path, monkeypatch):
    (tmp_path / "song.mp3").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    got = expand_inputs([str(tmp_path / "song.mp3"), "song.mp3", "./song.mp3", "."])
    assert len(got) == 1
