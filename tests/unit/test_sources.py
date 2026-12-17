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
    split_bilingual_txt,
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


def test_bilingual_txt_pairs(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("最後のキス\nThe last kiss\n東京\nTokyo\n\nI love you\nI love you\n愛してる\nI love you too\n", "utf-8")
    b = split_bilingual_txt(p)
    assert b.lyrics == ["最後のキス", "東京", "I love you", "愛してる"]
    assert b.translation == ["The last kiss", "Tokyo", "I love you", "I love you too"]


def test_plain_lyrics_txt_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("最後のキス\n東京\n\n愛してる\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_odd_block_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("一\nOne\n二\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_latin_pair_must_repeat(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("東京\nTokyo\nhello\ngoodbye\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_latin_pair_repeat_ignores_case_and_space(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("東京\nTokyo\nHello \n hello\n", "utf-8")
    assert split_bilingual_txt(p).lyrics == ["東京", "Hello"]


def test_all_latin_file_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("hello\nhello\nbye\nbye\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_second_line_must_be_latin(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("東京\n大阪\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_blank_file_is_not_bilingual(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("\n  \n\n", "utf-8")
    assert split_bilingual_txt(p) is None


def test_bilingual_bom_and_crlf(tmp_path):
    p = tmp_path / "s.txt"
    p.write_bytes("\ufeff東京\r\nTokyo\r\n \t \r\n\r\n愛\r\nLove\r\n".encode("utf-8"))
    b = split_bilingual_txt(p)
    assert b.lyrics == ["東京", "愛"]
    assert b.translation == ["Tokyo", "Love"]


def test_bilingual_not_utf8_raises(tmp_path):
    p = tmp_path / "jp.txt"
    p.write_bytes("東京\nTokyo\n".encode("shift_jis"))
    with pytest.raises(TextFileError, match="jp.txt"):
        split_bilingual_txt(p)

