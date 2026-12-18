from audio_tool.common.models import Caption
from audio_tool.common.srt import render_srt
from audio_tool.translate.documents import read_document
from audio_tool.translate.published import find_published, pair_lyric_lines


def srt(folder, name="song.ja.srt", lines=("猫がいる", "傘をさす")):
    p = folder / name
    p.write_text(render_srt([Caption(i * 4.0, i * 4.0 + 2.0, t) for i, t in enumerate(lines)]), "utf-8", newline="")
    return p


def doc_of(path):
    return read_document(path, lang=None, music=False)


def test_published_precedence(tmp_path):
    path = srt(tmp_path)
    given = tmp_path / "mine.txt"
    given.write_text("Given\n", "utf-8")
    (tmp_path / "song.en.txt").write_text("En file\n", "utf-8")
    (tmp_path / "song.txt").write_text("猫がいる\nTxt\n", "utf-8")
    (tmp_path / "song.lrc").write_text("[00:01.00]猫がいる\n[00:01.00]Lrc\n[00:04.00]傘をさす\n", "utf-8")

    def found(translation=None):
        pub = find_published(doc_of(path), translation)
        return pub and (pub.name, pub.per_caption or pub.lines)

    assert found(given) == ("mine.txt", ["Given"])
    assert found() == ("song.en.txt", ["En file"])
    (tmp_path / "song.en.txt").unlink()
    assert found() == ("song.txt", ["Txt"])
    (tmp_path / "song.txt").unlink()
    assert found() == ("song.lrc", ["Lrc", None])
    (tmp_path / "song.lrc").unlink()
    assert found() is None


def test_embedded_english_is_the_last_choice(tmp_path):
    lrc = tmp_path / "song.lrc"
    lrc.write_text("[00:01.00]猫がいる\n[00:01.00]Lrc\n", "utf-8")
    assert find_published(doc_of(lrc), None).per_caption == ["Lrc"]
    (tmp_path / "song.txt").write_text("猫がいる\nTxt\n", "utf-8")
    doc = doc_of(lrc)
    assert find_published(doc, None).name == "song.txt"
    assert any("song.txt" in w and "instead" in w for w in doc.warnings)


def test_lrc_english_for_captions_that_are_not_its_lines_is_matched_by_native_text(tmp_path):
    (tmp_path / "song.lrc").write_text("[00:01.00]猫がいる\n[00:01.00]A cat\n[00:04.00]歩く\n", "utf-8")
    pub = find_published(doc_of(srt(tmp_path)), None)  # the second caption differs, so these were transcribed
    assert (pub.per_caption, pub.lines, pub.natives) == (None, ["A cat"], {0: "猫がいる"})


def test_plain_lyrics_beside_the_srt_are_not_published_english(tmp_path):
    path = srt(tmp_path)
    (tmp_path / "song.txt").write_text("猫がいる\n傘をさす\n", "utf-8")
    assert find_published(doc_of(path), None) is None


def test_simplified_lyrics_pair_with_traditional_captions(tmp_path):
    path = srt(tmp_path, "song.zh.srt", ("小貓坐在門口", "等著下雨"))
    (tmp_path / "song.lrc").write_text("[00:01.00]小猫坐在门口\n[00:04.00]等着下雨\n", "utf-8")
    (tmp_path / "song.txt").write_text("小猫坐在门口\nA kitten\n\n等着下雨\nWaiting\n", "utf-8")
    doc = doc_of(path)
    assert doc.lyric_lines
    assert pair_lyric_lines(doc, find_published(doc, None)) == (["A kitten", "Waiting"], None)


def test_count_pairing_uses_all_lyric_lines(tmp_path):
    (tmp_path / "song.lrc").write_text("[00:01.00]猫がいる\n[00:04.00]傘をさす\n[00:09.00]歩く\n", "utf-8")
    (tmp_path / "song.en.txt").write_text("A\nB\nC\n", "utf-8")
    doc = doc_of(srt(tmp_path))  # the last .lrc line fell past the end of the audio
    assert pair_lyric_lines(doc, find_published(doc, None)) == (["A", "B"], None)
    (tmp_path / "song.en.txt").write_text("A\nB\n", "utf-8")
    values, flag = pair_lyric_lines(doc, find_published(doc, None))
    assert values is None and "2 lines, expected 3" in flag.detail
