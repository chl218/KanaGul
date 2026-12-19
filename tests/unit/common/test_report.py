from audio_tool.common.models import Caption, Flag, FlagReason, TrackKind
from audio_tool.common.report import write_report

SOURCES = {TrackKind.NATIVE: "lrc", TrackKind.ROMAN: "generated", TrackKind.EN: "generated"}


def test_report_format(tmp_path):
    caps = {TrackKind.NATIVE: [Caption(83.45, 85.0, "東京")], TrackKind.EN: [Caption(83.45, 85.0, "[translation failed]")]}
    write_report(
        tmp_path / "r.txt",
        tool="translate",
        media_name="song.mp3",
        lang="ja",
        sources=SOURCES,
        models={"translate": "qwen3.5:9b"},
        warnings=[],
        flags=[Flag(83.45, TrackKind.EN, FlagReason.TRANSLATION_FAILED, "東京")],
        captions_by_track=caps,
    )
    raw = (tmp_path / "r.txt").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    assert raw.decode("utf-8") == (
        "audio-tool translate report: song.mp3\n"
        "Language: ja\n"
        "Sources: native=lrc, roman=generated, en=generated\n"
        "Models: translate=qwen3.5:9b\n"
        "Flags: 1\n\n"
        "00:01:23,450  [en]  translation failed\n"
        "    native: 東京\n"
        "    en: [translation failed]\n"
    )


def test_report_no_flags_says_so(tmp_path):
    write_report(
        tmp_path / "r.txt",
        tool="translate",
        media_name="s.mp3",
        lang="ko",
        sources={TrackKind.EN: "generated", TrackKind.NATIVE: "whisper"},
        models={},
        warnings=[],
        flags=[],
        captions_by_track={},
    )
    text = (tmp_path / "r.txt").read_text("utf-8")
    assert "Sources: native=whisper, en=generated\n" in text
    assert text.endswith("Flags: 0\n\nNo flags.\n")


def test_report_sorted_by_time_and_includes_detail(tmp_path):
    caps = {
        TrackKind.NATIVE: [Caption(1.0, 2.0, "一"), Caption(5.0, 6.0, "二")],
        TrackKind.EN: [Caption(1.0, 2.0, "One"), Caption(5.0, 6.0, "Bye")],
    }
    flags = [
        Flag(5.0, TrackKind.EN, FlagReason.CHECK_MISMATCH, "二", "says hello, not bye"),
        Flag(1.0, TrackKind.NATIVE, FlagReason.LOW_CONFIDENCE_TRANSCRIPTION, "一"),
    ]
    write_report(
        tmp_path / "r.txt",
        tool="translate",
        media_name="s.mp3",
        lang="ja",
        sources=SOURCES,
        models={"translate": "a", "check": "b"},
        warnings=["Ollama was slow"],
        flags=flags,
        captions_by_track=caps,
    )
    assert (tmp_path / "r.txt").read_text("utf-8") == (
        "audio-tool translate report: s.mp3\n"
        "Language: ja\n"
        "Sources: native=lrc, roman=generated, en=generated\n"
        "Models: translate=a, check=b\n"
        "Flags: 2\n\n"
        "Warnings:\n"
        "  - Ollama was slow\n\n"
        "00:00:01,000  [native]  low-confidence transcription\n"
        "    native: 一\n\n"
        "00:00:05,000  [en]  check: meaning mismatch\n"
        "    detail: says hello, not bye\n"
        "    native: 二\n"
        "    en: Bye\n"
    )


def test_whole_file_warning_shows_no_time_and_no_caption(tmp_path):
    caps = {TrackKind.NATIVE: [Caption(0.0, 2.0, "一")], TrackKind.EN: [Caption(0.0, 2.0, "One")]}
    write_report(
        tmp_path / "r.txt",
        tool="translate",
        media_name="s.srt",
        lang="ja",
        sources={},
        models={},
        warnings=[],
        flags=[
            Flag(0.0, TrackKind.EN, FlagReason.READING_SPEED, "一", "30.0 characters per second", caption=0),
            Flag(0.0, TrackKind.EN, FlagReason.PUBLISHED_IGNORED, "", "s.en.txt: 1 lines, expected 3"),
        ],
        captions_by_track=caps,
    )
    assert (tmp_path / "r.txt").read_text("utf-8").split("Flags: 2\n\n")[1] == (
        "whole file  [en]  published file ignored\n"
        "    detail: s.en.txt: 1 lines, expected 3\n\n"
        "00:00:00,000  [en]  reading speed above 20 characters per second\n"
        "    detail: 30.0 characters per second\n"
        "    native: 一\n"
        "    en: One\n"
    )


def test_report_labels_times_and_notes_them(tmp_path):
    write_report(
        tmp_path / "r.txt",
        tool="translate",
        media_name="s.txt",
        lang="ja",
        sources={},
        models={},
        warnings=[],
        flags=[Flag(3.0, TrackKind.EN, FlagReason.TRANSLATION_RETRIED, "三")],
        captions_by_track={},
        time_label=lambda t: f"line {t:.0f}",
        time_note="Line numbers count lyric lines.",
    )
    lines = (tmp_path / "r.txt").read_text("utf-8").split("\n")
    assert lines[:2] == ["audio-tool translate report: s.txt", "Line numbers count lyric lines."]
    assert "line 3  [en]  translation retried" in lines
