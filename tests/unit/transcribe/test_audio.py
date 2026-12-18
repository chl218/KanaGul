import subprocess
from subprocess import CompletedProcess

import pytest

from audio_tool.transcribe.audio import MediaError, extract_audio, probe_duration


def test_extract_audio_passes_path_as_single_arg(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kw: calls.append((args, kw)) or CompletedProcess(args, 0, b"", b""),
    )
    src = tmp_path / "宇多田 & 友; rm -rf.mp4"
    extract_audio(src, tmp_path / "o.wav", 16000, 1)
    args, kw = calls[0]
    assert isinstance(args, list) and str(src) in args and kw.get("shell") in (None, False)
    assert args[args.index("-ar") + 1] == "16000" and args[args.index("-ac") + 1] == "1"


def test_extract_audio_failure_names_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kw: CompletedProcess(args, 1, b"", b"boom")
    )
    src = tmp_path / "bad song.mp3"
    with pytest.raises(MediaError, match="bad song.mp3"):
        extract_audio(src, tmp_path / "o.wav", 16000, 1)


def test_probe_duration_no_audio_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kw: CompletedProcess(args, 0, b"\n", b"")
    )
    with pytest.raises(MediaError, match="clip.mp4"):
        probe_duration(tmp_path / "clip.mp4")


def test_probe_duration_zero_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kw: CompletedProcess(args, 0, b"0.000000\n", b"")
    )
    with pytest.raises(MediaError, match="clip.mp4"):
        probe_duration(tmp_path / "clip.mp4")


def test_probe_duration_reads_seconds(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kw: calls.append(args) or CompletedProcess(args, 0, b"12.5\n", b""),
    )
    assert probe_duration(tmp_path / "a b.mp3") == 12.5
    assert isinstance(calls[0], list) and str(tmp_path / "a b.mp3") in calls[0]


def _probe_by_entries(monkeypatch, stream_out: bytes, format_out: bytes):
    """Fake ffprobe: prints a section only if the call asks for it, like the real tool."""

    def run(args, **kw):
        entries = args[args.index("-show_entries") + 1]
        out = b""
        if "stream=" in entries:
            out += stream_out
        if "format=" in entries:
            out += format_out
        return CompletedProcess(args, 0, out, b"")

    monkeypatch.setattr(subprocess, "run", run)


def test_probe_duration_video_only_file_raises(monkeypatch, tmp_path):
    # No audio stream: the stream section is empty but the container still has a duration.
    _probe_by_entries(monkeypatch, b"", b"30.0\n")
    with pytest.raises(MediaError, match="clip.mp4"):
        probe_duration(tmp_path / "clip.mp4")


def test_probe_duration_stream_na_falls_back_to_format(monkeypatch, tmp_path):
    _probe_by_entries(monkeypatch, b"N/A\n", b"42.5\n")
    assert probe_duration(tmp_path / "clip.mkv") == 42.5


def test_probe_duration_stream_na_and_format_na_raises(monkeypatch, tmp_path):
    _probe_by_entries(monkeypatch, b"N/A\n", b"N/A\n")
    with pytest.raises(MediaError, match="clip.mkv"):
        probe_duration(tmp_path / "clip.mkv")
