import subprocess
from subprocess import CompletedProcess

import pytest

from kanagul.audio import MediaError, extract_audio, probe_duration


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
