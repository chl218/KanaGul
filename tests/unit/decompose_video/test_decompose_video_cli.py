import shutil
from pathlib import Path

import pytest

from audio_tool.cli import main
from audio_tool.common.progress import SavedResult
from audio_tool.decompose_video import pipeline
from tones import video


@pytest.fixture
def env(monkeypatch, tmp_path):
    """ffmpeg is there and the pipeline is a stand-in that records how it was called."""
    state = {"calls": [], "status": "ok", "raise": None}
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.chdir(tmp_path)
    for name in ("clip.mp4", "talk.mp3"):
        (tmp_path / name).write_bytes(b"x")

    def run(inputs, *, out, overwrite, ui):
        state["calls"].append({"inputs": [p.name for p in inputs], "out": out, "overwrite": overwrite})
        if state["raise"]:
            raise state["raise"]
        for p in inputs:
            ui.file_start(p, 1, 1)
            ui.stage(p, "audio")
        return [SavedResult(p, state["status"], []) for p in inputs]

    monkeypatch.setattr(pipeline, "run", run)
    return state


def run(*args):
    return main(["decompose-video", *args])


def test_flags_reach_the_run(env):
    assert run("clip.mp4") == 0
    assert run("--out", "audio", "clip.mp4", "--overwrite") == 0
    assert env["calls"] == [
        {"inputs": ["clip.mp4"], "out": None, "overwrite": False},
        {"inputs": ["clip.mp4"], "out": Path("audio"), "overwrite": True},
    ]


def test_quiet_hides_the_bar_but_not_the_summary(env, capsys):
    run("clip.mp4")
    assert "extract audio" in capsys.readouterr().err
    run("clip.mp4", "--quiet")
    captured = capsys.readouterr()
    assert captured.err == "" and "clip.mp4" in captured.out


def test_a_named_audio_file_is_refused(env, capsys):
    assert run("talk.mp3") == 2
    assert "talk.mp3: is already audio" in capsys.readouterr().err
    assert env["calls"] == []


def test_no_files_exits_2_and_mentions_help(env, capsys):
    assert run() == 2
    assert "audio-tool decompose-video --help" in capsys.readouterr().err


def test_a_folder_takes_only_videos(env, tmp_path, capsys):
    assert run(".") == 0
    assert env["calls"][0]["inputs"] == ["clip.mp4"]
    (tmp_path / "empty").mkdir()
    assert run("empty") == 2
    assert "no video files" in capsys.readouterr().err


def test_missing_ffmpeg_exits_2(env, monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert run("clip.mp4") == 2
    assert "ffmpeg" in capsys.readouterr().err and env["calls"] == []


def test_a_failed_file_exits_1(env):
    env["status"] = "failed"
    assert run("clip.mp4") == 1


def test_a_skipped_file_exits_0(env):
    env["status"] = "skipped"
    assert run("clip.mp4") == 0


def test_ctrl_c_exits_130(env, capsys):
    env["raise"] = KeyboardInterrupt()
    assert run("clip.mp4") == 130
    assert "interrupted" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_it_needs_no_models(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path / "nothing"))
    clip = video(tmp_path / "clip.mp4")
    assert run(str(clip)) == 0
    assert (tmp_path / "clip.audio.wav").is_file()
    assert "clip.audio.wav" in capsys.readouterr().out
