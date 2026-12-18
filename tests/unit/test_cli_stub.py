from pathlib import Path

from audio_tool.transcribe import config
from audio_tool.cli import main


def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "audio-tool 0.2.0"


def test_models_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path))
    assert config.models_dir() == tmp_path / "models"


def test_models_dir_default_not_localappdata(monkeypatch):
    monkeypatch.delenv("AUDIO_TOOL_HOME", raising=False)
    monkeypatch.setenv("KANAGUL_HOME", "C:/old")  # the old name is not read
    assert config.models_dir() == Path.home() / ".cache" / "audio-tool" / "models"
