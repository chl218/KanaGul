from pathlib import Path

from kanagul import config
from kanagul.cli import main


def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "kanagul 0.1.0"


def test_models_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("KANAGUL_HOME", str(tmp_path))
    assert config.models_dir() == tmp_path / "models"


def test_models_dir_default_not_localappdata(monkeypatch):
    monkeypatch.delenv("KANAGUL_HOME", raising=False)
    assert config.models_dir() == Path.home() / ".cache" / "kanagul" / "models"
