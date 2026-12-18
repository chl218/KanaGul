import os
import subprocess
import sys
from pathlib import Path

import pytest

from audio_tool import cli
from audio_tool.transcribe import model_store
from audio_tool.common.models import TrackKind
from audio_tool.translate.ollama_client import OllamaUnavailable
from audio_tool.common.progress import FileResult


class FakeOllama:
    def __init__(self, models=None, down=False):
        self.models = {"qwen3.5:9b": 6_600_000_000, "gpt-oss:20b": 13_000_000_000} if models is None else models
        self.down = down

    def list_models(self):
        if self.down:
            raise OllamaUnavailable("connection refused")
        return self.models


def _result(media, status="ok"):
    return FileResult(Path(media), status, "ja", {TrackKind.NATIVE: "lrc"}, 4, 0, "" if status != "failed" else "boom")


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Everything present and healthy; pipeline.run replaced by a recorder."""
    state = {"ollama": FakeOllama(), "missing_models": set(), "runs": [], "status": "ok"}
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(cli, "_model_present", lambda name: name not in state["missing_models"])
    monkeypatch.setattr(cli, "_ollama_client", lambda url: state["ollama"])

    def fake_run(inputs, opts, engines, ui):
        state["runs"].append((inputs, opts, engines))
        return [_result(m, state["status"]) for m in inputs]

    monkeypatch.setattr("audio_tool.pipeline.run", fake_run)
    media = tmp_path / "song.mp3"
    media.write_bytes(b"x")
    state["media"] = media
    return state


def test_lyrics_flag_with_multiple_inputs_is_usage_error(env, tmp_path, capsys):
    b = tmp_path / "b.mp3"
    b.write_bytes(b"x")
    lyr = tmp_path / "l.txt"
    lyr.write_text("hi", encoding="utf-8")
    assert cli.main([str(env["media"]), str(b), "--lyrics", str(lyr)]) == 2
    assert "--lyrics" in capsys.readouterr().err
    assert env["runs"] == []


def test_non_local_ollama_url_warns(env, capsys):
    assert cli.main([str(env["media"]), "--ollama-url", "http://192.168.1.5:11434"]) == 0
    err = capsys.readouterr().err
    assert "leave the machine" in err
    assert "192.168.1.5" in err


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"])
def test_localhost_variants_do_not_warn(env, capsys, url):
    assert cli.main([str(env["media"]), "--ollama-url", url]) == 0
    assert "leave the machine" not in capsys.readouterr().err


def test_missing_model_exit_2_says_run_setup(env, capsys):
    env["missing_models"].add("whisper-large-v3")
    assert cli.main([str(env["media"])]) == 2
    assert "audio-tool setup" in capsys.readouterr().err
    assert env["runs"] == []


def test_demucs_needed_only_when_music_possible(env, tmp_path, capsys):
    env["missing_models"].add("htdemucs")
    assert cli.main([str(env["media"])]) == 0
    assert cli.main([str(env["media"]), "--music"]) == 2
    assert "audio-tool setup" in capsys.readouterr().err
    (tmp_path / "song.lrc").write_text("[00:01.00]hi", encoding="utf-8")
    assert cli.main([str(env["media"])]) == 2  # a matching lyrics file implies music


def test_missing_ffmpeg_exit_2(env, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.main([str(env["media"])]) == 2
    assert "ffmpeg" in capsys.readouterr().err


def test_ollama_down_exit_2_unless_no_translate(env, capsys):
    env["ollama"] = FakeOllama(down=True)
    assert cli.main([str(env["media"])]) == 2
    assert "Ollama is not running at http://localhost:11434" in capsys.readouterr().err
    assert cli.main([str(env["media"]), "--no-translate"]) == 0
    assert len(env["runs"]) == 1


def test_ollama_needed_for_check_even_with_no_translate(env):
    env["ollama"] = FakeOllama(down=True)
    assert cli.main([str(env["media"]), "--no-translate", "--check"]) == 2


def test_ollama_model_missing_message(env, capsys):
    env["ollama"] = FakeOllama(models={"gpt-oss:20b": 1})
    assert cli.main([str(env["media"])]) == 2
    assert "ollama pull qwen3.5:9b" in capsys.readouterr().err


def test_check_model_must_be_installed(env, capsys):
    env["ollama"] = FakeOllama(models={"qwen3.5:9b": 1})
    assert cli.main([str(env["media"]), "--check"]) == 2
    assert "ollama pull gpt-oss:20b" in capsys.readouterr().err


def test_setup_downloads_only_models_that_fail_verify(monkeypatch, env, capsys):
    downloaded, verified = [], []
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: downloaded.append(name))
    monkeypatch.setattr(model_store, "verify", lambda name: verified.append(name) or (["x"] if name == "htdemucs" else []))
    assert cli.main(["setup"]) == 0
    assert downloaded == ["htdemucs"]
    assert sorted(verified) == sorted(model_store.MANIFESTS)  # each model hashed once


def test_setup_on_a_good_store_downloads_nothing(monkeypatch, env):
    verified = []
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: pytest.fail("no download"))
    monkeypatch.setattr(model_store, "verify", lambda name: verified.append(name) or [])
    assert cli.main(["setup"]) == 0
    assert sorted(verified) == sorted(model_store.MANIFESTS)


def test_setup_verify_never_downloads(monkeypatch, env):
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: pytest.fail("no download"))
    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])
    assert cli.main(["setup", "--verify"]) == 2


def test_setup_unexpected_errors_surface(monkeypatch, env):
    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])

    def bug(name, progress=None):
        raise RuntimeError("bug")

    monkeypatch.setattr(model_store, "download", bug)
    with pytest.raises(RuntimeError):
        cli.main(["setup"])


def test_setup_network_errors_are_reported(monkeypatch, env, capsys):
    import httpx

    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])

    def offline(name, progress=None):
        raise httpx.ConnectError("no network")

    monkeypatch.setattr(model_store, "download", offline)
    assert cli.main(["setup"]) == 2
    assert "no network" in capsys.readouterr().err


def test_setup_verify_reports_bad_files(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: ["model.bin"] if name == "htdemucs" else [])
    assert cli.main(["setup", "--verify"]) == 2
    out = capsys.readouterr()
    assert "model.bin" in out.out + out.err


def test_setup_download_failure_exit_2(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: ["x"])

    def boom(name, progress=None):
        raise model_store.ModelCorrupt(f"{name}: failed SHA-256 check")

    monkeypatch.setattr(model_store, "download", boom)
    assert cli.main(["setup"]) == 2
    assert "SHA-256" in capsys.readouterr().err


def test_setup_reports_missing_ollama_model(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: None)
    env["ollama"] = FakeOllama(models={"gpt-oss:20b": 1})
    assert cli.main(["setup"]) == 2
    assert "ollama pull qwen3.5:9b" in capsys.readouterr().err


def test_setup_missing_check_model_is_only_a_notice(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: None)
    env["ollama"] = FakeOllama(models={"qwen3.5:9b": 1})
    assert cli.main(["setup"]) == 0
    assert "ollama pull gpt-oss:20b" in capsys.readouterr().out


def test_setup_ffmpeg_missing_exit_2(monkeypatch, env, capsys):
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    monkeypatch.setattr(model_store, "download", lambda name, progress=None: None)
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.main(["setup"]) == 2
    assert "ffmpeg" in capsys.readouterr().err


def test_unknown_whisper_model_is_usage_error(env, capsys):
    assert cli.main([str(env["media"]), "--whisper-model", "tiny"]) == 2
    assert "tiny" in capsys.readouterr().err


def test_no_inputs_is_usage_error(env):
    assert cli.main([]) == 2


def test_missing_input_exit_2(env, tmp_path, capsys):
    assert cli.main([str(tmp_path / "nope.mp3")]) == 2
    assert "nope.mp3" in capsys.readouterr().err


def test_exit_1_when_any_file_failed(env):
    env["status"] = "failed"
    assert cli.main([str(env["media"])]) == 1


def test_skipped_files_exit_0(env):
    env["status"] = "skipped"
    assert cli.main([str(env["media"])]) == 0


def test_options_reach_run_options(env, tmp_path):
    assert cli.main(
        [str(env["media"]), "--music", "--lang", "ko", "--out", str(tmp_path / "o"), "--no-romaji",
         "--llm", "qwen3.5:9b", "--cantonese-style", "jyutping", "--overwrite", "--quiet", "--realign"]
    ) == 0
    _, opts, _ = env["runs"][0]
    assert opts.music and opts.lang == "ko" and opts.out == tmp_path / "o" and opts.no_romaji
    assert opts.cantonese_style == "jyutping" and opts.overwrite and opts.quiet and opts.realign


def test_lang_auto_means_none(env):
    cli.main([str(env["media"]), "--lang", "auto"])
    assert env["runs"][0][1].lang is None


def test_hf_offline_set_for_runs(env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    cli.main([str(env["media"])])
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_hf_offline_set_for_setup_verify(env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(model_store, "verify", lambda name: [])
    cli.main(["setup", "--verify"])
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_ctrl_c_exits_130(env, monkeypatch, capsys):
    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr("audio_tool.pipeline.run", interrupted)
    assert cli.main([str(env["media"])]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_ollama_client_uses_url_and_real_sleep(env):
    cli.main([str(env["media"]), "--ollama-url", "http://localhost:9999"])
    engines = env["runs"][0][2]
    import time

    assert engines.sleep is time.sleep


def test_engine_factory_remembers_a_missing_model_and_does_not_rehash(monkeypatch):
    import audio_tool.transcribe.engine as transcribe

    calls = []

    def missing(*a, **k):
        calls.append(1)
        raise model_store.ModelMissing("Run 'audio-tool setup' \u2014 whisper-large-v3 not found")

    monkeypatch.setattr(transcribe, "Transcriber", missing)
    failures = []
    engines = cli._build_engines("http://localhost:11434", failures)
    for _ in range(3):
        with pytest.raises(model_store.ModelMissing) as e:
            engines.transcriber_factory()
    assert len(calls) == 1
    assert str(e.value).count("audio-tool setup") == 1  # no doubled hint
    assert len(failures) == 1


def test_engine_factory_hints_setup_for_corrupt_model(monkeypatch):
    import audio_tool.transcribe.engine as transcribe

    def corrupt(*a, **k):
        raise model_store.ModelCorrupt("whisper-large-v3: failed SHA-256 check: model.bin")

    monkeypatch.setattr(transcribe, "Transcriber", corrupt)
    engines = cli._build_engines("http://localhost:11434")
    with pytest.raises(model_store.ModelCorrupt, match="audio-tool setup"):
        engines.transcriber_factory()


def test_model_failure_during_run_exits_2(env, monkeypatch, capsys):
    import audio_tool.transcribe.engine as transcribe

    calls = []

    def missing(*a, **k):
        calls.append(1)
        raise model_store.ModelMissing("Run 'audio-tool setup' \u2014 whisper-large-v3 not found")

    monkeypatch.setattr(transcribe, "Transcriber", missing)

    def run_two_files(inputs, opts, engines, ui):
        out = []
        for m in inputs * 2:
            try:
                engines.transcriber_factory()
            except model_store.ModelMissing as e:
                out.append(FileResult(m, "failed", None, {}, 0, 0, f"native: {e}"))
        return out

    monkeypatch.setattr("audio_tool.pipeline.run", run_two_files)
    assert cli.main([str(env["media"])]) == 2
    assert len(calls) == 1
    assert "audio-tool setup" in capsys.readouterr().err


def test_presence_check_does_not_hash(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path))
    monkeypatch.setattr(model_store, "verify", lambda name: pytest.fail("must not hash"))
    assert cli._model_present("whisper-large-v3") is False
    folder = model_store.model_path("whisper-large-v3")
    folder.mkdir(parents=True)
    for rel in model_store.MANIFESTS["whisper-large-v3"].files:
        (folder / rel).write_bytes(b"x")
    assert cli._model_present("whisper-large-v3") is True


def test_importing_cli_does_not_import_torch():
    code = "import sys, audio_tool.cli; heavy = [m for m in ('torch', 'faster_whisper', 'huggingface_hub', 'stable_whisper') if m in sys.modules]; print(heavy); sys.exit(1 if heavy else 0)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_help_lists_options(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for opt in ("--music", "--lyrics", "--check-llm", "--cantonese-style", "--ollama-url", "--quiet", "setup"):
        assert opt in out
    assert "published English translation for a single input (works with or without lyrics)" in " ".join(out.split())


def test_energy_factory_returns_a_callable_over_time_spans(monkeypatch):
    import audio_tool.transcribe.separate as separate

    class FakeEnergy:
        def __init__(self, path):
            self.path = path

        def __call__(self, start, end):
            return -12.5

    monkeypatch.setattr(separate, "VocalEnergy", FakeEnergy)
    energy = cli._build_engines("http://localhost:11434").energy_factory(Path("vocals.wav"))
    assert energy(1.0, 2.0) == -12.5  # the pipeline and guard call energy(start, end)


def test_timeline_start_defaults_to_one_hour(env):
    cli.main([str(env["media"])])
    assert env["runs"][0][1].timeline_start_s == 3600.0


def test_timeline_start_zero_and_custom(env):
    cli.main([str(env["media"]), "--timeline-start", "0"])
    cli.main([str(env["media"]), "--timeline-start", "00:00:10.5"])
    assert [r[1].timeline_start_s for r in env["runs"]] == [0.0, 10.5]


@pytest.mark.parametrize("bad", ["01:00:00:00", "soon", "25:61:00"])
def test_bad_timeline_start_is_usage_error(env, capsys, bad):
    assert cli.main([str(env["media"]), "--timeline-start", bad]) == 2
    assert "--timeline-start" in capsys.readouterr().err
    assert env["runs"] == []


def test_lyric_marks_option(env, capsys):
    cli.main([str(env["media"])])
    cli.main([str(env["media"]), "--lyric-marks", "italic"])
    assert [r[1].lyric_marks for r in env["runs"]] == ["none", "italic"]
    assert cli.main([str(env["media"]), "--lyric-marks", "bold"]) == 2


def test_setup_is_a_subcommand_even_with_a_setup_folder_here(monkeypatch, tmp_path):
    (tmp_path / "setup").mkdir()
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(cli, "_setup", lambda args: calls.append(args.verify) or 0)
    monkeypatch.setattr(cli, "_run", lambda argv: calls.append(argv) or 0)
    assert cli.main(["setup", "--verify"]) == 0
    assert cli.main(["./setup"]) == 0  # the folder named setup, as an input
    assert calls == [True, ["./setup"]]
