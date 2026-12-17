from pathlib import Path

from kanagul.models import TrackKind
from kanagul.pipeline import FileResult
from kanagul.progress import Ui


def _result(name, status="ok", message=""):
    return FileResult(
        Path(name), status, "ja", {TrackKind.NATIVE: "lrc", TrackKind.EN: "generated"}, 12, 3, message
    )


def test_summary_table_columns(capsys):
    Ui(quiet=False).summary([_result("a.mp3"), _result("b.mp3", "failed", "audio: boom")], 65.0)
    out = capsys.readouterr().out
    for column in ("File", "Lang", "Sources", "Captions", "Flags", "Status"):
        assert column in out
    assert "a.mp3" in out and "b.mp3" in out
    assert "ok" in out and "failed" in out
    assert "1m 05s" in out


def test_summary_is_shown_even_when_quiet(capsys):
    Ui(quiet=True).summary([_result("a.mp3")], 3.0)
    assert "a.mp3" in capsys.readouterr().out


def test_quiet_hides_bars_keeps_warnings(capsys):
    ui = Ui(quiet=True)
    media = Path("a.mp3")
    ui.file_start(media, 1, 2)
    ui.stage(media, "native")
    ui.progress(media, 5.0, 10.0)
    ui.warn("careful")
    ui.file_finish(_result("a.mp3"))
    ui.close()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "careful" in captured.err
    assert "file 1/2" not in captured.err
    assert "transcribe" not in captured.err


def test_batch_header_and_stage_lines(capsys):
    ui = Ui(quiet=False)
    media = Path("a.mp3")
    ui.file_start(media, 2, 3)
    ui.stage(media, "audio")
    ui.stage(media, "native")
    ui.progress(media, 5.0, 10.0)
    ui.progress(media, 10.0, 10.0)
    ui.stage(media, "english")
    ui.progress(media, 1, 2)
    ui.warn("heads up [not markup]")
    ui.file_finish(_result("a.mp3"))
    ui.close()
    err = capsys.readouterr().err
    assert "file 2/3" in err and "a.mp3" in err
    assert "extract audio" in err
    assert "transcribe" in err
    assert "translate" in err
    assert "heads up [not markup]" in err


def test_single_file_has_no_batch_header(capsys):
    ui = Ui(quiet=False)
    media = Path("a.mp3")
    ui.file_start(media, 1, 1)
    ui.file_finish(_result("a.mp3"))
    ui.close()
    assert "file 1/1" not in capsys.readouterr().err


def test_ui_satisfies_pipeline_protocol():
    ui = Ui(quiet=True)
    for name in ("file_start", "stage", "progress", "file_finish", "warn"):
        assert callable(getattr(ui, name))
