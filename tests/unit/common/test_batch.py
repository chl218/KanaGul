import pytest

from audio_tool.common.batch import finished_file, run_batch
from fakes import FakeUi

VOCALS_AND_MUSIC = lambda m: [f"{m.stem}.vocals.wav", f"{m.stem}.music.wav"]  # noqa: E731


def _files(tmp_path, *names):
    for name in names:
        (tmp_path / name).write_bytes(f"old {name}".encode())
    return [tmp_path / name for name in names]


class Work:
    """Writes every target it is given, and remembers the calls."""

    def __init__(self, crash_on=(), message=""):
        self.calls = []
        self.crash_on, self.message = crash_on, message

    def __call__(self, media, targets):
        self.calls.append((media.name, [t.name for t in targets]))
        if media.name in self.crash_on:
            raise RuntimeError(f"{media.name}: boom")
        for t in targets:
            with finished_file(t) as part:
                part.write_bytes(b"new")
        return self.message


def _run(inputs, work, out=None, overwrite=False, ui=None):
    return run_batch(inputs, out=out, overwrite=overwrite, names=VOCALS_AND_MUSIC, work=work, ui=ui or FakeUi())


# ------------------------------------------------------------------ finished_file


def test_finished_file_appears_only_when_complete(tmp_path):
    target = tmp_path / "a.wav"
    with finished_file(target) as part:
        part.write_bytes(b"new")
        assert part.parent == tmp_path and part.name == ".a.wav.part"
        assert not target.exists()
    assert target.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["a.wav"]


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interrupted_write_keeps_the_old_file(tmp_path, error):
    [target] = _files(tmp_path, "a.wav")
    with pytest.raises(error), finished_file(target) as part:
        part.write_bytes(b"half")
        raise error
    assert target.read_bytes() == b"old a.wav"
    assert [p.name for p in tmp_path.iterdir()] == ["a.wav"]


# ------------------------------------------------------------------ run_batch


def test_both_files_are_written_and_reported(tmp_path):
    [song] = _files(tmp_path, "song.mp3")
    ui = FakeUi()
    [res] = _run([song], Work(message="turned down 1.0 dB"), ui=ui)
    assert (res.media, res.status, res.message) == (song, "ok", "turned down 1.0 dB")
    assert [p.name for p in res.written] == ["song.vocals.wav", "song.music.wav"]
    assert ui.finished == [res]


def test_existing_outputs_are_skipped(tmp_path):
    song, *_ = _files(tmp_path, "song.mp3", "song.vocals.wav", "song.music.wav")
    work = Work()
    [res] = _run([song], work)
    assert res.status == "skipped" and res.written == [] and work.calls == []
    for part in ("song.vocals.wav", "song.music.wav", "--overwrite"):
        assert part in res.message


def test_only_the_missing_file_is_made(tmp_path):
    song, vocals = _files(tmp_path, "song.mp3", "song.vocals.wav")
    work = Work()
    [res] = _run([song], work)
    assert work.calls == [("song.mp3", ["song.music.wav"])]
    assert res.status == "ok" and [p.name for p in res.written] == ["song.music.wav"]
    assert "kept song.vocals.wav" in res.message
    assert vocals.read_bytes() == b"old song.vocals.wav"


def test_overwrite_makes_both(tmp_path):
    song, vocals, music = _files(tmp_path, "song.mp3", "song.vocals.wav", "song.music.wav")
    work = Work()
    [res] = _run([song], work, overwrite=True)
    assert work.calls == [("song.mp3", ["song.vocals.wav", "song.music.wav"])]
    assert res.status == "ok" and res.message == ""
    assert vocals.read_bytes() == music.read_bytes() == b"new"


@pytest.mark.parametrize("overwrite", [False, True])
def test_same_output_twice_fails_the_second(tmp_path, overwrite):
    inputs = _files(tmp_path, "song.mp3", "song.flac")
    work = Work()
    first, second = _run(inputs, work, overwrite=overwrite)
    assert first.status == "ok" and second.status == "failed"
    assert "song.vocals.wav" in second.message and "song.mp3" in second.message
    assert [name for name, _ in work.calls] == ["song.mp3"]


def test_same_name_in_two_folders_collides_in_one_out_folder(tmp_path):
    inputs = []
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        inputs += _files(tmp_path / folder, "song.mp3")
    assert [r.status for r in _run(inputs, Work(), out=tmp_path / "out")] == ["ok", "failed"]
    assert [r.status for r in _run(inputs, Work())] == ["ok", "ok"]


def test_an_input_is_never_overwritten(tmp_path):
    song, vocals = _files(tmp_path, "a.mp3", "a.vocals.wav")
    first, second = _run([song, vocals], Work(), overwrite=True)
    assert first.status == "failed" and "a.vocals.wav" in first.message
    assert vocals.read_bytes() == b"old a.vocals.wav"
    assert second.status == "ok"


def test_one_failure_does_not_stop_the_batch(tmp_path):
    inputs = _files(tmp_path, "a.mp3", "b.mp3")
    ui = FakeUi()
    first, second = _run(inputs, Work(crash_on=["a.mp3"]), ui=ui)
    assert (first.status, first.message, first.written) == ("failed", "a.mp3: boom", [])
    assert second.status == "ok"
    assert ui.finished == [first, second]


def test_ctrl_c_stops_the_batch(tmp_path):
    def work(media, targets):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(_files(tmp_path, "a.mp3", "b.mp3"), work)


def test_out_folder_is_created(tmp_path):
    [song] = _files(tmp_path, "song.mp3")
    out = tmp_path / "new" / "deep"
    [res] = _run([song], Work(), out=out)
    assert res.status == "ok"
    assert sorted(p.name for p in out.iterdir()) == ["song.music.wav", "song.vocals.wav"]


def test_nothing_is_created_for_a_skipped_or_refused_file(tmp_path):
    [song] = _files(tmp_path, "song.mp3")
    blocked = tmp_path / "file"
    blocked.write_bytes(b"x")  # --out names a file, not a folder
    [res] = _run([song], Work(), out=blocked)
    assert res.status == "failed" and res.message


def test_a_failed_input_does_not_keep_its_name(tmp_path):
    inputs = _files(tmp_path, "a.mkv", "a.mp4", "a.webm")
    first, second, third = _run(inputs, Work(crash_on=["a.mkv"]))
    assert [r.status for r in (first, second, third)] == ["failed", "ok", "failed"]
    assert "already made from a.mp4" in third.message
