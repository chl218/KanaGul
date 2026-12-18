import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from audio_tool.common import audio
from audio_tool.decompose_video import pipeline
from fakes import FakeUi
from tones import video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _run(inputs, ui=None, out=None, overwrite=False):
    return pipeline.run(inputs, out=out, overwrite=overwrite, ui=ui or FakeUi())


def _pitch(path) -> float:
    pcm, rate = sf.read(str(path), always_2d=True)
    return float(np.argmax(np.abs(np.fft.rfft(pcm[:, 0]))) * rate / len(pcm))


def test_video_audio_is_saved(tmp_path):
    clip = video(tmp_path / "clip.mp4", rate=48000)
    (tmp_path / "clip.wav").write_bytes(b"the user's own")
    ui = FakeUi()
    [res] = _run([clip], ui)
    assert (res.status, res.message, res.written) == ("ok", "", [tmp_path / "clip.audio.wav"])
    info = sf.info(str(tmp_path / "clip.audio.wav"))
    assert (info.samplerate, info.channels, info.subtype) == (48000, 2, "PCM_16")
    assert info.duration == pytest.approx(2.0, abs=0.1)
    assert (tmp_path / "clip.wav").read_bytes() == b"the user's own"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.audio.wav", "clip.mp4", "clip.wav"]
    assert ui.stages == ["audio"]


def test_video_without_sound_fails_and_the_rest_continue(tmp_path):
    silent, clip = video(tmp_path / "a.mp4", tones=()), video(tmp_path / "b.mp4")
    first, second = _run([silent, clip])
    assert first.status == "failed" and "a.mp4: no audio stream" in first.message
    assert second.status == "ok"
    assert not (tmp_path / "a.audio.wav").exists()


def test_unknown_length_still_extracts(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "duration_if_known", lambda src: None)
    ui = FakeUi()
    [res] = _run([video(tmp_path / "clip.webm")], ui)
    assert res.status == "ok" and ui.progressed == []
    assert sf.info(str(res.written[0])).duration == pytest.approx(2.0, abs=0.1)


def test_first_audio_track_only(tmp_path):
    [res] = _run([video(tmp_path / "clip.mkv", tones=(440, 1000))])
    assert _pitch(res.written[0]) == pytest.approx(440, abs=5)


def test_progress_reaches_the_end(tmp_path):
    ui = FakeUi()
    _run([video(tmp_path / "clip.mp4")], ui)
    done = [d for _, d, _ in ui.progressed]
    assert done == sorted(done)
    stage, last, total = ui.progressed[-1]
    assert stage == "audio" and last == total == pytest.approx(2.0, abs=0.1)


def test_big_files_stay_readable(tmp_path, monkeypatch):
    """Past 4 GB a plain WAV header cannot hold the length; ffmpeg then has to switch to RF64."""
    seen = []
    clip = video(tmp_path / "clip.mp4")
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: seen.append(args) or real(args, **kw))
    _run([clip])
    [args] = [a for a in seen if a[0] == "ffmpeg"]
    assert args[args.index("-rf64") + 1] == "auto"


def test_names_follow_the_out_folder(tmp_path):
    [res] = _run([video(tmp_path / "宇多田 [live].mp4")], out=tmp_path / "out")
    assert res.written == [tmp_path / "out" / "宇多田 [live].audio.wav"] and res.written[0].is_file()
