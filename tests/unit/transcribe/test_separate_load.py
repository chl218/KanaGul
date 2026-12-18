import math
import subprocess
import sys
import wave
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest
import torch

from audio_tool.transcribe.separate import VocalEnergy, blocks, load_demucs_safely

RATE = 44100


def _wav(path: Path, left, right=None, rate: int = RATE) -> Path:
    right = left if right is None else right
    pcm = np.stack([left, right], axis=1)
    data = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)
    return path


def _sine(seconds: float, amp: float, rate: int = RATE):
    t = np.arange(int(seconds * rate)) / rate
    return amp * np.sin(2 * np.pi * 440 * t)


def test_import_is_cheap():
    code = (
        "import sys, audio_tool.transcribe.separate; "
        "print(sorted(m for m in ('torch', 'demucs', 'torchaudio', 'soundfile') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_demucs_load_uses_weights_only(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(torch, "load", lambda *a, **kw: seen.update(kw) or {"klass": None, "args": (), "kwargs": {}, "state": {}})
    with suppress(Exception): load_demucs_safely(tmp_path / "x.th")
    assert seen.get("weights_only") is True


def test_demucs_load_allowlists_only_expected_globals(monkeypatch, tmp_path):
    from demucs.htdemucs import HTDemucs

    allowed = []
    real = torch.serialization.safe_globals

    def spy(globs):
        allowed.extend(globs)
        return real(globs)

    monkeypatch.setattr(torch.serialization, "safe_globals", spy)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: {"klass": None, "args": (), "kwargs": {}, "state": {}})
    with pytest.raises(ValueError):
        load_demucs_safely(tmp_path / "x.th")
    objs = [g[0] if isinstance(g, tuple) else g for g in allowed]
    assert HTDemucs in objs
    # Only the model class and the plain data types this checkpoint stores.
    assert all(getattr(o, "__module__", "").split(".")[0] in ("demucs", "fractions", "numpy") for o in objs)


def test_demucs_load_rejects_non_model_class(monkeypatch, tmp_path):
    from fractions import Fraction

    monkeypatch.setattr(torch, "load", lambda *a, **kw: {"klass": Fraction, "args": (), "kwargs": {}, "state": {}})
    with pytest.raises(ValueError, match="not a Demucs model"):
        load_demucs_safely(tmp_path / "x.th")


def test_blocks_cover_length_with_context():
    out = blocks(length=25, block=10, context=3)
    assert out == [(0, 13, 0, 10), (7, 23, 10, 20), (17, 25, 20, 25)]


def test_blocks_short_input_is_one_block():
    assert blocks(length=5, block=10, context=3) == [(0, 5, 0, 5)]
    assert blocks(length=0, block=10, context=3) == []


def test_energy_of_sine(tmp_path):
    wav = _wav(tmp_path / "v.wav", _sine(2.0, 0.5))
    e = VocalEnergy(wav)
    assert e.db(0.0, 2.0) == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.1)
    assert e.db(0.5, 0.505) == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.5)


def test_energy_silence_and_empty_span(tmp_path):
    sig = np.concatenate([_sine(1.0, 0.5), np.zeros(RATE)])
    e = VocalEnergy(_wav(tmp_path / "v.wav", sig))
    assert e.db(1.0, 2.0) == float("-inf")
    assert e.db(0.5, 0.5) == float("-inf")
    assert e.db(1.5, 1.0) == float("-inf")
    assert e.db(0.0, 1.0) > -10


def test_energy_spans_are_clamped_to_file(tmp_path):
    e = VocalEnergy(_wav(tmp_path / "v.wav", _sine(2.0, 0.5)))
    assert e.db(-5.0, 100.0) == pytest.approx(e.db(0.0, 2.0))
    assert e.db(3.0, 4.0) == float("-inf")


def test_energy_averages_channels(tmp_path):
    e = VocalEnergy(_wav(tmp_path / "v.wav", _sine(1.0, 0.5), np.zeros(RATE)))
    assert e.db(0.0, 1.0) == pytest.approx(20 * math.log10(0.25 / math.sqrt(2)), abs=0.1)


def _bursts(*spans: tuple[float, float], total: float, amp: float = 0.3):
    """Silence of `total` s with a 440 Hz sine burst over each (start, end) span."""
    sig = np.zeros(round(total * RATE))
    for a, b in spans:
        n = round((b - a) * RATE)
        sig[round(a * RATE) : round(a * RATE) + n] = amp * np.sin(2 * np.pi * 440 * np.arange(n) / RATE)
    return sig


def test_onsets_finds_a_burst_after_enough_silence(tmp_path):
    e = VocalEnergy(_wav(tmp_path / "v.wav", _bursts((0.0, 0.5), (0.8, 1.3), total=2.0)))
    found = e.onsets(-35.0, 0.15, 0.05)
    assert len(found) == 1  # the opening burst has no quiet before it
    assert found[0] == pytest.approx(0.8, abs=0.01)


def test_onsets_ignores_a_burst_after_too_short_a_silence(tmp_path):
    e = VocalEnergy(_wav(tmp_path / "v.wav", _bursts((0.2, 0.5), (0.6, 1.0), total=2.0)))
    found = e.onsets(-35.0, 0.15, 0.05)
    assert found == [pytest.approx(0.2, abs=0.01)]  # only the burst after 0.2 s of silence; the 0.1 s gap is not enough


def test_onsets_returns_seconds_in_order(tmp_path):
    e = VocalEnergy(_wav(tmp_path / "v.wav", _bursts((0.5, 0.9), (1.5, 1.9), (2.6, 3.0), total=3.5)))
    found = e.onsets(-35.0, 0.15, 0.05)
    assert found == [pytest.approx(t, abs=0.01) for t in (0.5, 1.5, 2.6)]


def test_onsets_none_in_silence(tmp_path):
    e = VocalEnergy(_wav(tmp_path / "v.wav", np.zeros(RATE)))
    assert e.onsets(-35.0, 0.15, 0.05) == []


def test_real_vocal_energy_is_callable_and_an_onset_source(tmp_path):
    from audio_tool.transcribe.pipeline import OnsetSource

    e = VocalEnergy(_wav(tmp_path / "v.wav", _bursts((0.5, 0.9), total=1.5)))
    assert e(0.4, 1.0) == e.db(0.4, 1.0)  # apply_guard and the split call the object itself
    assert isinstance(e, OnsetSource)


def _tiny_separator():
    """A VocalSeparator on the CPU around a small randomly initialised HTDemucs (no checkpoint)."""
    import warnings

    from demucs.htdemucs import HTDemucs

    from audio_tool.transcribe.separate import _BLOCK_S, VocalSeparator

    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = HTDemucs(sources=["drums", "bass", "other", "vocals"], channels=8, depth=2, t_layers=1, segment=1).eval()
    sep = VocalSeparator.__new__(VocalSeparator)
    sep._torch, sep._device, sep._block_s, sep._model = torch, "cpu", _BLOCK_S, model
    return sep


def test_two_separations_of_the_same_input_are_identical(tmp_path):
    import random

    import soundfile as sf

    rng = np.random.default_rng(0)
    src = _wav(tmp_path / "mix.wav", rng.uniform(-0.3, 0.3, RATE), rng.uniform(-0.3, 0.3, RATE))
    sep = _tiny_separator()
    outs = []
    for n, seed in enumerate((1, 2)):
        random.seed(seed)  # Demucs draws its time shift from the global RNG
        with warnings_off():
            outs.append(sf.read(str(sep.separate(src, tmp_path / f"out{n}")))[0])
    assert np.array_equal(outs[0], outs[1])


def warnings_off():
    return _Quiet()


class _Quiet:
    """Silences the tiny model's initialisation and std() warnings."""

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore")
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def test_separation_leaves_the_global_rng_alone(tmp_path):
    import random

    src = _wav(tmp_path / "mix.wav", _sine(1.0, 0.3))
    sep = _tiny_separator()
    random.seed(7)
    expected = random.Random(7).random()
    with warnings_off():
        sep.separate(src, tmp_path / "out")
    assert random.random() == expected
