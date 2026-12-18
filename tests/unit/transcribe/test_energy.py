import math

import numpy as np
import pytest

from audio_tool.transcribe.energy import VocalEnergy
from tones import RATE, sine, wav


def test_energy_of_sine(tmp_path):
    path = wav(tmp_path / "v.wav", sine(2.0, 0.5))
    e = VocalEnergy(path)
    assert e.db(0.0, 2.0) == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.1)
    assert e.db(0.5, 0.505) == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.5)


def test_energy_silence_and_empty_span(tmp_path):
    sig = np.concatenate([sine(1.0, 0.5), np.zeros(RATE)])
    e = VocalEnergy(wav(tmp_path / "v.wav", sig))
    assert e.db(1.0, 2.0) == float("-inf")
    assert e.db(0.5, 0.5) == float("-inf")
    assert e.db(1.5, 1.0) == float("-inf")
    assert e.db(0.0, 1.0) > -10


def test_energy_spans_are_clamped_to_file(tmp_path):
    e = VocalEnergy(wav(tmp_path / "v.wav", sine(2.0, 0.5)))
    assert e.db(-5.0, 100.0) == pytest.approx(e.db(0.0, 2.0))
    assert e.db(3.0, 4.0) == float("-inf")


def test_energy_averages_channels(tmp_path):
    e = VocalEnergy(wav(tmp_path / "v.wav", sine(1.0, 0.5), np.zeros(RATE)))
    assert e.db(0.0, 1.0) == pytest.approx(20 * math.log10(0.25 / math.sqrt(2)), abs=0.1)


def _bursts(*spans: tuple[float, float], total: float, amp: float = 0.3):
    """Silence of `total` s with a 440 Hz sine burst over each (start, end) span."""
    sig = np.zeros(round(total * RATE))
    for a, b in spans:
        n = round((b - a) * RATE)
        sig[round(a * RATE) : round(a * RATE) + n] = amp * np.sin(2 * np.pi * 440 * np.arange(n) / RATE)
    return sig


def test_onsets_finds_a_burst_after_enough_silence(tmp_path):
    e = VocalEnergy(wav(tmp_path / "v.wav", _bursts((0.0, 0.5), (0.8, 1.3), total=2.0)))
    found = e.onsets(-35.0, 0.15, 0.05)
    assert len(found) == 1  # the opening burst has no quiet before it
    assert found[0] == pytest.approx(0.8, abs=0.01)


def test_onsets_ignores_a_burst_after_too_short_a_silence(tmp_path):
    e = VocalEnergy(wav(tmp_path / "v.wav", _bursts((0.2, 0.5), (0.6, 1.0), total=2.0)))
    found = e.onsets(-35.0, 0.15, 0.05)
    assert found == [pytest.approx(0.2, abs=0.01)]  # only the burst after 0.2 s of silence; the 0.1 s gap is not enough


def test_onsets_returns_seconds_in_order(tmp_path):
    e = VocalEnergy(wav(tmp_path / "v.wav", _bursts((0.5, 0.9), (1.5, 1.9), (2.6, 3.0), total=3.5)))
    found = e.onsets(-35.0, 0.15, 0.05)
    assert found == [pytest.approx(t, abs=0.01) for t in (0.5, 1.5, 2.6)]


def test_onsets_none_in_silence(tmp_path):
    e = VocalEnergy(wav(tmp_path / "v.wav", np.zeros(RATE)))
    assert e.onsets(-35.0, 0.15, 0.05) == []


def test_real_vocal_energy_is_callable_and_an_onset_source(tmp_path):
    from audio_tool.transcribe.pipeline import OnsetSource

    e = VocalEnergy(wav(tmp_path / "v.wav", _bursts((0.5, 0.9), total=1.5)))
    assert e(0.4, 1.0) == e.db(0.4, 1.0)  # apply_guard and the split call the object itself
    assert isinstance(e, OnsetSource)
