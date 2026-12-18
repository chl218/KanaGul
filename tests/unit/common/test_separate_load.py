import subprocess
import sys
from contextlib import suppress

import numpy as np
import pytest
import torch

from audio_tool.common.separate import HTDEMUCS_FT_VOCALS, VocalSeparator, blocks, load_demucs_safely
from tones import RATE, sine, wav


def test_import_is_cheap():
    code = (
        "import sys, audio_tool.common.separate; "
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


def _tiny_separator():
    """A VocalSeparator on the CPU around a small randomly initialised HTDemucs (no checkpoint)."""
    import warnings

    from demucs.htdemucs import HTDemucs

    from audio_tool.common.separate import _BLOCK_S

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
    src = wav(tmp_path / "mix.wav", rng.uniform(-0.3, 0.3, RATE), rng.uniform(-0.3, 0.3, RATE))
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

    src = wav(tmp_path / "mix.wav", sine(1.0, 0.3))
    sep = _tiny_separator()
    random.seed(7)
    expected = random.Random(7).random()
    with warnings_off():
        sep.separate(src, tmp_path / "out")
    assert random.random() == expected


def test_separation_progress_rises_to_the_end(tmp_path, monkeypatch):
    """Three blocks; the stand-in model reports its segments the way Demucs does, shift included."""
    import demucs.apply

    def apply_model(model, mix, callback=None, **kw):
        length = mix.shape[-1]
        for offset in range(0, length + RATE // 2, RATE // 2):
            for state in ("start", "end"):
                callback({"segment_offset": offset, "state": state})
        return torch.zeros(1, 4, 2, length)

    monkeypatch.setattr(demucs.apply, "apply_model", apply_model)
    sep = _tiny_separator()
    sep._block_s = 5
    src = wav(tmp_path / "mix.wav", sine(12.5, 0.3))
    seen = []
    sep.separate(src, tmp_path / "out", seen.append)
    assert seen == sorted(seen)
    assert seen[-1] == 12.5
    assert {5.0, 10.0} <= set(seen)  # the end of each block
    assert len(set(seen)) > 10  # and steps inside them
    sep.separate(src, tmp_path / "again")  # nobody listening: still fine


def _load_spy(monkeypatch, tmp_path):
    """Record which model VocalSeparator asks the store for, and which file it loads."""
    from audio_tool.common import model_store, separate

    seen = []
    monkeypatch.setattr(model_store, "ensure_present", lambda name: seen.append(name) or tmp_path)
    monkeypatch.setattr(separate, "load_demucs_safely", lambda path: seen.append(path.name) or torch.nn.Identity())
    return seen


def test_the_default_model_is_htdemucs(monkeypatch, tmp_path):
    seen = _load_spy(monkeypatch, tmp_path)
    VocalSeparator(device="cpu")
    assert seen == ["htdemucs", "955717e8-8726e21a.th"]


def test_the_vocals_model_loads_its_own_checkpoint(monkeypatch, tmp_path):
    seen = _load_spy(monkeypatch, tmp_path)
    VocalSeparator(HTDEMUCS_FT_VOCALS, device="cpu")
    assert seen == ["htdemucs_ft-vocals", "04573f0d-f3cf25b2.th"]
