import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "BIGBANG.-.Blue.mp3"
MB = 1024**2


def _ffmpeg(dst: Path, *inp: str) -> Path:
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        *inp, "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    subprocess.run(args, check=True, capture_output=True)
    return dst


def _duration(wav: Path) -> float:
    import soundfile as sf

    info = sf.info(str(wav))
    assert info.samplerate == 44100 and info.channels == 2
    return info.frames / info.samplerate


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not SAMPLE.is_file():
        pytest.skip(f"sample not found: {SAMPLE} (samples/ is gitignored; add it to run this test)")
    return _ffmpeg(tmp_path_factory.mktemp("clip") / "mix44.wav", "-t", "30", "-i", str(SAMPLE))


def test_load_real_checkpoint_weights_only():
    import warnings

    from audio_tool.common import model_store
    from audio_tool.common.separate import HTDEMUCS, load_demucs_safely

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = load_demucs_safely(model_store.ensure_present(HTDEMUCS) / "955717e8-8726e21a.th")
    assert model.sources == ["drums", "bass", "other", "vocals"] and model.samplerate == 44100


def test_separate_vocals_and_free_vram(clip, tmp_path):
    import torch

    from audio_tool.common.separate import VocalSeparator
    from audio_tool.transcribe.energy import VocalEnergy

    torch.cuda.init()
    torch.cuda.synchronize()
    free_before, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()

    sep = VocalSeparator()
    t0 = time.perf_counter()
    vocals = sep.separate(clip, tmp_path / "sep")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()

    # Same 30 s again in 10 s blocks: seams must not change the length.
    sep._block_s = 10
    blocked = sep.separate(clip, tmp_path / "blocked")

    silent = _ffmpeg(tmp_path / "silent44.wav", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "5")
    silent_vocals = sep.separate(silent, tmp_path / "silent")
    sep.close()
    sep.close()  # idempotent
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info()

    print(
        f"\nVRAM free before {free_before / MB:.0f} MB, after close {free_after / MB:.0f} MB"
        f" (total {total / MB:.0f} MB); peak allocated {peak / MB:.0f} MB;"
        f" separation of 30 s took {elapsed:.2f} s"
    )
    assert vocals == tmp_path / "sep" / "vocals.wav"
    assert _duration(vocals) == pytest.approx(30.0, abs=0.1)
    assert _duration(blocked) == pytest.approx(_duration(vocals), abs=1e-6)
    assert _duration(silent_vocals) == pytest.approx(5.0, abs=0.1)
    assert torch.cuda.memory_allocated() == 0 and torch.cuda.memory_reserved() == 0
    # Lazily loaded CUDA kernels (cuDNN, cuFFT) stay resident; the ~170 MB model must not.
    assert free_after >= free_before - 128 * MB

    voiced = VocalEnergy(vocals).db(10.0, 30.0)
    quiet = VocalEnergy(silent_vocals).db(0.0, 5.0)
    blocked_db = VocalEnergy(blocked).db(10.0, 30.0)
    print(f"vocals {voiced:.1f} dBFS, blocked {blocked_db:.1f} dBFS, silent clip {quiet} dBFS")
    assert voiced > quiet
    assert voiced > -45.0
    assert blocked_db == pytest.approx(voiced, abs=1.0)


def test_separator_rejects_wrong_rate(tmp_path):
    from audio_tool.common.separate import VocalSeparator

    wav = tmp_path / "16k.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
         "-t", "1", str(wav)],
        check=True, capture_output=True,
    )  # fmt: skip
    with VocalSeparator() as sep:
        with pytest.raises(ValueError, match="44100 Hz"):
            sep.separate(wav, tmp_path / "out")
