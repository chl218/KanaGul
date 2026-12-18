"""Vocal separation (Demucs htdemucs) and vocal energy.

torch, demucs, numpy and soundfile are imported lazily, inside the functions that
need them, so importing this module stays cheap and torch-free.

The checkpoint is loaded only from the pinned file in the local model store, with
torch.load(weights_only=True). demucs.pretrained (which downloads) is never used.
"""

import gc
import math
import random
import sys
from pathlib import Path
from typing import Any

from audio_tool.transcribe import gpu, model_store
from audio_tool.transcribe.config import DEMUCS_SEED

HTDEMUCS = "htdemucs"
_CHECKPOINT = next(iter(model_store.MANIFESTS[HTDEMUCS].files))
_VOCALS = "vocals"

# Separation streams the input in blocks so a 1 h+ file never sits in memory whole
# (1 h of 44.1 kHz stereo float32 is ~1.27 GB, and Demucs returns four stems of it).
# Each block is separated with `_CONTEXT_S` of extra audio on both sides, which is
# then discarded, so block seams fall well inside Demucs's own overlapping chunks.
_BLOCK_S = 300
_CONTEXT_S = 10
_READ_S = 60  # VocalEnergy read size
_FRAME_S = 0.01  # VocalEnergy resolution


def blocks(length: int, block: int, context: int) -> list[tuple[int, int, int, int]]:
    """(read_start, read_end, keep_start, keep_end) sample ranges covering [0, length).

    Keep ranges are `block` long (the last may be shorter); each read range adds up
    to `context` samples on either side, clamped to the input.
    """
    out = []
    for keep_start in range(0, length, block):
        keep_end = min(length, keep_start + block)
        out.append((max(0, keep_start - context), min(length, keep_end + context), keep_start, keep_end))
    return out


def _import_torch():
    gpu.ensure_cuda_dlls()
    import torch

    return torch


def _safe_globals() -> list[Any]:
    """Globals the pinned htdemucs checkpoint needs, and nothing else.

    HTDemucs is the model class. Fraction is its `segment` argument; the numpy
    scalar and dtype entries only rebuild the float64 numbers in its saved metrics.
    """
    from fractions import Fraction

    import numpy as np
    from demucs.htdemucs import HTDemucs

    return [
        HTDemucs,
        Fraction,
        np.dtype,
        np.dtypes.Float64DType,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    ]


def load_demucs_safely(path: Path):
    """Rebuild a Demucs model from a checkpoint loaded with weights_only=True."""
    torch = _import_torch()
    from demucs.htdemucs import HTDemucs

    with torch.serialization.safe_globals(_safe_globals()):
        package = torch.load(path, map_location="cpu", weights_only=True)
    klass = package["klass"]
    if klass is not HTDemucs:
        raise ValueError(f"{Path(path).name}: not a Demucs model checkpoint ({klass!r})")
    model = klass(*package["args"], **package["kwargs"])
    model.load_state_dict(package["state"])
    return model.eval()


def _mix_stats(src: Any, block: int) -> tuple[float, float]:
    """Mean and standard deviation of the mono mix, streamed (as Demucs normalizes)."""
    import numpy as np

    n, total, total_sq = 0, 0.0, 0.0
    src.seek(0)
    while True:
        pcm = src.read(block, dtype="float32", always_2d=True)
        if not len(pcm):
            break
        mono = pcm.mean(axis=1, dtype=np.float64)
        n += len(mono)
        total += float(mono.sum())
        total_sq += float(np.square(mono).sum())
    if n == 0:
        return 0.0, 1.0
    mean = total / n
    var = max(0.0, total_sq / n - mean * mean) * n / max(1, n - 1)
    return mean, math.sqrt(var) + 1e-8


class VocalSeparator:
    """Demucs htdemucs from the local model store; keeps only the vocals stem."""

    def __init__(self, device: str = "cuda"):
        folder = model_store.ensure_present(HTDEMUCS)
        self._torch = _import_torch()
        self._device = device
        self._block_s = _BLOCK_S
        self._model = load_demucs_safely(folder / _CHECKPOINT).to(device)

    def _loaded(self):
        if self._model is None:
            raise RuntimeError("VocalSeparator is closed")
        return self._model

    def separate(self, wav44: Path, out_dir: Path) -> Path:
        """Write `out_dir/vocals.wav` (44.1 kHz stereo float) for a 44.1 kHz WAV."""
        import soundfile as sf

        model = self._loaded()
        rate = model.samplerate
        stem = model.sources.index(_VOCALS)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / "vocals.wav"
        with sf.SoundFile(str(wav44)) as src:
            if src.samplerate != rate:
                raise ValueError(f"{wav44.name}: expected {rate} Hz audio, got {src.samplerate} Hz")
            if src.channels not in (1, 2):
                raise ValueError(f"{wav44.name}: expected mono or stereo, got {src.channels} channels")
            mean, std = _mix_stats(src, _READ_S * rate)
            # Demucs draws its random time shift from Python's global RNG. Seeding it makes a
            # re-run give the same vocals (and so the same captions); the caller's RNG state is
            # put back afterwards.
            rng_state = random.getstate()
            random.seed(DEMUCS_SEED)
            try:
                self._write_vocals(src, dst, model, stem, mean, std)
            finally:
                random.setstate(rng_state)
        return dst

    def _write_vocals(self, src: Any, dst: Path, model: Any, stem: int, mean: float, std: float) -> None:
        import numpy as np
        import soundfile as sf
        from demucs.apply import apply_model

        torch = self._torch
        rate = model.samplerate
        with sf.SoundFile(str(dst), "w", samplerate=rate, channels=2, subtype="FLOAT") as out:
            for read_start, read_end, keep_start, keep_end in blocks(
                src.frames, self._block_s * rate, _CONTEXT_S * rate
            ):
                src.seek(read_start)
                pcm = src.read(read_end - read_start, dtype="float32", always_2d=True)
                if pcm.shape[1] == 1:
                    pcm = np.repeat(pcm, 2, axis=1)
                mix = (torch.from_numpy(np.ascontiguousarray(pcm.T)) - mean) / std
                with torch.inference_mode():
                    # mix stays on the CPU; apply_model moves one ~8 s chunk at a time
                    # to the device, so VRAM use does not grow with the input length.
                    sources = apply_model(model, mix[None], device=self._device, split=True, progress=False)
                vocals = sources[0, stem] * std + mean
                del sources
                keep = vocals[:, keep_start - read_start : keep_end - read_start]
                out.write(np.ascontiguousarray(keep.T.numpy()))

    def close(self) -> None:
        """Release the model and its VRAM. Safe to call more than once."""
        self._model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            # torch keeps a cuBLAS workspace (~9 MB here) per stream after the first
            # matmul; drop it too so the caching allocator can return everything.
            clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear_cublas is not None:
                clear_cublas()
            torch.cuda.empty_cache()

    def __enter__(self) -> "VocalSeparator":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class VocalEnergy:
    """RMS level (dBFS) of any span of a vocals WAV.

    The file is read once, in blocks, as float32 mono (channel mean), and reduced
    to cumulative per-10 ms sums of squares, so db() is O(1) and memory stays small
    even for 1 h+ files. Spans are rounded outward to 10 ms frames and clamped to
    the file; an empty span, or one wholly outside the file, is -inf.
    """

    def __init__(self, vocals_wav: Path):
        import numpy as np
        import soundfile as sf

        sums: list[Any] = []
        counts: list[Any] = []
        with sf.SoundFile(str(vocals_wav)) as f:
            frame = max(1, round(f.samplerate * _FRAME_S))
            self._frame_s = frame / f.samplerate
            read = frame * max(1, round(_READ_S / self._frame_s))
            while True:
                pcm = f.read(read, dtype="float32", always_2d=True)
                if not len(pcm):
                    break
                mono = pcm.mean(axis=1)
                full = len(mono) // frame * frame
                sq = np.square(mono, dtype=np.float64)
                sums.append(sq[:full].reshape(-1, frame).sum(axis=1))
                counts.append(np.full(full // frame, frame, dtype=np.int64))
                if full < len(mono):  # only the last read can end in a partial frame
                    sums.append(np.array([sq[full:].sum()]))
                    counts.append(np.array([len(mono) - full], dtype=np.int64))
        zero = [np.zeros(1)]
        self._cum_sq = np.cumsum(np.concatenate(zero + sums))
        self._cum_n = np.cumsum(np.concatenate([np.zeros(1, dtype=np.int64)] + counts))
        self._frames = len(self._cum_sq) - 1

    def db(self, start: float, end: float) -> float:
        if not end > start:
            return float("-inf")
        i0 = max(0, math.floor(start / self._frame_s))
        i1 = min(self._frames, math.ceil(end / self._frame_s))
        if i1 <= i0:
            return float("-inf")
        sq = float(self._cum_sq[i1] - self._cum_sq[i0])
        if sq <= 0.0:
            return float("-inf")
        return 10.0 * math.log10(sq / int(self._cum_n[i1] - self._cum_n[i0]))

    def __call__(self, start: float, end: float) -> float:
        return self.db(start, end)

    def onsets(self, threshold_db: float, quiet_s: float, window_s: float) -> list[float]:
        """Times (s) where the voice comes back in after a quiet stretch.

        The short-window level (`window_s`, sampled every frame) is compared with
        `threshold_db`. An onset is a frame where it crosses up through the
        threshold after staying below it for at least `quiet_s`. The time is then
        moved to the first single frame at or above the threshold, because the
        forward-looking window crosses a few frames before the voice itself starts.
        """
        import numpy as np

        n = self._frames
        if n == 0:
            return []
        k = max(1, round(window_s / self._frame_s))
        i = np.arange(n)
        j = np.minimum(n, i + k)
        with np.errstate(divide="ignore", invalid="ignore"):
            win = self._level(self._cum_sq[j] - self._cum_sq[i], self._cum_n[j] - self._cum_n[i])
            frame = self._level(self._cum_sq[i + 1] - self._cum_sq[i], self._cum_n[i + 1] - self._cum_n[i])
        above = win >= threshold_db
        hot = frame >= threshold_db
        # next_hot[t] = first frame >= t that is itself at or above the threshold
        next_hot = np.where(hot, i, n)
        next_hot = np.minimum.accumulate(next_hot[::-1])[::-1]
        quiet = max(1, round(quiet_s / self._frame_s))
        run = np.cumsum(~above)  # run[t] = quiet frames in [0, t]
        out: list[float] = []
        for t in np.nonzero(above[1:] & ~above[:-1])[0] + 1:
            if t >= quiet and run[t - 1] - (run[t - quiet - 1] if t > quiet else 0) == quiet:
                out.append(float(next_hot[t]) * self._frame_s)
        return out

    @staticmethod
    def _level(sq, count):
        import numpy as np

        return np.where(sq > 0, 10.0 * np.log10(np.where(sq > 0, sq, 1.0) / np.maximum(count, 1)), -200.0)
