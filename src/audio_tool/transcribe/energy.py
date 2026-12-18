"""How loud the voice is over time. numpy and soundfile are imported only when used."""

import math
from pathlib import Path
from typing import Any

_READ_S = 60  # read size
_FRAME_S = 0.01  # resolution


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
