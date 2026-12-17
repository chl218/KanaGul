"""Whisper transcriber: language detection, transcription and lyrics alignment.

One faster-whisper model (wrapped by stable-ts) does all three. stable_whisper,
faster_whisper and torch are imported lazily, inside Transcriber, so importing
this module stays cheap and the pure helpers below are testable without a GPU.
"""

import contextlib
import gc
import io
import os
import sys
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kanagul import gpu, model_store
from kanagul.config import LOW_ALIGN_CONF, LOW_CONF_LOGPROB, MAX_CAPTION_MUSIC_S
from kanagul.models import LANGS, Lang, Word

WHISPER_MODEL = "whisper-large-v3"
_SAMPLE_RATE = 16000
_DETECT_SECONDS = 30


@dataclass
class Transcript:
    lang: Lang
    words: list[Word]
    low_conf: list[tuple[float, float, str]]


@dataclass
class AlignedLine:
    start: float
    end: float
    confidence: float


# ---------------------------------------------------------------- pure helpers


def pick_language(probs: dict[str, float]) -> Lang:
    """The most probable language among LANGS only; ValueError if none is present."""
    candidates = [(probs[lang], lang) for lang in LANGS if lang in probs]
    if not candidates:
        raise ValueError("no supported language among the detection results")
    return max(candidates, key=lambda c: c[0])[1]


def _spread(lo: float, hi: float, count: int) -> list[tuple[float, float]]:
    hi = max(lo, hi)
    step = (hi - lo) / count
    return [(lo + i * step, lo + (i + 1) * step) for i in range(count)]


def fill_unplaced(
    aligned: list[AlignedLine | None], duration: float
) -> tuple[list[AlignedLine], list[int]]:
    """Give every None line a best-guess time from its neighbours.

    A run of None lines is spread evenly between the previous line's end and the
    next line's start. A leading run starts at 0.0. A trailing run gets up to
    MAX_CAPTION_MUSIC_S per line after the previous end, but never past `duration`.
    Guessed lines have confidence 0.0. Returns the lines and the guessed indices.
    """
    out: list[AlignedLine | None] = list(aligned)
    guessed: list[int] = []
    i = 0
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < len(out) and out[j] is None:
            j += 1
        count = j - i
        prev = out[i - 1] if i > 0 else None
        lo = prev.end if prev is not None else 0.0
        if j < len(out):
            hi = out[j].start
        else:
            hi = min(lo + MAX_CAPTION_MUSIC_S * count, duration)
        for k, (start, end) in enumerate(_spread(lo, hi, count)):
            out[i + k] = AlignedLine(start, end, 0.0)
            guessed.append(i + k)
        i = j
    return out, guessed  # type: ignore[return-value]


def _mean_prob(words: Sequence[Any]) -> float:
    probs = [w.probability if w.probability is not None else 0.0 for w in words]
    return sum(probs) / len(probs)


def lines_from_segments(segments: Sequence[Any], n_lines: int) -> list[AlignedLine | None]:
    """Map aligned segments to lyric lines in order.

    A line with no words, or with mean word probability below LOW_ALIGN_CONF,
    becomes None. Lines without a segment become None; extra segments are ignored.
    """
    out: list[AlignedLine | None] = []
    for i in range(n_lines):
        seg = segments[i] if i < len(segments) else None
        words = getattr(seg, "words", None) if seg is not None else None
        if not words:
            out.append(None)
            continue
        conf = _mean_prob(words)
        out.append(None if conf < LOW_ALIGN_CONF else AlignedLine(seg.start, seg.end, conf))
    return out


def words_from_segments(segments: Sequence[Any]) -> list[Word]:
    """Flatten segment words into Word objects, dropping blank words."""
    out = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            text = w.word.strip()
            if text:
                prob = w.probability if w.probability is not None else 0.0
                out.append(Word(w.start, w.end, text, prob))
    return out


def low_conf_spans(segments: Sequence[Any]) -> list[tuple[float, float, str]]:
    """(start, end, text) of each segment whose avg_logprob is below LOW_CONF_LOGPROB."""
    return [
        (s.start, s.end, s.text.strip())
        for s in segments
        if s.avg_logprob is not None and s.avg_logprob < LOW_CONF_LOGPROB
    ]


class MonotonicProgress:
    """Forward seconds processed to `callback` as floats that never decrease and
    never exceed `duration`; repeated values are not re-sent."""

    def __init__(self, callback: Callable[[float], None], duration: float):
        self._callback = callback
        self._duration = float(duration)
        self._last: float | None = None

    def __call__(self, seconds: float) -> None:
        value = min(float(seconds), self._duration)
        if self._last is not None and value <= self._last:
            return
        self._last = value
        self._callback(value)

    def finish(self) -> None:
        self(self._duration)


def _read_wav(wav16: Path, seconds: int | None = None) -> Any:
    """A 16 kHz 16-bit PCM WAV (or its first `seconds`) as a mono float32 array.

    Audio is handed to faster-whisper / stable-ts as an array, never a path, so
    their PyAV decoding (incompatible with the locked av) is never used.
    """
    import numpy as np

    with wave.open(str(wav16), "rb") as w:
        if w.getframerate() != _SAMPLE_RATE or w.getsampwidth() != 2:
            raise ValueError(f"{wav16.name}: expected 16 kHz 16-bit PCM WAV")
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes() if seconds is None else seconds * _SAMPLE_RATE)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm


# ------------------------------------------------------------------ the model


def _import_stable_whisper():
    """Import stable_whisper offline, with the CUDA DLL folders registered first."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    gpu.ensure_cuda_dlls()
    import stable_whisper

    return stable_whisper


class Transcriber:
    """faster-whisper large-v3 (via stable-ts) loaded from the local model store."""

    def __init__(self, device: str = "cuda", compute_type: str = "float16"):
        model_dir = model_store.ensure_present(WHISPER_MODEL)
        stable_whisper = _import_stable_whisper()
        self._model = stable_whisper.load_faster_whisper(
            str(model_dir), device=device, compute_type=compute_type
        )

    def _loaded(self):
        if self._model is None:
            raise RuntimeError("Transcriber is closed")
        return self._model

    def detect_language(self, wav16: Path) -> Lang:
        audio = _read_wav(wav16, _DETECT_SECONDS)
        _, _, all_probs = self._loaded().detect_language(audio=audio)
        return pick_language(dict(all_probs))

    def transcribe(
        self, wav16: Path, lang: Lang, vad: bool, on_progress: Callable[[float], None]
    ) -> Transcript:
        model = self._loaded()
        audio = _read_wav(wav16)
        progress = MonotonicProgress(on_progress, len(audio) / _SAMPLE_RATE)
        result = model.transcribe(
            audio,
            language=lang,
            vad=False,  # stable-ts's own VAD fetches Silero over the network; never use it
            vad_filter=vad,  # faster-whisper's bundled Silero VAD (offline)
            regroup=False,  # keep Whisper's segments so avg_logprob stays per segment
            verbose=None,
            progress_callback=lambda seek, _total: progress(seek),
        )
        progress.finish()
        segments = result.segments
        return Transcript(lang, words_from_segments(segments), low_conf_spans(segments))

    def align(self, wav16: Path, lines: list[str], lang: Lang) -> list[AlignedLine | None]:
        model = self._loaded()
        # Blank lines would vanish from the result and shift the in-order mapping.
        keep = [i for i, line in enumerate(lines) if line.strip()]
        out: list[AlignedLine | None] = [None] * len(lines)
        if not keep:
            return out
        text = "\n".join(" ".join(lines[i].split()) for i in keep)
        audio = _read_wav(wav16)
        # stable-ts draws an "Adjustment" tqdm bar here even with verbose=None
        # (it passes verbose=True to suppress_silence); keep it off the terminal.
        with contextlib.redirect_stderr(io.StringIO()):
            result = model.align(audio, text, language=lang, original_split=True, verbose=None)
        if result is None:
            return out
        for i, placed in zip(keep, lines_from_segments(result.segments, len(keep))):
            out[i] = placed
        return out

    def close(self) -> None:
        """Release the model and its VRAM. Safe to call more than once."""
        model, self._model = getattr(self, "_model", None), None
        if model is not None:
            model.model.unload_model()
            del model
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "Transcriber":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
