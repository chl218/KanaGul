"""Splits songs into `<stem>.vocals.wav` and `<stem>.music.wav`.

Stages for one song: audio (44.1 kHz stereo into a temporary folder), separate, save. The model
comes in through `separator`, so tests use a stand-in and another model can take its place.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol

from audio_tool.common import audio
from audio_tool.common.batch import finished_file, run_batch
from audio_tool.common.progress import SavedResult, UiLike
from audio_tool.decompose_song.stems import save_stems

_RATE = 44100  # what the model works at
_VOCALS, _MUSIC = ".vocals.wav", ".music.wav"


class Separator(Protocol):
    def separate(
        self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None
    ) -> Path: ...
    def close(self) -> None: ...


def _extract(media: Path, dst: Path, ui: UiLike) -> float:
    """Decode `media` to `dst` and return its length in seconds."""
    import soundfile as sf

    known = audio.duration_if_known(media)

    def report(seconds: float) -> None:
        if known is not None:
            ui.progress(media, min(seconds, known), known)

    audio.extract_audio(media, dst, _RATE, 2, report)
    length = sf.info(str(dst)).frames / _RATE
    if not length:
        raise audio.MediaError(f"{media.name}: the audio is empty")
    ui.progress(media, length, length)
    return length


def _turned_down(gain: float) -> str:
    if gain >= 1.0:
        return ""
    db = -20 * math.log10(gain)
    amount = f"{db:.1f} dB" if db >= 0.05 else "less than 0.1 dB"
    return f"turned down {amount} to avoid clipping"


def run(
    inputs: list[Path], *, out: Path | None, overwrite: bool, separator: Callable[[], Separator], ui: UiLike
) -> list[SavedResult]:
    engine: list[Separator] = []  # made when the first song needs it, then kept

    def split(media: Path, targets: list[Path]) -> str:
        with tempfile.TemporaryDirectory(prefix="audio-tool-", ignore_cleanup_errors=True) as tmp:
            mix = Path(tmp) / "mix.wav"
            ui.stage(media, "audio")
            length = _extract(media, mix, ui)

            def report(seconds: float) -> None:
                ui.progress(media, min(seconds, length), length)

            ui.stage(media, "separate")
            if not engine:
                engine.append(separator())
            vocals = engine[0].separate(mix, Path(tmp) / "separated", report)

            ui.stage(media, "save")
            with ExitStack() as files:
                parts = {t.name.removeprefix(media.stem): files.enter_context(finished_file(t)) for t in targets}
                gain = save_stems(
                    mix, vocals, vocals_to=parts.get(_VOCALS), music_to=parts.get(_MUSIC), on_progress=report
                )
        return _turned_down(gain)

    try:
        return run_batch(
            inputs,
            out=out,
            overwrite=overwrite,
            names=lambda m: [m.stem + _VOCALS, m.stem + _MUSIC],
            work=split,
            ui=ui,
        )
    finally:
        for e in engine:
            e.close()
