"""Saves the first audio track of each video as `<stem>.audio.wav`."""

from __future__ import annotations

from pathlib import Path

from audio_tool.common import audio
from audio_tool.common.batch import finished_file, run_batch
from audio_tool.common.progress import SavedResult, UiLike


def run(inputs: list[Path], *, out: Path | None, overwrite: bool, ui: UiLike) -> list[SavedResult]:
    def save(media: Path, targets: list[Path]) -> str:
        [target] = targets
        ui.stage(media, "audio")
        total = audio.duration_if_known(media)  # recordings often do not say; then the bar only moves

        def report(seconds: float) -> None:
            if total is not None:
                ui.progress(media, min(seconds, total), total)

        with finished_file(target) as part:
            audio.extract_audio(media, part, None, None, report)
        if total is not None:
            report(total)
        return ""

    return run_batch(inputs, out=out, overwrite=overwrite, names=lambda m: [f"{m.stem}.audio.wav"], work=save, ui=ui)
