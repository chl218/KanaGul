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
        with finished_file(target) as part:
            _, warning = audio.extract_checked(media, part, None, None, lambda done, total: ui.progress(media, done, total))
        return warning

    return run_batch(inputs, out=out, overwrite=overwrite, names=lambda m: [f"{m.stem}.audio.wav"], work=save, ui=ui)
