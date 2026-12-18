"""What a tool checks before it starts: ffmpeg and the model files."""

from __future__ import annotations

import shutil
from collections.abc import Callable

from audio_tool.common import model_store

SETUP_HINT = "run 'audio-tool setup'"


def model_present(name: str) -> bool:
    """Cheap preflight: every file of the model exists. The SHA-256 check happens once,
    in the engine constructor (model_store.ensure_present), not here."""
    folder = model_store.model_path(name)
    return all((folder / rel).is_file() for rel in model_store.MANIFESTS[name].files)


def ffmpeg_problem() -> str | None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        return f"{' and '.join(missing)} not found on PATH. Install ffmpeg (e.g. 'winget install Gyan.FFmpeg') and reopen the terminal."
    return None


def hinted[T](factory: Callable[[], T], failures: list[Exception]) -> Callable[[], T]:
    """Wrap an engine constructor (which hashes the model once).

    A missing or corrupt model is remembered: later files re-raise the same error
    without hashing 3 GB again, and `failures` lets run() exit 2. The message
    always tells the user to run `audio-tool setup`.
    """
    remembered: list[Exception] = []

    def build() -> T:
        if remembered:
            raise remembered[0]
        try:
            return factory()
        except (model_store.ModelMissing, model_store.ModelCorrupt) as e:
            message = str(e)
            if "audio-tool setup" not in message:
                message = f"{message}. Repair the model files: {SETUP_HINT}"
            error = type(e)(message)
            remembered.append(error)
            failures.append(error)
            raise error from e

    return build
