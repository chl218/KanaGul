"""Constants more than one tool uses, and where the models live."""

import os
from pathlib import Path

MAX_CHARS_LATIN = 42
MAX_LINES_DERIVED = 3
MIN_CAPTION_S = 1.0
LEAD_S = 0.05  # target lead before the first syllable (1-2 frames)
LINGER_S = 0.5  # out-time past the end of the vocals
MAX_CAPTION_MUSIC_S = 8.0
LRC_BREAK_MERGE_S = 0.5
DEMUCS_SEED = 0  # Demucs's random time shift is seeded, so a re-run separates (and captions) the same


def models_dir() -> Path:
    """Model cache folder: $AUDIO_TOOL_HOME/models, else ~/.cache/audio-tool/models."""
    home = os.environ.get("AUDIO_TOOL_HOME")
    if home:
        return Path(home) / "models"
    return Path.home() / ".cache" / "audio-tool" / "models"
