"""Constants shared by every kanagul module."""

import os
from pathlib import Path

MAX_CHARS_LATIN = 42
MAX_CHARS_CJK = 16
MAX_LINES_NATIVE = 2
MAX_LINES_DERIVED = 3
MIN_CAPTION_S = 1.0
LEAD_S = 0.05  # target lead before the first syllable (1-2 frames)
MAX_EARLY_S = 0.1  # a caption may start at most this much early, never late
LINGER_S = 0.5  # out-time past the end of the vocals
MIN_GAP_S = 0.084  # between one caption's end and the next start (2 frames at 24 fps)
MAX_CAPTION_SPEECH_S = 6.0
MAX_CAPTION_MUSIC_S = 8.0
LRC_BREAK_MERGE_S = 0.5

DEFAULT_TIMELINE_START = "01:00:00"  # a Resolve timeline's default start
TRANSLATE_BATCH = 20
STANZA_GAP_S = 2.0  # a vocal gap this long starts a new stanza
STANZA_MAX = 12
MAX_CPS = 20  # English reading speed limit, characters per second
TRANSLATION_FAILED = "[translation failed]"

DEFAULT_LLM = "qwen3.5:9b"
DEFAULT_CHECK_LLM = "gpt-oss:20b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_WHISPER = "large-v3"
PHASED_MODEL_BYTES = 8 * 1024**3

SILENCE_DB = -45.0
LOW_CONF_LOGPROB = -1.0
LOW_ALIGN_CONF = 0.5


def models_dir() -> Path:
    """Model cache folder: $KANAGUL_HOME/models, else ~/.cache/kanagul/models."""
    home = os.environ.get("KANAGUL_HOME")
    if home:
        return Path(home) / "models"
    return Path.home() / ".cache" / "kanagul" / "models"
