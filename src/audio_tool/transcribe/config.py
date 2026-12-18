"""Constants of the transcribe tool."""

import os
from pathlib import Path

MAX_CHARS_CJK = 16
MAX_LINES_NATIVE = 2
MAX_EARLY_S = 0.1  # a caption may start at most this much early, never late
MIN_GAP_S = 0.084  # between one caption's end and the next start (2 frames at 24 fps)
# Caption length caps when captions are built. The written cue adds LEAD_S and LINGER_S on
# purpose, so an SRT cue can reach the cap + 0.55 s (spec, Timing rules).
MAX_CAPTION_SPEECH_S = 6.0

DEFAULT_TIMELINE_START = "01:00:00"  # a Resolve timeline's default start
DEFAULT_WHISPER = "large-v3"

SILENCE_DB = -45.0
DEMUCS_SEED = 0  # Demucs's random time shift is seeded, so a re-run separates (and captions) the same

# Song mode splits a caption where the vocals stem goes quiet and the voice comes
# back in (2026-12-17 diagnosis).
SPLIT_ONSET_DB = -35.0  # the voice "comes in" when the short-window level crosses up through this
SPLIT_QUIET_S = 0.15  # the level must have stayed below SPLIT_ONSET_DB this long just before
SPLIT_WINDOW_S = 0.05  # window of the short-window level, sampled every 10 ms frame
SPLIT_MIN_HEAD_S = 0.6  # only split at an onset more than this after the caption's start
SPLIT_MIN_TAIL_S = 0.4  # only split at an onset more than this before the caption's end
LOW_CONF_LOGPROB = -1.0  # speech: a Whisper segment below this avg_logprob is flagged in the report
# Songs decode without previous-text conditioning, which keeps avg_logprob near -0.2 on good
# vocals. Measured 2026-12-17 on the 4 samples (song mode): good windows sat at -0.08..-0.36;
# every window below -0.75 had a local CER of 0.5 or more (5 of 152 segments); -1.0 flagged none.
LOW_CONF_LOGPROB_MUSIC = -0.75
LOW_ALIGN_CONF = 0.5


def models_dir() -> Path:
    """Model cache folder: $AUDIO_TOOL_HOME/models, else ~/.cache/audio-tool/models."""
    home = os.environ.get("AUDIO_TOOL_HOME")
    if home:
        return Path(home) / "models"
    return Path.home() / ".cache" / "audio-tool" / "models"
