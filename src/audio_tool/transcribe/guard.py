"""Hallucination guard and lrc-over-silence flags, driven by vocal energy.

Pure: `energy(start, end)` is any callable returning the vocal level of a span in
dBFS (a energy.VocalEnergy object, which is callable, in the pipeline; a stub in tests).
"""

from collections.abc import Callable

from audio_tool.transcribe.config import SILENCE_DB
from audio_tool.common.models import Caption, Flag, FlagReason, TrackKind

Energy = Callable[[float, float], float]

_MIN_RUN = 3
_QUIET_RUN_DB = SILENCE_DB + 10


def _quiet_runs(captions: list[Caption], levels: list[float]) -> set[int]:
    """Indices in runs of >= _MIN_RUN identical consecutive captions, all below _QUIET_RUN_DB."""
    out: set[int] = set()
    i = 0
    while i < len(captions):
        key = captions[i].text.strip()
        j = i + 1
        while j < len(captions) and captions[j].text.strip() == key:
            j += 1
        if j - i >= _MIN_RUN and all(levels[k] < _QUIET_RUN_DB for k in range(i, j)):
            out.update(range(i, j))
        i = j
    return out


def apply_guard(captions: list[Caption], energy: Energy) -> tuple[list[Caption], list[Flag]]:
    """Drop transcribed captions that are likely Whisper hallucinations.

    A caption is dropped if its vocal energy is below SILENCE_DB, or if it belongs
    to a run of three or more identical consecutive captions that are all below
    SILENCE_DB + 10. Each dropped caption gets a HALLUCINATION_DROPPED flag. The
    input list is not modified; `energy` is called once per caption.
    """
    levels = [energy(c.start, c.end) for c in captions]
    repeated = _quiet_runs(captions, levels)
    kept: list[Caption] = []
    flags: list[Flag] = []
    for i, (cap, level) in enumerate(zip(captions, levels)):
        if level < SILENCE_DB:
            detail = f"vocal energy {level:.1f} dBFS"
        elif i in repeated:
            detail = f"repeated at low vocal energy ({level:.1f} dBFS)"
        else:
            kept.append(cap)
            continue
        flags.append(Flag(cap.start, TrackKind.NATIVE, FlagReason.HALLUCINATION_DROPPED, cap.text, detail))
    return kept, flags


def lrc_silence_flags(captions: list[Caption], energy: Energy) -> list[Flag]:
    """LRC_OVER_SILENCE flags for lyric captions whose vocal energy is below SILENCE_DB.

    Lyrics come from the user, so nothing is dropped; the captions are untouched.
    """
    flags = []
    for i, cap in enumerate(captions):
        level = energy(cap.start, cap.end)
        if level < SILENCE_DB:
            flags.append(
                Flag(
                    cap.start, TrackKind.NATIVE, FlagReason.LRC_OVER_SILENCE, cap.text,
                    f"vocal energy {level:.1f} dBFS", caption=i,
                )  # fmt: skip
            )
    return flags
