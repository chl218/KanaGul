"""Reading and writing .lrc lyric files."""

import math
import re
from dataclasses import dataclass, field

from audio_tool.common.config import LRC_BREAK_MERGE_S, MAX_CAPTION_MUSIC_S, MIN_CAPTION_S
from audio_tool.common.models import Flag, FlagReason, TrackKind
from audio_tool.common.scripts import is_latin_only

_TS = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LEADING_TS = re.compile(r"^(?:\[(?:\d{1,3}):(?:\d{2})(?:[.:](?:\d{1,3}))?\])+")
_META = re.compile(r"^\[([a-z]+):\s*([^\]]*)\]$", re.IGNORECASE)
_META_TAGS = {"ar", "ti", "al", "au", "by", "length", "offset", "re", "ve", "id", "la", "lr"}
_WORD_TAG = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")


@dataclass
class LrcLine:
    start: float
    end: float
    text: str
    roman: str | None = None
    translation: str | None = None


@dataclass
class LrcResult:
    lines: list[LrcLine]
    flags: list[Flag] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _seconds(m: re.Match[str]) -> float:
    frac = m.group(3)
    return int(m.group(1)) * 60 + int(m.group(2)) + (int(frac) / 10 ** len(frac) if frac else 0.0)


def _group_to_line(start: float, texts: list[str], warnings: list[str]) -> LrcLine:
    if all(is_latin_only(t) for t in texts):
        if len(texts) > 1:
            warnings.append(f"{start:.2f}s: ignored {len(texts) - 1} extra line(s) in a Latin-only group")
        return LrcLine(start, start, texts[0])
    idx = next(i for i, t in enumerate(texts) if not is_latin_only(t))
    lyric = texts[idx]
    others = texts[:idx] + texts[idx + 1:]
    if len(others) > 2:
        warnings.append(f"{start:.2f}s: ignored {len(others) - 2} extra line(s) sharing a timestamp")
        others = others[:2]
    if len(others) == 1:
        return LrcLine(start, start, lyric, translation=others[0])
    if len(others) == 2:
        return LrcLine(start, start, lyric, roman=others[0], translation=others[1])
    return LrcLine(start, start, lyric)


def _stamp(seconds: float) -> str:
    hundredths = math.floor(seconds * 100 + 0.5)
    return f"[{hundredths // 6000:02d}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}]"


def render_lrc(lines: list[LrcLine]) -> str:
    """LRC text with one line per lyric. Where a line ends before the next begins, an empty timed line marks the break."""
    out = []
    for i, line in enumerate(lines):
        out.append(f"{_stamp(line.start)}{line.text}")
        if i + 1 < len(lines) and _stamp(line.end) < _stamp(lines[i + 1].start):
            out.append(_stamp(line.end))
    return "\n".join(out) + "\n"


def parse_lrc(text: str, audio_duration: float | None) -> LrcResult:
    warnings: list[str] = []
    offset = 0.0
    entries: list[tuple[float, str]] = []  # (time, text); empty text is a break
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        meta = _META.match(line)
        if meta and meta.group(1).lower() in _META_TAGS:
            if meta.group(1).lower() == "offset":
                try:
                    offset = int(meta.group(2).strip()) / 1000.0
                except ValueError:
                    warnings.append(f"bad offset tag: {line}")
            continue
        lead = _LEADING_TS.match(line)
        if not lead:
            warnings.append(f"skipped malformed line: {line}")
            continue
        body = _WORD_TAG.sub("", line[lead.end():]).strip()
        for m in _TS.finditer(lead.group(0)):
            entries.append((max(0.0, _seconds(m) - offset), body))
    entries.sort(key=lambda e: e[0])  # stable: keeps file order within a timestamp

    groups: dict[float, list[str]] = {}
    for t, body in entries:
        if body:
            groups.setdefault(t, []).append(body)
    # An empty break right next to a lyric start (either side) cannot end that lyric.
    boundaries = sorted(
        {t for t, body in entries
         if body or not any(abs(t - g) <= LRC_BREAK_MERGE_S for g in groups)}
    )

    lines: list[LrcLine] = []
    flags: list[Flag] = []
    for start in sorted(groups):
        line = _group_to_line(start, groups[start], warnings)
        if audio_duration is not None and start >= audio_duration:
            flags.append(Flag(start, TrackKind.NATIVE, FlagReason.LRC_OVER_SILENCE, line.text,
                              "lyric starts after the end of the audio"))
            continue
        end = start + MAX_CAPTION_MUSIC_S
        nxt = next((b for b in boundaries if b > start), None)
        if nxt is not None:
            end = min(end, nxt)
        if audio_duration is not None:
            end = min(end, audio_duration)
        line.end = end
        lines.append(line)
    for i, line in enumerate(lines):
        if line.end - line.start < MIN_CAPTION_S:
            limit = lines[i + 1].start if i + 1 < len(lines) else line.start + MIN_CAPTION_S
            if audio_duration is not None:
                limit = min(limit, audio_duration)
            line.end = max(line.end, min(line.start + MIN_CAPTION_S, limit))
    return LrcResult(lines, flags, warnings)
