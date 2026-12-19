"""The per-song report: every caption audio-tool is unsure of, for a reader of English only."""

from collections.abc import Callable
from pathlib import Path

from audio_tool.common.models import Caption, Flag, FlagReason, Lang, TrackKind
from audio_tool.common.srt import format_timestamp

_CHECK_REASONS = {
    FlagReason.CHECK_MISMATCH,
    FlagReason.CHECK_FAILED,
    FlagReason.PERSPECTIVE_FLIP,
    FlagReason.STIFF_ENGLISH,
}
_WHOLE_FILE_REASONS = {FlagReason.PUBLISHED_IGNORED}  # about no caption, so shown without a time or text


def _flat(text: str) -> str:
    return " ".join(text.split())


def _text_for(captions: list[Caption] | None, flag: Flag) -> str | None:
    """The text of the flagged caption. Several captions can start at the same time, so the time
    is only used for a flag that names no caption."""
    captions = captions or []
    if flag.caption is not None:
        return _flat(captions[flag.caption].text) if flag.caption < len(captions) else None
    for cap in captions:
        if cap.start == flag.time:
            return _flat(cap.text)
    return None


def write_report(
    path: Path,
    *,
    tool: str,
    media_name: str,
    lang: Lang,
    sources: dict[TrackKind, str],
    models: dict[str, str],
    flags: list[Flag],
    captions_by_track: dict[TrackKind, list[Caption]],
    warnings: list[str],
    time_label: Callable[[float], str] = format_timestamp,
    time_note: str | None = None,
) -> None:
    lines = [
        f"audio-tool {tool} report: {media_name}",
        f"Language: {lang}",
        "Sources: " + ", ".join(f"{k.value}={sources[k]}" for k in TrackKind if k in sources),
        "Models: " + ", ".join(f"{k}={v}" for k, v in models.items()),
        f"Flags: {len(flags)}",
        "",
    ]
    if time_note:
        lines.insert(1, time_note)
    if warnings:
        lines.append("Warnings:")
        lines += [f"  - {_flat(w)}" for w in warnings]
        lines.append("")
    if not flags:
        lines.append("No flags.")
    for n, flag in enumerate(sorted(flags, key=lambda f: (f.reason not in _WHOLE_FILE_REASONS, f.time))):
        if n:
            lines.append("")
        whole_file = flag.reason in _WHOLE_FILE_REASONS
        place = "whole file" if whole_file else time_label(flag.time)
        lines.append(f"{place}  [{flag.track.value}]  {flag.reason.value}")
        if flag.detail:
            lines.append(f"    detail: {_flat(flag.detail)}")
        if whole_file:
            continue
        native = _text_for(captions_by_track.get(TrackKind.NATIVE), flag)
        lines.append(f"    native: {native if native is not None else _flat(flag.text)}")
        if flag.track == TrackKind.EN or flag.reason in _CHECK_REASONS:
            english = _text_for(captions_by_track.get(TrackKind.EN), flag)
            if english is not None:
                lines.append(f"    en: {english}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
