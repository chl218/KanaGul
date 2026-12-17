"""The per-song report: every caption kanagul is unsure of, for a reader of English only."""

from pathlib import Path

from kanagul.models import Caption, Flag, FlagReason, Lang, TrackKind
from kanagul.srt import format_timestamp

_CHECK_REASONS = {FlagReason.CHECK_MISMATCH, FlagReason.CHECK_FAILED}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _text_at(captions: list[Caption] | None, start: float) -> str | None:
    for cap in captions or []:
        if cap.start == start:
            return _flat(cap.text)
    return None


def write_report(
    path: Path,
    *,
    media_name: str,
    lang: Lang,
    sources: dict[TrackKind, str],
    models: dict[str, str],
    flags: list[Flag],
    captions_by_track: dict[TrackKind, list[Caption]],
    warnings: list[str],
    reference: str | None = None,
    srt_offset: str | None = None,
) -> None:
    lines = [
        f"kanagul report: {media_name}",
        f"Language: {lang}",
        "Sources: " + ", ".join(f"{k.value}={sources[k]}" for k in TrackKind if k in sources),
        "Models: " + ", ".join(f"{k}={v}" for k, v in models.items()),
        f"Flags: {len(flags)}",
    ]
    if reference:
        lines.insert(4, f"translation reference: {reference}")
    if srt_offset:
        lines.insert(1, f"Times below are relative to the audio; the SRTs are offset by {srt_offset} for the Resolve timeline.")
    lines.append("")
    if warnings:
        lines.append("Warnings:")
        lines += [f"  - {_flat(w)}" for w in warnings]
        lines.append("")
    if not flags:
        lines.append("No flags.")
    for n, flag in enumerate(sorted(flags, key=lambda f: f.time)):
        if n:
            lines.append("")
        lines.append(f"{format_timestamp(flag.time)}  [{flag.track.value}]  {flag.reason.value}")
        if flag.detail:
            lines.append(f"    detail: {_flat(flag.detail)}")
        native = _text_at(captions_by_track.get(TrackKind.NATIVE), flag.time)
        lines.append(f"    native: {native if native is not None else _flat(flag.text)}")
        if flag.track == TrackKind.EN or flag.reason in _CHECK_REASONS:
            english = _text_at(captions_by_track.get(TrackKind.EN), flag.time)
            if english is not None:
                lines.append(f"    en: {english}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
