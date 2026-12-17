"""Word -> caption segmentation and line wrapping."""

from typing import Literal

from kanagul.config import (
    MAX_CAPTION_MUSIC_S,
    MAX_CAPTION_SPEECH_S,
    MAX_CHARS_CJK,
    MAX_CHARS_LATIN,
    MAX_LINES_NATIVE,
    MIN_CAPTION_S,
)
from kanagul.models import Caption, Lang, Word

PAUSE_BREAK_S = 0.6
BREAK_PUNCT = ".,!?。、！？，"


def native_limits(lang: Lang) -> tuple[int, int]:
    """(max chars per line, max lines) for a native track."""
    if lang == "en":
        return MAX_CHARS_LATIN, MAX_LINES_NATIVE
    return MAX_CHARS_CJK, MAX_LINES_NATIVE


def wrap_text(text: str, max_chars: int, max_lines: int) -> str:
    """Wrap at spaces when the text has them, else at character count.

    Never truncates: any overflow goes into the last line.
    """
    if len(text) <= max_chars or max_lines <= 1:
        return text
    if " " not in text:
        lines = [text[i : i + max_chars] for i in range(0, (max_lines - 1) * max_chars, max_chars)]
        lines.append(text[(max_lines - 1) * max_chars :])
        return "\n".join(line for line in lines if line)
    words = text.split(" ")
    lines: list[str] = []
    start = 0  # index of the first word on the line being built
    current = ""
    for idx, word in enumerate(words):
        if len(lines) == max_lines - 1:
            break
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            lines.append(current)
            current, start = word, idx
    else:
        lines.append(current)
        return "\n".join(lines)
    lines.append(" ".join(words[start:]))
    return "\n".join(lines)


def _join(words: list[Word], lang: Lang) -> str:
    parts = [w.text.strip() for w in words if w.text.strip()]
    return " ".join(parts) if lang in ("en", "ko") else "".join(parts)


def _fits(text: str, max_chars: int, max_lines: int) -> bool:
    """True if the wrapped layout stays within both the line and line-count limits."""
    lines = wrap_text(text, max_chars, max_lines).split("\n")
    return len(lines) <= max_lines and all(len(line) <= max_chars for line in lines)


def _ends_with_punct(word: Word) -> bool:
    t = word.text.strip()
    return bool(t) and t[-1] in BREAK_PUNCT


def build_captions(words: list[Word], lang: Lang, mode: Literal["speech", "music"]) -> list[Caption]:
    max_chars, max_lines = native_limits(lang)
    max_dur = MAX_CAPTION_MUSIC_S if mode == "music" else MAX_CAPTION_SPEECH_S

    groups: list[list[Word]] = []
    cur: list[Word] = []
    for word in (w for w in words if w.text.strip()):
        while cur:
            if word.start - cur[-1].end >= PAUSE_BREAK_S:
                groups.append(cur)
                cur = []
                break
            overflow = (
                word.end - cur[0].start > max_dur
                or not _fits(_join(cur + [word], lang), max_chars, max_lines)
            )
            if not overflow:
                break
            cut = next(
                (i + 1 for i in range(len(cur) - 2, -1, -1) if _ends_with_punct(cur[i])),
                len(cur),
            )
            groups.append(cur[:cut])
            cur = cur[cut:]
        cur.append(word)
    if cur:
        groups.append(cur)

    captions = [  # one stretched word cannot be split, so cap the end at max_dur
        Caption(g[0].start, min(g[-1].end, g[0].start + max_dur), wrap_text(_join(g, lang), max_chars, max_lines))
        for g in groups
    ]
    for i, cap in enumerate(captions):
        if cap.end - cap.start < MIN_CAPTION_S:
            target = cap.start + MIN_CAPTION_S
            if i + 1 < len(captions):
                target = min(target, captions[i + 1].start)
            cap.end = max(cap.end, target)
    return captions
