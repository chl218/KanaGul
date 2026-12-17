"""Caption translation to English through a local chat model.

Model replies are untrusted text: they are parsed as JSON and validated, never evaluated.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from kanagul.config import TRANSLATE_BATCH, TRANSLATE_CONTEXT, TRANSLATE_REFERENCE_MAX, TRANSLATION_FAILED
from kanagul.models import Caption, Flag, FlagReason, Lang, TrackKind
from kanagul.ollama_client import ChatClient, OllamaUnavailable
from kanagul.scripts import is_latin_only

_LANG_NAMES = {"en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "yue": "Cantonese"}


@dataclass
class TranslationOutcome:
    texts: list[str]
    flags: list[Flag]


def validate_reply(reply: str, expected: list[int]) -> dict[int, str] | None:
    """Parse a reply of {"translations":[{"n":int,"en":str}]}.

    Returns n -> English, or None unless it covers exactly the expected numbers.
    """
    try:
        data = json.loads(reply)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("translations"), list):
        return None
    out: dict[int, str] = {}
    for item in data["translations"]:
        if not isinstance(item, dict):
            return None
        n, en = item.get("n"), item.get("en")
        if type(n) is not int or not isinstance(en, str) or not en.strip() or n in out:
            return None
        out[n] = en.strip()
    if set(out) != set(expected):
        return None
    return out


def _system_prompt(lang: Lang, mode: str, reference: list[tuple[str, str]] | None = None) -> str:
    parts = [
        f"You translate {_LANG_NAMES[lang]} subtitles into English.",
        "Give a faithful translation of the meaning in plain, concise subtitle English.",
        "Lines already in English must be kept unchanged.",
        "Lines marked context are only for understanding. Never translate or number them.",
        'Reply with JSON only, exactly: {"translations":[{"n":1,"en":"..."}]}, '
        "with one entry for every numbered line and the same n.",
    ]
    if mode == "music":
        parts.insert(2, "These are song lyrics: keep the meaning and feeling, not a word-for-word rendering.")
    if reference:
        parts.append(
            "Published translation of this song (native -> English). Reuse its English wording for the "
            "matching part of each line; do not invent a different translation when the published one "
            "covers the line."
        )
        parts += [f"{_flat(native)} -> {_flat(english)}" for native, english in reference[:TRANSLATE_REFERENCE_MAX]]
    return "\n".join(parts)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _user_prompt(items: list[int], before: list[int], after: list[int], captions: list[Caption]) -> str:
    lines = [f"context: {_flat(captions[i].text)}" for i in before]
    lines += [f"[{i + 1}] {_flat(captions[i].text)}" for i in items]
    lines += [f"context: {_flat(captions[i].text)}" for i in after]
    return "\n".join(lines)


def translate_captions(
    client: ChatClient,
    model: str,
    captions: list[Caption],
    lang: Lang,
    mode: Literal["speech", "music"],
    on_batch: Callable[[int, int], None] | None = None,
    reference: list[tuple[str, str]] | None = None,
) -> TranslationOutcome:
    """Translate every caption. Output has the same length and order as `captions`.

    `reference` is the user's published (native, English) pairs for the whole song; the
    model is told to reuse their wording. Only the first 200 pairs are sent.
    """
    texts: list[str | None] = [None] * len(captions)
    groups: dict[int, list[int]] = {}  # representative index -> all indices sharing its text
    seen: dict[str, int] = {}
    work: list[int] = []
    for i, cap in enumerate(captions):
        if is_latin_only(cap.text):
            texts[i] = cap.text
            continue
        key = cap.text.strip()
        if mode == "music" and key in seen:
            groups[seen[key]].append(i)
            continue
        seen[key] = i
        groups[i] = [i]
        work.append(i)

    system = _system_prompt(lang, mode, reference)
    flags: list[Flag] = []

    def flag(rep: int, reason: FlagReason) -> None:
        for i in groups[rep]:
            flags.append(Flag(captions[i].start, TrackKind.EN, reason, captions[i].text))

    def assign(rep: int, en: str) -> None:
        for i in groups[rep]:
            texts[i] = en

    def ask(items: list[int], pos: int, end: int) -> dict[int, str] | None:
        before = work[max(0, pos - TRANSLATE_CONTEXT) : pos]
        after = work[end : end + TRANSLATE_CONTEXT]
        reply = client.chat_json(model, system, _user_prompt(items, before, after, captions))
        return validate_reply(reply, [i + 1 for i in items])

    batches = [(p, min(p + TRANSLATE_BATCH, len(work))) for p in range(0, len(work), TRANSLATE_BATCH)]
    dead = False
    for b, (pos, end) in enumerate(batches, start=1):
        items = work[pos:end]
        try:
            if dead:
                raise OllamaUnavailable("client already failed")
            result = ask(items, pos, end)
            retried = result is None
            if result is None:
                result = ask(items, pos, end)
            if result is not None:
                for i in items:
                    assign(i, result[i + 1])
                    if retried:
                        flag(i, FlagReason.TRANSLATION_RETRIED)
            else:
                for k, i in enumerate(items):
                    single = ask([i], pos + k, pos + k + 1)
                    if single is None:
                        assign(i, TRANSLATION_FAILED)
                        flag(i, FlagReason.TRANSLATION_FAILED)
                    else:
                        assign(i, single[i + 1])
                        flag(i, FlagReason.TRANSLATION_RETRIED)
        except OllamaUnavailable:
            dead = True
            for i in items:
                if texts[i] is None:
                    assign(i, TRANSLATION_FAILED)
                    flag(i, FlagReason.TRANSLATION_FAILED)
        if on_batch is not None:
            on_batch(b, len(batches))

    flags.sort(key=lambda f: f.time)
    return TranslationOutcome([t if t is not None else TRANSLATION_FAILED for t in texts], flags)
