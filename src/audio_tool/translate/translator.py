"""Caption translation to English through a local chat model.

Model replies are untrusted text: they are parsed as JSON and validated, never evaluated.

Every request numbers its items 1..k; the code maps the numbers back to captions, so the
model never sees context numbering. Songs are sent by stanza after a whole-song meaning
pass; speech is sent in batches of `TRANSLATE_BATCH`.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from audio_tool.translate.config import MAX_CPS, STANZA_GAP_S, STANZA_MAX, TRANSLATE_BATCH, TRANSLATION_FAILED
from audio_tool.common.models import Caption, Flag, FlagReason, Lang, TrackKind
from audio_tool.translate.ollama_client import ChatClient, OllamaUnavailable
from audio_tool.common.scripts import is_latin_only

_LANG_NAMES = {"en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "yue": "Cantonese"}
_REFERENCE_LABEL = "Already translated, for continuity only — do not output these:"
_RETRY_TEMPERATURE = 0.1


@dataclass
class TranslationOutcome:
    texts: list[str]
    flags: list[Flag]
    flagged: list[int] = field(default_factory=list)  # caption index of each flag, parallel to `flags`
    gave_up: bool = False  # Ollama stopped answering, so the rest was never translated


# ------------------------------------------------------------------ grouping


def plan_groups(
    captions: list[Caption], work: list[int], mode: str, stanza_gap: float = STANZA_GAP_S
) -> list[list[int]]:
    """Split the caption indices in `work` into the groups sent as one request each.

    Music: stanzas, a new one after a vocal gap >= `stanza_gap` (measured from the end of
    the previous caption, whatever it was) or after STANZA_MAX captions. Speech: batches.
    """
    if mode != "music":
        return [work[p : p + TRANSLATE_BATCH] for p in range(0, len(work), TRANSLATE_BATCH)]
    wanted = set(work)
    groups: list[list[int]] = []
    prev_end: float | None = None
    for i, cap in enumerate(captions):
        if i in wanted:
            gap = None if prev_end is None else cap.start - prev_end
            if not groups or (gap is not None and gap >= stanza_gap) or len(groups[-1]) >= STANZA_MAX:
                groups.append([])
            groups[-1].append(i)
        prev_end = cap.end if prev_end is None else max(prev_end, cap.end)
    return groups


# ------------------------------------------------------------------ replies


def _translations_schema(ns: list[int]) -> dict:
    return {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "minItems": len(ns),
                "maxItems": len(ns),
                "items": {
                    "type": "object",
                    "properties": {"n": {"type": "integer", "enum": ns}, "en": {"type": "string"}},
                    "required": ["n", "en"],
                },
            }
        },
        "required": ["translations"],
    }


def validate_reply(reply: str, expected: list[int]) -> dict[int, str]:
    """Parse a reply of {"translations":[{"n":int,"en":str}]}.

    Returns n -> English for the expected numbers that came back well formed. Numbers that
    are not expected are ignored, and a number that appears twice counts as missing. An
    unusable reply gives an empty dict, so the caller retries whatever is missing.
    """
    try:
        data = json.loads(reply)
    except ValueError:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("translations"), list):
        return {}
    wanted = set(expected)
    out: dict[int, str] = {}
    repeated: set[int] = set()
    for item in data["translations"]:
        if not isinstance(item, dict):
            continue
        n, en = item.get("n"), item.get("en")
        if type(n) is not int or n not in wanted:
            continue
        if n in out or n in repeated:
            repeated.add(n)
            out.pop(n, None)
            continue
        if isinstance(en, str) and en.strip():
            out[n] = _flat(en)  # a newline would split the SRT cue
    return out


_MEANING_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "perspective": {"type": "string"},
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "note": {"type": "string"}},
                "required": ["n", "note"],
            },
        },
    },
    "required": ["summary", "perspective", "notes"],
}


@dataclass
class _Meaning:
    summary: str
    perspective: str
    notes: dict[int, str]  # work position (1-based) -> note


def _parse_meaning(reply: str, count: int) -> _Meaning | None:
    try:
        data = json.loads(reply)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    summary, perspective, notes = data.get("summary"), data.get("perspective"), data.get("notes")
    if not isinstance(summary, str) or not isinstance(perspective, str) or not isinstance(notes, list):
        return None
    kept: dict[int, str] = {}
    for item in notes:
        if not isinstance(item, dict):
            continue
        n, note = item.get("n"), item.get("note")
        if type(n) is int and 1 <= n <= count and isinstance(note, str) and note.strip():
            kept[n] = _flat(note)[:240]
    return _Meaning(_flat(summary)[:600], _flat(perspective)[:120], kept)


# ------------------------------------------------------------------ prompts


def _flat(text: str) -> str:
    return " ".join(text.split())


_REPLY_RULE = (
    'Reply with JSON only, exactly: {"translations":[{"n":1,"en":"..."}]}, '
    "with one entry for every numbered line and the same n."
)


def _system_prompt(lang: Lang, mode: str, meaning: _Meaning | None = None, notes: dict[int, str] | None = None) -> str:
    name = _LANG_NAMES[lang]
    if mode != "music":
        return "\n".join(
            [
                f"You translate {name} subtitles into English.",
                "Give a faithful translation of the meaning in plain, concise subtitle English.",
                "Lines already in English must be kept unchanged.",
                "Translate only the numbered lines. Lines under 'Already translated' are for continuity only; never output them.",
                _REPLY_RULE,
            ]
        )
    parts = [
        f"You translate {name} song lyrics into English subtitles.",
        "Keep the meaning and the feeling of each line, in natural idiomatic English. No stiff translationese.",
        "Keep the imagery (weather, seasons, nature). Do not flatten it into the feeling.",
        "Add nothing: no subject, number or gender the line does not have. Prefer fragments, -ing forms or imperatives to inventing who does what.",
        "When English needs a pronoun, use the song's perspective below and keep it the same all song.",
        "Do not explain wordplay or double meanings. Pick the main image.",
        "Match the speech level: casual lines direct and intimate, polite lines softer.",
        "Lines already in English must be kept unchanged.",
        "Do not force rhymes. Be concise: at most 42 characters per line.",
        "Each line keeps its own meaning. Do not move words between lines.",
        "Translate only the numbered lines. Lines under 'Already translated' are for continuity only; never output them.",
    ]
    if meaning is not None:
        if meaning.summary:
            parts.append(f"Song summary: {meaning.summary}")
        if meaning.perspective:
            parts.append(f"Perspective: {meaning.perspective}")
        if notes:
            parts.append("Notes on lines:")
            parts += [f"[{n}] {note}" for n, note in sorted(notes.items())]
    parts.append(_REPLY_RULE)
    return "\n".join(parts)


def _user_prompt(numbered: list[tuple[int, str]], reference: list[str]) -> str:
    lines: list[str] = []
    if reference:
        lines.append(_REFERENCE_LABEL)
        lines += [f"- {_flat(r)}" for r in reference]
        lines.append("Translate these lines:")
    lines += [f"[{n}] {_flat(text)}" for n, text in numbered]
    return "\n".join(lines)


def _meaning_pass(client: ChatClient, model: str, lang: Lang, texts: list[str]) -> _Meaning | None:
    system = "\n".join(
        [
            f"You read {_LANG_NAMES[lang]} song lyrics to prepare their translation into English.",
            "summary: the story and feeling of the song, in two sentences.",
            "perspective: who speaks to whom, for example 'I to you', or 'unspecified'.",
            "notes: only for idioms, double meanings and imagery; the line number n and a short note in English.",
            'Reply with JSON only: {"summary":"...","perspective":"...","notes":[{"n":1,"note":"..."}]}',
        ]
    )
    user = "\n".join(f"[{n}] {_flat(t)}" for n, t in enumerate(texts, start=1))
    try:
        reply = client.chat_json(model, system, user, schema=_MEANING_SCHEMA)
    except OllamaUnavailable:
        return None  # pass 2 meets the same failure and marks its captions
    return _parse_meaning(reply, len(texts))


# ------------------------------------------------------------------ English formatting


def format_english(text: str) -> str:
    """Song lyric formatting: capitalize the first letter and drop one final period."""
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    for k, ch in enumerate(text):
        if ch.isalpha():
            return text[:k] + ch.upper() + text[k + 1 :]
        if ch.isdigit():
            break
    return text


def reading_speed_flags(native: list[Caption], english: list[Caption]) -> list[Flag]:
    """A READING_SPEED flag for every English caption over MAX_CPS characters per second."""
    flags = []
    for i, (nat, en) in enumerate(zip(native, english)):
        chars = len(en.text.replace("\n", "").replace("\r", ""))
        duration = en.end - en.start
        if en.text == TRANSLATION_FAILED:
            continue
        if chars and duration > 0 and chars / duration > MAX_CPS:
            flags.append(Flag(nat.start, TrackKind.EN, FlagReason.READING_SPEED, nat.text, f"{chars / duration:.1f} characters per second", caption=i))
    return flags


# ------------------------------------------------------------------ translation


def translate_captions(
    client: ChatClient,
    model: str,
    captions: list[Caption],
    lang: Lang,
    mode: Literal["speech", "music"],
    on_batch: Callable[[int, int], None] | None = None,
    known: Sequence[str | None] | None = None,
    stanza_gap: float = STANZA_GAP_S,
) -> TranslationOutcome:
    """Translate every caption. Output has the same length and order as `captions`.

    A caption with English in `known` (a published line) is not sent and never flagged;
    its output is that English, as written.
    """
    texts: list[str | None] = [None] * len(captions)
    groups: dict[int, list[int]] = {}  # representative index -> all indices sharing its text
    seen: dict[str, int] = {}
    work: list[int] = []
    for i, cap in enumerate(captions):
        if known is not None and known[i]:
            texts[i] = known[i]
            continue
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

    flagged: list[tuple[int, Flag]] = []
    generated: set[int] = set()

    def flag(rep: int, reason: FlagReason) -> None:
        for i in groups[rep]:
            flagged.append((i, Flag(captions[i].start, TrackKind.EN, reason, captions[i].text, caption=i)))

    def assign(rep: int, en: str, ok: bool = True) -> None:
        for i in groups[rep]:
            texts[i] = en
            if ok:
                generated.add(i)

    meaning: _Meaning | None = None
    positions = {i: p for p, i in enumerate(work, start=1)}
    if mode == "music" and work:
        meaning = _meaning_pass(client, model, lang, [captions[i].text for i in work])

    batches = plan_groups(captions, work, mode, stanza_gap)
    dead = False
    previous: list[str] = []  # the last group's finished English, as the reference block
    for b, items in enumerate(batches, start=1):
        done: dict[int, str] = {}
        first_try: set[int] = set()
        try:
            if dead:
                raise OllamaUnavailable("client already failed")
            notes = {}
            if meaning is not None:
                notes = {k: meaning.notes[positions[i]] for k, i in enumerate(items, start=1) if positions[i] in meaning.notes}
            system = _system_prompt(lang, mode, meaning, notes)
            source = {k: captions[i].text for k, i in enumerate(items, start=1)}
            missing = list(source)
            for attempt in (1, 2):
                reference = previous + [done[n] for n in sorted(done)]
                reply = client.chat_json(
                    model,
                    system,
                    _user_prompt([(n, source[n]) for n in missing], reference),
                    temperature=0.2 if attempt == 1 else _RETRY_TEMPERATURE,
                    schema=_translations_schema(missing),
                )
                done.update(validate_reply(reply, missing))
                if attempt == 1:
                    first_try = set(done)
                missing = [n for n in source if n not in done]
                if not missing:
                    break
        except OllamaUnavailable:
            dead = True
        for k, i in enumerate(items, start=1):
            if k in done:
                assign(i, done[k])
                if k not in first_try:
                    flag(i, FlagReason.TRANSLATION_RETRIED)
            else:
                assign(i, TRANSLATION_FAILED, ok=False)
                flag(i, FlagReason.TRANSLATION_FAILED)
        previous = [done[k] for k in sorted(done)]
        if on_batch is not None:
            on_batch(b, len(batches))

    flagged.sort(key=lambda pair: pair[1].time)
    out = [t if t is not None else TRANSLATION_FAILED for t in texts]
    if mode == "music":
        out = [format_english(t) if i in generated else t for i, t in enumerate(out)]
    return TranslationOutcome(out, [f for _, f in flagged], [i for i, _ in flagged], gave_up=dead)
