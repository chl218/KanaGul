"""Core data types shared by the pure modules and the pipeline."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

Lang = Literal["en", "ja", "ko", "zh", "yue"]
LANGS: tuple[Lang, ...] = ("en", "ja", "ko", "zh", "yue")


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str
    prob: float
    space_before: bool = False  # Whisper's word-start marker: the raw token text began with a space


@dataclass
class Caption:
    start: float
    end: float
    text: str


class TrackKind(StrEnum):
    NATIVE = "native"
    ROMAN = "roman"
    EN = "en"


class FlagReason(StrEnum):
    LOW_CONFIDENCE_TRANSCRIPTION = "low-confidence transcription"
    HALLUCINATION_DROPPED = "dropped by hallucination guard"
    LOW_CONFIDENCE_ALIGNMENT = "lyric line placed with low confidence"
    LRC_OVER_SILENCE = "lrc caption over near-silent vocals"
    TRANSLATION_RETRIED = "translation retried"
    TRANSLATION_FAILED = "translation failed"
    CHECK_MISMATCH = "check: meaning mismatch"
    CHECK_FAILED = "check could not run"
    PERSPECTIVE_FLIP = "check: perspective changes without a cue"
    STIFF_ENGLISH = "check: stiff or literal English"
    READING_SPEED = "reading speed above 20 characters per second"
    PUBLISHED_IGNORED = "published file ignored"
    PUBLISHED_UNMATCHED = "not from the published translation"
    UNKNOWN_CHARACTERS = "unknown characters in romanization"


@dataclass(frozen=True)
class Flag:
    time: float
    track: TrackKind
    reason: FlagReason
    text: str
    detail: str = ""
    caption: int | None = None  # its index in the native track; None when it is about no single caption


def track_suffixes(lang: Lang, cantonese_style: Literal["yale", "jyutping"]) -> dict[TrackKind, str]:
    """File-name suffix for each track kind of a file in `lang`."""
    if lang == "en":
        return {TrackKind.NATIVE: "en"}
    if lang == "ja":
        return {TrackKind.NATIVE: "ja", TrackKind.ROMAN: "ja-romaji", TrackKind.EN: "ja-en"}
    if lang == "ko":
        return {TrackKind.NATIVE: "ko", TrackKind.ROMAN: "ko-romaji", TrackKind.EN: "ko-en"}
    if lang == "zh":
        return {TrackKind.NATIVE: "zh", TrackKind.ROMAN: "zh-pinyin", TrackKind.EN: "zh-en"}
    return {TrackKind.NATIVE: "yue", TrackKind.ROMAN: f"yue-{cantonese_style}", TrackKind.EN: "yue-en"}
