"""The processing pipeline: fixed per-file stages, run file by file or in phases.

Stage order for one file: prepare, audio, separate, native, roman, english, check,
write. The native SRT is written at the end of `native`, roman and English as soon
as they exist, so a later failure still leaves them. An exception in any stage marks
that file failed ("<stage>: <error>") and the run continues with the next file.

The engines (Whisper, Demucs, Ollama, ffmpeg) are injected through `Engines`, so
tests use fakes. Model files are verified by the engine constructors
(`model_store.ensure_present` inside Transcriber and VocalSeparator); the runtime
creates each engine at most once per run, so each model is hashed at most once.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from audio_tool.config import (
    LOW_CONF_LOGPROB,
    LOW_CONF_LOGPROB_MUSIC,
    MAX_CAPTION_MUSIC_S,
    MAX_CHARS_LATIN,
    MAX_LINES_DERIVED,
    MIN_CAPTION_S,
    PHASED_MODEL_BYTES,
    SPLIT_ONSET_DB,
    SPLIT_QUIET_S,
    SPLIT_WINDOW_S,
)
from audio_tool.check import check_translations
from audio_tool.guard import apply_guard, lrc_silence_flags
from audio_tool.lrc import LrcLine, parse_lrc
from audio_tool.match_translation import match_published, read_published
from audio_tool.pairing import pair_by_native as _pair_by_native
from audio_tool.models import LANGS, Caption, Flag, FlagReason, Lang, TrackKind, track_suffixes
from audio_tool.ollama_client import ChatClient, OllamaUnavailable
from audio_tool.romanize import normalize_native, romanize
from audio_tool.scripts import detect_text_language
from audio_tool.segment import build_captions, group_words, native_limits, split_at_onsets, wrap_text
from audio_tool.sources import find_sibling_text, find_sidecars, read_lines, split_bilingual_txt, split_trilingual_txt
from audio_tool.sources import pair_published
from audio_tool.timing import apply_timing_rules
from audio_tool.srt import apply_lyric_marks, format_timestamp, write_srt
from audio_tool.report import write_report
from audio_tool.transcribe import AlignedLine, Transcript, fill_unplaced, normalize_for_match
from audio_tool.translate import reading_speed_flags, translate_captions

Energy = Callable[[float, float], float]
Status = Literal["ok", "skipped", "failed"]

_SWITCH_TRIES = 3
_SWITCH_DELAY_S = 2.0


# ------------------------------------------------------------------ interfaces


class TranscriberLike(Protocol):
    def detect_language(self, wav16: Path) -> Lang: ...
    def transcribe(
        self,
        wav16: Path,
        lang: Lang,
        vad: bool,
        on_progress: Callable[[float], None],
        condition_on_previous_text: bool = True,
        low_conf_logprob: float = LOW_CONF_LOGPROB,
    ) -> Transcript: ...
    def align(self, wav16: Path, lines: list[str], lang: Lang) -> list[AlignedLine | None]: ...
    def close(self) -> None: ...


class SeparatorLike(Protocol):
    def separate(self, wav44: Path, out_dir: Path) -> Path: ...
    def close(self) -> None: ...


class AudioLike(Protocol):
    def probe_duration(self, src: Path) -> float: ...
    def extract_audio(self, src: Path, dst: Path, rate: int, channels: int) -> Path: ...


class ChatClientWithSizes(ChatClient, Protocol):
    def list_models(self) -> dict[str, int]: ...
    def unload(self, model: str) -> None: ...


class UiLike(Protocol):
    """What the pipeline tells the user interface (Task 16 builds the rich one).

    For each file, in order: `file_start(media, index, total)` (1-based index), then
    `stage(media, name)` as each stage begins (names: prepare, audio, separate,
    native, roman, english, check, write), `progress(media, done, total)` for long
    stages (transcription seconds, translation batches), and finally
    `file_finish(result)`. In phased mode all `file_start` calls come first and all
    `file_finish` calls last. `warn(message)` reports anything the user should know
    that is not a failure.
    """

    def file_start(self, media: Path, index: int, total: int) -> None: ...
    def stage(self, media: Path, name: str) -> None: ...
    def progress(self, media: Path, done: float, total: float) -> None: ...
    def file_finish(self, result: FileResult) -> None: ...
    def warn(self, message: str) -> None: ...


@runtime_checkable
class OnsetSource(Protocol):
    """Where the voice comes back in after a quiet stretch (separate.VocalEnergy)."""

    def onsets(self, threshold_db: float, quiet_s: float, window_s: float) -> list[float]: ...


@dataclass
class Engines:
    transcriber_factory: Callable[[], TranscriberLike]
    separator_factory: Callable[[], SeparatorLike]
    energy_factory: Callable[[Path], Energy]
    ollama: ChatClientWithSizes
    audio: AudioLike
    sleep: Callable[[float], None] = time.sleep


@dataclass
class RunOptions:
    music: bool = False
    lyrics: Path | None = None
    translation: Path | None = None
    roman: Path | None = None
    realign: bool = False
    check: bool = False
    check_llm: str = "gpt-oss:20b"
    lang: Lang | None = None
    cantonese_style: Literal["yale", "jyutping"] = "yale"
    out: Path | None = None
    no_romaji: bool = False
    no_translate: bool = False
    llm: str = "qwen3.5:9b"
    ollama_url: str = "http://localhost:11434"
    whisper_model: str = "large-v3"
    overwrite: bool = False
    quiet: bool = False
    lyric_marks: Literal["none", "notes", "italic"] = "none"  # English track of songs, at write time
    timeline_start_s: float = 3600.0  # added to SRT times at write time only


@dataclass
class FileResult:
    media: Path
    status: Status
    lang: Lang | None
    sources: dict[TrackKind, str]
    captions: int
    flags: int
    message: str


# ------------------------------------------------------------------ small helpers


def needs_phased(opts: RunOptions, model_sizes: dict[str, int]) -> bool:
    """True if the translation model, or with --check the check model, is too big to
    sit in VRAM next to Whisper."""
    models = [opts.llm] + ([opts.check_llm] if opts.check else [])
    return any(model_sizes.get(m, 0) > PHASED_MODEL_BYTES for m in models)


def existing_outputs(media: Path, out_dir: Path) -> list[Path]:
    """Any `<stem>.<lang>[-suffix].srt` (lang in en, ja, ko, zh, yue) in `out_dir`."""
    if not out_dir.is_dir():
        return []
    prefix = media.stem.casefold() + "."
    found = []
    for p in sorted(out_dir.iterdir()):
        name = p.name.casefold()
        if not (name.startswith(prefix) and name.endswith(".srt") and p.is_file()):
            continue
        rest = name[len(prefix) : -len(".srt")]
        if any(rest == lang or rest.startswith(lang + "-") for lang in LANGS):
            found.append(p)
    return found


class _SwitchRetry:
    """Retries the first call after a model switch.

    Ollama intermittently answers HTTP 500 when a model is loaded right after
    another was unloaded. Later calls to the same model fail straight away.
    """

    def __init__(self, inner: ChatClient, sleep: Callable[[float], None]):
        self._inner = inner
        self._sleep = sleep
        self._warm: str | None = None

    def chat_json(
        self, model: str, system: str, user: str, temperature: float = 0.2, schema: dict | None = None
    ) -> str:
        if model == self._warm:
            return self._inner.chat_json(model, system, user, temperature, schema)
        for attempt in range(_SWITCH_TRIES):
            try:
                reply = self._inner.chat_json(model, system, user, temperature, schema)
            except OllamaUnavailable:
                if attempt == _SWITCH_TRIES - 1:
                    raise
                self._sleep(_SWITCH_DELAY_S)
            else:
                self._warm = model
                return reply
        raise AssertionError("unreachable")

    def forget(self, model: str) -> None:
        if self._warm == model:
            self._warm = None


def _place(lines: list[AlignedLine], duration: float) -> list[tuple[float, float]]:
    """Start/end per aligned line: at most MAX_CAPTION_MUSIC_S long (guessed lines can
    span tens of seconds), at least MIN_CAPTION_S where the next line allows, never
    past the end of the audio."""
    out = []
    for i, line in enumerate(lines):
        start = line.start
        end = min(line.end, start + MAX_CAPTION_MUSIC_S)
        target = start + MIN_CAPTION_S
        if i + 1 < len(lines):
            target = min(target, lines[i + 1].start)
        end = min(max(end, target), start + MAX_CAPTION_MUSIC_S, max(duration, start))
        out.append((start, end))
    return out


# ------------------------------------------------------------------ per-file state


@dataclass
class _Published:
    """Published lines for one track. `exact` lines come from a file and must match the
    lyric count; embedded ones are already one entry (or None) per caption. On a
    transcribed song the English lines are matched to the captions instead, and
    `natives` holds the file's native lines by English line index."""

    lines: list[str | None]
    source: str
    name: str
    exact: bool
    natives: dict[int, str] = field(default_factory=dict)


@dataclass
class FileJob:
    media: Path
    out_dir: Path
    index: int
    total: int
    status: Status = "ok"
    message: str = ""
    lang: Lang | None = None
    music: bool = False
    duration: float = 0.0
    tmp: tempfile.TemporaryDirectory | None = None
    wav16: Path | None = None
    wav44: Path | None = None
    vocals16: Path | None = None
    energy: Energy | None = None
    lyrics: list[str] | None = None
    lrc: list[LrcLine] | None = None
    lyric_total: int = 0
    pub_roman: _Published | None = None
    pub_en: _Published | None = None
    sources: dict[TrackKind, str] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    native: list[Caption] = field(default_factory=list)
    plain: list[str] = field(default_factory=list)
    roman: list[Caption] = field(default_factory=list)
    en: list[Caption] = field(default_factory=list)
    en_plain: list[str] = field(default_factory=list)
    en_published: list[bool] = field(default_factory=list)
    checked: bool = False

    @property
    def alive(self) -> bool:
        return self.status == "ok"

    @property
    def mode(self) -> Literal["speech", "music"]:
        return "music" if self.music else "speech"

    @property
    def asr_audio(self) -> Path:
        assert self.wav16 is not None
        return self.vocals16 or self.wav16

    def srt_path(self, kind: TrackKind, opts: RunOptions) -> Path:
        assert self.lang is not None
        suffix = track_suffixes(self.lang, opts.cantonese_style)[kind]
        return self.out_dir / f"{self.media.stem}.{suffix}.srt"


class _Runtime:
    """Engines created lazily, once per run, plus the options and the UI."""

    def __init__(self, opts: RunOptions, engines: Engines, ui: UiLike):
        self.opts = opts
        self.engines = engines
        self.ui = ui
        self.chat = _SwitchRetry(engines.ollama, engines.sleep)
        self._transcriber: TranscriberLike | None = None
        self._separator: SeparatorLike | None = None

    def transcriber(self) -> TranscriberLike:
        if self._transcriber is None:
            self._transcriber = self.engines.transcriber_factory()
        return self._transcriber

    def separator(self) -> SeparatorLike:
        if self._separator is None:
            self._separator = self.engines.separator_factory()
        return self._separator

    def close_engines(self) -> None:
        transcriber, separator = self._transcriber, self._separator
        self._transcriber = self._separator = None
        for engine in (transcriber, separator):
            if engine is not None:
                try:
                    engine.close()
                except Exception as e:  # a failed unload must not hide results
                    self.ui.warn(f"could not release a model: {e}")


def _warn(job: FileJob, rt: _Runtime, message: str) -> None:
    job.warnings.append(message)
    rt.ui.warn(f"{job.media.name}: {message}")


# ------------------------------------------------------------------ stages


def _sibling_text_lines(job: FileJob, rt: _Runtime, lrc_path: Path) -> tuple[_Published | None, _Published | None]:
    """Published (roman, English) lines from a song.txt beside an .lrc lyrics file.

    A sibling that is neither native/Latin pairs nor native/romanization/English
    triples is just lyrics (the .lrc already won) and contributes nothing, silently.
    """
    sibling = find_sibling_text(job.media)
    if sibling is None or job.lyrics is None:
        return None, None
    roman: list[str] | None = None
    pairs = split_bilingual_txt(sibling)
    if pairs is not None:
        natives, english = pairs.lyrics, pairs.translation
        shape = "native + Latin line pairs"
    else:
        triples = split_trilingual_txt(sibling)
        if triples is None:
            return None, None
        natives, english, roman = triples.lyrics, triples.translation, triples.roman
        shape = "native + romanization + English triples"
    name = f"{sibling.name} ({shape})"
    pairing = _pair_by_native(job.lyrics, natives)
    _warn(
        job, rt,
        f"{name}: {pairing.matched} of {len(job.lyrics)} lines matched "
        f"({pairing.exact} exact, {pairing.fragments} fragments, {pairing.joined} joined)",
    )  # fmt: skip
    pub_en = _Published(pairing.values(english), "published", name, exact=False) if pairing.matched else None
    pub_roman = None
    if roman is not None and pairing.matched:
        pub_roman = _Published(pairing.values(roman), "published", name, exact=False)
    return pub_roman, pub_en


def _read_lyrics(job: FileJob, rt: _Runtime, path: Path) -> None:
    """Fill the job's lyrics and any roman/English lines embedded in the lyrics file."""
    emb_roman: list[str | None] | None = None
    emb_en: list[str | None] | None = None
    emb_en_source = "lrc-embedded"
    emb_en_name = path.name
    emb_roman_source = "lrc-embedded"
    emb_roman_name = path.name
    if path.suffix.lower() == ".lrc":
        result = parse_lrc("\n".join(read_lines(path)), job.duration)
        job.lrc = result.lines
        job.lyrics = [line.text for line in result.lines]
        job.lyric_total = len(result.lines) + len(result.flags)
        job.flags += result.flags
        for w in result.warnings:
            _warn(job, rt, f"{path.name}: {w}")
        if any(line.roman for line in result.lines):
            emb_roman = [line.roman for line in result.lines]
        if any(line.translation for line in result.lines):
            emb_en = [line.translation for line in result.lines]
    else:
        pairs = split_bilingual_txt(path)
        if pairs is not None:
            job.lyrics = pairs.lyrics
            emb_en = list(pairs.translation)
            emb_en_source = "published"
            emb_en_name = f"{path.name} (native + Latin line pairs)"
            _warn(job, rt, f"{path.name} read as native + Latin line pairs; the Latin lines are the published translation")
        elif (triples := split_trilingual_txt(path)) is not None:
            job.lyrics = triples.lyrics
            emb_en = list(triples.translation)
            emb_roman = list(triples.roman)
            emb_roman_source = "published"
            emb_roman_name = f"{path.name} (native + romanization + English triples)"
            emb_en_source = "published"
            emb_en_name = f"{path.name} (native + romanization + English triples)"
            _warn(job, rt, f"{path.name} read as native + romanization + English triples; the Latin lines are published")
        else:
            job.lyrics = read_lines(path)
        job.lyric_total = len(job.lyrics)
    if not job.lyrics:
        _warn(job, rt, f"{path.name}: no lyric lines; transcribing instead")
        job.lyrics = None
        job.lrc = None
        return
    if emb_roman is not None:
        job.pub_roman = _Published(emb_roman, emb_roman_source, emb_roman_name, exact=False)
    if emb_en is not None:
        job.pub_en = _Published(emb_en, emb_en_source, emb_en_name, exact=False)
    if path.suffix.lower() == ".lrc":  # the user's published lines beat those embedded in the .lrc
        txt_roman, txt_en = _sibling_text_lines(job, rt, path)
        job.pub_roman = txt_roman or job.pub_roman
        job.pub_en = txt_en or job.pub_en
    return None


def _stage_prepare(job: FileJob, rt: _Runtime) -> None:
    opts = rt.opts
    if not opts.overwrite:
        existing = existing_outputs(job.media, job.out_dir)
        if existing:
            job.status = "skipped"
            job.message = f"outputs exist ({existing[0].name}); use --overwrite"
            return
    sidecars = find_sidecars(job.media)
    lyrics_path = opts.lyrics or sidecars.lyrics
    en_path = opts.translation or sidecars.translation
    roman_path = opts.roman or sidecars.roman
    job.duration = rt.engines.audio.probe_duration(job.media)
    if lyrics_path is not None:
        _read_lyrics(job, rt, lyrics_path)
    job.music = opts.music or job.lyrics is not None
    job.lang = opts.lang
    if job.lang is None and job.lyrics is not None:
        job.lang = detect_text_language("\n".join(job.lyrics))
    if job.lyrics is None:
        # A transcribed song: the English file is matched to the captions; a romanization has nothing to pair with.
        if en_path is not None and not opts.no_translate:
            english, natives = read_published(en_path)
            job.pub_en = _Published(list(english), "published", en_path.name, exact=False, natives=natives)
        if roman_path is not None:
            _warn(job, rt, f"published file ignored: no lyrics to pair with ({roman_path.name})")
    if job.lyrics is not None and job.lang != "en":
        # A file given by the user or found beside the media wins over embedded lines.
        if en_path is not None and not opts.no_translate:
            if job.pub_en is not None:
                _warn(job, rt, f"{en_path.name} used instead of the lines embedded in the lyrics file")
            job.pub_en = _Published(list(read_lines(en_path)), "published", en_path.name, exact=True)
        if roman_path is not None and not opts.no_romaji:
            if job.pub_roman is not None:
                _warn(job, rt, f"{roman_path.name} used instead of the lines embedded in the lyrics file")
            job.pub_roman = _Published(list(read_lines(roman_path)), "published", roman_path.name, exact=True)


def _stage_audio(job: FileJob, rt: _Runtime) -> None:
    job.tmp = tempfile.TemporaryDirectory(prefix="audio-tool-")
    root = Path(job.tmp.name)
    audio = rt.engines.audio
    job.wav16 = audio.extract_audio(job.media, root / "audio16.wav", 16000, 1)
    if job.music:
        job.wav44 = audio.extract_audio(job.media, root / "audio44.wav", 44100, 2)


def _stage_separate(job: FileJob, rt: _Runtime) -> None:
    if not job.music:
        return
    assert job.tmp is not None and job.wav44 is not None
    root = Path(job.tmp.name)
    vocals = rt.separator().separate(job.wav44, root / "separated")
    job.vocals16 = rt.engines.audio.extract_audio(vocals, root / "vocals16.wav", 16000, 1)
    job.energy = rt.engines.energy_factory(job.vocals16)
    for big in (job.wav44, vocals):  # free disk early; the 16 kHz vocals are all that is left to read
        big.unlink(missing_ok=True)


def _lyric_captions(job: FileJob, rt: _Runtime, lang: Lang) -> None:
    """Native captions from lyrics, one per line, with LRC times or aligned times."""
    assert job.lyrics is not None
    max_chars, max_lines = native_limits(lang)
    raw = [normalize_native(t, lang) for t in job.lyrics]
    if job.lrc is not None and not rt.opts.realign:
        spans = [(line.start, line.end) for line in job.lrc]
        job.sources[TrackKind.NATIVE] = "lrc"
    else:
        aligned = rt.transcriber().align(job.asr_audio, raw, lang)
        filled, guessed = fill_unplaced(aligned, job.duration)
        spans = _place(filled, job.duration)
        for i in guessed:
            job.flags.append(
                Flag(spans[i][0], TrackKind.NATIVE, FlagReason.LOW_CONFIDENCE_ALIGNMENT, raw[i],
                     "time estimated from neighbouring lines")
            )  # fmt: skip
        job.sources[TrackKind.NATIVE] = "lyrics"
    job.plain = raw
    job.native = [Caption(s, e, wrap_text(t, max_chars, max_lines)) for (s, e), t in zip(spans, raw)]
    if job.lrc is not None and not rt.opts.realign and job.energy is not None:
        job.flags += lrc_silence_flags(job.native, job.energy)


def _transcribed_captions(job: FileJob, rt: _Runtime) -> Lang:
    transcriber = rt.transcriber()
    lang = job.lang or transcriber.detect_language(job.asr_audio)
    media, duration = job.media, job.duration
    transcript = transcriber.transcribe(
        job.asr_audio,
        lang,
        not job.music,
        lambda s: rt.ui.progress(media, s, duration),
        condition_on_previous_text=not job.music,
        low_conf_logprob=LOW_CONF_LOGPROB_MUSIC if job.music else LOW_CONF_LOGPROB,
    )
    lang = transcript.lang
    if job.music and isinstance(job.energy, OnsetSource):
        onsets = job.energy.onsets(SPLIT_ONSET_DB, SPLIT_QUIET_S, SPLIT_WINDOW_S)
        captions = split_at_onsets(
            group_words(transcript.words, lang, job.mode), onsets, lang, job.mode, wrap=False
        )
    else:
        captions = build_captions(transcript.words, lang, job.mode, wrap=False)
    if job.music and job.energy is not None:
        captions, guard_flags = apply_guard(captions, job.energy)
        job.flags += guard_flags
    for start, _end, text in transcript.low_conf:
        job.flags.append(Flag(start, TrackKind.NATIVE, FlagReason.LOW_CONFIDENCE_TRANSCRIPTION, text))
    # Captions arrive unwrapped, so romanization and translation get the line exactly as joined.
    job.plain = [normalize_native(c.text, lang) for c in captions]
    max_chars, max_lines = native_limits(lang)
    job.native = [Caption(c.start, c.end, wrap_text(t, max_chars, max_lines)) for c, t in zip(captions, job.plain)]
    job.sources[TrackKind.NATIVE] = "transcribed"
    return lang


def _stage_native(job: FileJob, rt: _Runtime) -> None:
    if job.lyrics is not None:
        assert job.lang is not None
        _lyric_captions(job, rt, job.lang)
    else:
        job.lang = _transcribed_captions(job, rt)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    write_srt(job.srt_path(TrackKind.NATIVE, rt.opts), apply_timing_rules(job.native), rt.opts.timeline_start_s)


def _published_for(job: FileJob, rt: _Runtime, pub: _Published | None, track: TrackKind) -> list[str | None] | None:
    """Published text per caption, or None when there is none or it does not pair up."""
    if pub is None:
        return None
    if not pub.exact:
        return pub.lines
    lines, flag = pair_published(pub.lines, job.lyric_total, track, pub.name)  # type: ignore[arg-type]
    if flag is not None:
        job.flags.append(flag)
        _warn(job, rt, f"{FlagReason.PUBLISHED_IGNORED.value}: {flag.detail}")
        return None
    assert lines is not None
    return list(lines[: len(job.native)])  # LRC lines past the audio end were dropped


def _derived(job: FileJob, texts: list[str]) -> list[Caption]:
    return [
        Caption(c.start, c.end, wrap_text(t, MAX_CHARS_LATIN, MAX_LINES_DERIVED))
        for c, t in zip(job.native, texts)
    ]


def _stage_roman(job: FileJob, rt: _Runtime) -> None:
    assert job.lang is not None
    if job.lang == "en" or rt.opts.no_romaji:
        return
    pub = _published_for(job, rt, job.pub_roman, TrackKind.ROMAN)
    texts: list[str] = []
    for i, plain in enumerate(job.plain):
        if pub is not None and pub[i]:
            texts.append(pub[i])  # type: ignore[arg-type]
            continue
        out, unknown = romanize(plain, job.lang, rt.opts.cantonese_style)
        texts.append(out)
        if unknown:
            job.flags.append(
                Flag(job.native[i].start, TrackKind.ROMAN, FlagReason.UNKNOWN_CHARACTERS, plain, "".join(unknown))
            )
    job.roman = _derived(job, texts)
    used = pub is not None and job.pub_roman is not None and any(pub)
    job.sources[TrackKind.ROMAN] = job.pub_roman.source if used else "generated"  # type: ignore[union-attr]
    write_srt(job.srt_path(TrackKind.ROMAN, rt.opts), apply_timing_rules(job.roman), rt.opts.timeline_start_s)


def _english_matched(job: FileJob, rt: _Runtime) -> list[str]:
    """English for a transcribed song with a published translation: LLM drafts for every
    caption, then the file's lines matched to the captions; unmatched captions keep the draft."""
    assert job.lang is not None and job.pub_en is not None
    media = job.media
    plain_caps = [Caption(c.start, c.end, t) for c, t in zip(job.native, job.plain)]
    drafts = translate_captions(
        rt.chat, rt.opts.llm, plain_caps, job.lang, job.mode,
        lambda done, total: rt.ui.progress(media, done, total),
    )  # fmt: skip
    outcome = match_published(
        rt.chat, rt.opts.llm, plain_caps, job.plain, drafts.texts, [t or "" for t in job.pub_en.lines],
        job.lang, job.mode, file_natives=job.pub_en.natives,
        on_batch=lambda done, total: rt.ui.progress(media, done, total),
    )  # fmt: skip
    # A caption that shows the file's English is not a failed or retried translation.
    job.flags += [f for f, i in zip(drafts.flags, drafts.flagged) if not outcome.from_file[i]]
    job.flags += outcome.flags
    job.en_published = outcome.from_file
    used = sum(outcome.from_file)
    job.sources[TrackKind.EN] = f"published ({used}/{len(job.native)} captions from {job.pub_en.name})"
    return outcome.texts


def _stage_english(job: FileJob, rt: _Runtime) -> None:
    assert job.lang is not None
    if job.lang == "en" or rt.opts.no_translate:
        return
    if job.lyrics is None and job.pub_en is not None:
        _finish_english(job, rt, _english_matched(job, rt))
        return
    pub = _published_for(job, rt, job.pub_en, TrackKind.EN) or [None] * len(job.native)
    job.en_published = [bool(p) for p in pub]
    texts = [p or "" for p in pub]
    if not all(job.en_published):
        media = job.media
        plain_caps = [Caption(c.start, c.end, t) for c, t in zip(job.native, job.plain)]
        outcome = translate_captions(
            rt.chat, rt.opts.llm, plain_caps, job.lang, job.mode,
            lambda done, total: rt.ui.progress(media, done, total), known=pub,
        )  # fmt: skip
        job.flags += outcome.flags  # captions with published English are neither sent nor flagged
        texts = outcome.texts
    job.sources[TrackKind.EN] = job.pub_en.source if job.pub_en and any(job.en_published) else "generated"
    _finish_english(job, rt, texts)


def _finish_english(job: FileJob, rt: _Runtime, texts: list[str]) -> None:
    job.en_plain = texts
    job.en = _derived(job, texts)
    job.flags += reading_speed_flags(job.native, job.en)
    marked = apply_lyric_marks(job.en, rt.opts.lyric_marks) if job.music else job.en
    write_srt(job.srt_path(TrackKind.EN, rt.opts), apply_timing_rules(marked), rt.opts.timeline_start_s)


def _stage_check(job: FileJob, rt: _Runtime) -> None:
    if not rt.opts.check or not job.en or all(job.en_published):
        return
    media = job.media
    skip = {i + 1 for i, published in enumerate(job.en_published) if published}  # 1-based numbers
    plain_caps = [Caption(c.start, c.end, t) for c, t in zip(job.native, job.plain)]
    job.flags += check_translations(
        rt.chat, rt.opts.check_llm, plain_caps, job.en_plain, skip,
        lambda done, total: rt.ui.progress(media, done, total), job.mode,
    )  # fmt: skip
    job.checked = True


def _write_report(job: FileJob, opts: RunOptions) -> None:
    assert job.lang is not None
    models = {"whisper": opts.whisper_model}
    if job.music:
        models["demucs"] = "htdemucs"
    if job.en and (job.lyrics is None or not all(job.en_published)):  # transcribed songs always get drafts
        models["translate"] = opts.llm
    if job.checked:
        models["check"] = opts.check_llm
    by_track = {TrackKind.NATIVE: job.native}
    if job.roman:
        by_track[TrackKind.ROMAN] = job.roman
    if job.en:
        by_track[TrackKind.EN] = job.en
    path = job.out_dir / f"{job.media.stem}.kanagul-report.txt"
    write_report(
        path, media_name=job.media.name, lang=job.lang, sources=job.sources, models=models,
        flags=job.flags, captions_by_track=by_track, warnings=job.warnings,
        srt_offset=format_timestamp(opts.timeline_start_s)[:8] if opts.timeline_start_s else None,
    )  # fmt: skip


def _stage_write(job: FileJob, rt: _Runtime) -> None:
    _write_report(job, rt.opts)  # the SRTs were written as each track appeared


# ------------------------------------------------------------------ runners

_Stage = tuple[str, Callable[[FileJob, _Runtime], None]]
_FIRST: list[_Stage] = [
    ("prepare", _stage_prepare),
    ("audio", _stage_audio),
    ("separate", _stage_separate),
    ("native", _stage_native),
    ("roman", _stage_roman),
]
_ENGLISH: list[_Stage] = [("english", _stage_english)]
_CHECK: list[_Stage] = [("check", _stage_check)]
_WRITE: list[_Stage] = [("write", _stage_write)]


def _cleanup(job: FileJob, rt: _Runtime) -> None:
    tmp, job.tmp = job.tmp, None
    job.energy = None
    if tmp is not None:
        try:
            tmp.cleanup()
        except OSError as e:
            rt.ui.warn(f"{job.media.name}: could not remove temporary files ({e})")


def _fail(job: FileJob, rt: _Runtime, message: str) -> None:
    job.status = "failed"
    job.message = message
    _cleanup(job, rt)
    if job.lang is not None and job.native:  # keep a record of what was produced
        job.warnings.append(f"stopped: {message}")
        try:
            _write_report(job, rt.opts)
        except OSError:
            pass


def _run_stages(job: FileJob, rt: _Runtime, stages: list[_Stage]) -> None:
    for name, fn in stages:
        if not job.alive:
            return
        rt.ui.stage(job.media, name)
        try:
            fn(job, rt)
        except Exception as e:
            _fail(job, rt, f"{name}: {e}")


def _result(job: FileJob) -> FileResult:
    return FileResult(job.media, job.status, job.lang, dict(job.sources), len(job.native), len(job.flags), job.message)


def _finish(job: FileJob, rt: _Runtime) -> FileResult:
    _cleanup(job, rt)
    result = _result(job)
    rt.ui.file_finish(result)
    return result


def _model_sizes(rt: _Runtime) -> dict[str, int]:
    if rt.opts.no_translate and not rt.opts.check:  # Ollama is not used at all
        return {}
    try:
        return rt.engines.ollama.list_models()
    except OllamaUnavailable as e:
        rt.ui.warn(f"could not list Ollama models: {e}")
        return {}


def run(inputs: list[Path], opts: RunOptions, engines: Engines, ui: UiLike) -> list[FileResult]:
    rt = _Runtime(opts, engines, ui)
    jobs = [
        FileJob(m, opts.out or m.parent, i, len(inputs)) for i, m in enumerate(inputs, start=1)
    ]
    results: list[FileResult] = []
    try:
        if needs_phased(opts, _model_sizes(rt)):
            results = _run_phased(jobs, rt)
        else:
            for job in jobs:
                ui.file_start(job.media, job.index, job.total)
                _run_stages(job, rt, _FIRST + _ENGLISH + _CHECK + _WRITE)
                results.append(_finish(job, rt))
    finally:
        rt.close_engines()
        for job in jobs:
            _cleanup(job, rt)
    return results


def _run_phased(jobs: list[FileJob], rt: _Runtime) -> list[FileResult]:
    for job in jobs:
        rt.ui.file_start(job.media, job.index, job.total)
        _run_stages(job, rt, _FIRST)
    rt.close_engines()
    for job in jobs:
        _run_stages(job, rt, _ENGLISH)
    if rt.opts.check:
        try:
            rt.engines.ollama.unload(rt.opts.llm)
        except OllamaUnavailable as e:
            rt.ui.warn(f"could not unload {rt.opts.llm}: {e}")
        rt.chat.forget(rt.opts.llm)
    for job in jobs:
        _run_stages(job, rt, _CHECK)
    for job in jobs:
        _run_stages(job, rt, _WRITE)
    return [_finish(job, rt) for job in jobs]
