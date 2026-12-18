"""Command line entry point: `audio-tool <inputs...>` and `audio-tool setup`.

Heavy imports (torch, faster-whisper, huggingface_hub) stay inside functions, so
`audio-tool --help` is fast. Runs force Hugging Face offline mode before any of them
is imported; only `audio-tool setup` (without --verify) may use the network.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from audio_tool import __version__
from audio_tool.transcribe import model_store
from audio_tool.transcribe.config import DEFAULT_TIMELINE_START, DEFAULT_WHISPER
from audio_tool.translate.config import DEFAULT_CHECK_LLM, DEFAULT_LLM, DEFAULT_OLLAMA_URL
from audio_tool.translate.ollama_client import OllamaUnavailable
from audio_tool.common.progress import Ui
from audio_tool.common.sources import InputError, expand_inputs, find_sidecars
from audio_tool.common.srt import parse_timeline_start

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
_SETUP_HINT = "run 'audio-tool setup'"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WHISPER_MANIFEST_PREFIX = "whisper-"
_WHISPER = "whisper-large-v3"
_DEMUCS = "htdemucs"
_SETUP_ERRORS = (model_store.ModelCorrupt, model_store.ModelMissing, ValueError, httpx.HTTPError, OSError)
_LANGS = ["auto", "en", "ja", "ko", "zh", "yue"]


class UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # argparse would sys.exit(2); main() returns 2 instead
        raise UsageError(message)


def _make_streams_safe() -> None:
    """Never crash on file names the console encoding cannot show (cp1252 vs 宇多田)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def _eprint(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ parsing


def _run_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="audio-tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Offline subtitle maker: native, romanized and English SRT tracks from "
        "songs and video audio. Run 'audio-tool setup' once to download the models.",
        epilog="audio-tool setup [--verify]   download the Whisper and Demucs models and check\n"
        "                               ffmpeg and Ollama (--verify re-checks the files instead)\n"
        "An input file or folder named setup is given as ./setup.",
    )
    p.add_argument("--version", action="store_true", help="print the version and exit")
    p.add_argument("inputs", nargs="*", help="media files, glob patterns and/or folders")
    p.add_argument("--music", action="store_true", help="song mode: vocal separation, no VAD, sung-line captions")
    p.add_argument("--lyrics", metavar="FILE", help="lyrics (.txt or .lrc) for a single input; implies --music")
    p.add_argument("--translation", metavar="FILE", help="published English translation for a single input (works with or without lyrics)")
    p.add_argument("--roman", metavar="FILE", help="published romanization for a single input")
    p.add_argument("--realign", action="store_true", help="re-time .lrc lyrics against the audio instead of using its times")
    p.add_argument("--check", action="store_true", help="flag translation mismatches with a second model")
    p.add_argument("--check-llm", metavar="MODEL", default=DEFAULT_CHECK_LLM, help="default %(default)s")
    p.add_argument("--lang", choices=_LANGS, default="auto", help="default auto (applies to every input in the run)")
    p.add_argument("--cantonese-style", choices=["yale", "jyutping"], default="yale", help="default %(default)s")
    p.add_argument("--out", metavar="DIR", help="default: next to each input file")
    p.add_argument("--no-romaji", action="store_true", help="skip the romanization track")
    p.add_argument("--no-translate", action="store_true", help="skip the English track")
    p.add_argument("--llm", metavar="MODEL", default=DEFAULT_LLM, help="default %(default)s")
    p.add_argument("--ollama-url", metavar="URL", default=DEFAULT_OLLAMA_URL, help="default %(default)s")
    p.add_argument("--whisper-model", metavar="NAME", default=DEFAULT_WHISPER, help="default %(default)s")
    p.add_argument("--overwrite", action="store_true", help="replace existing outputs (otherwise skip that input)")
    p.add_argument("--timeline-start", metavar="TIMECODE", default=DEFAULT_TIMELINE_START,
                   help="Resolve timeline start added to every SRT time, HH:MM:SS[.mmm] or 0 (default %(default)s)")
    p.add_argument("--lyric-marks", choices=["none", "notes", "italic"], default="none",
                   help="mark sung English lines of songs: notes = \u266a text \u266a, italic = <i>text</i> (default %(default)s)")
    p.add_argument("--quiet", action="store_true", help="hide progress bars; keep warnings and errors")
    return p


def _setup_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="audio-tool setup", description="Download the models and check ffmpeg and Ollama.")
    p.add_argument("--verify", action="store_true", help="re-check the SHA-256 of the downloaded files; download nothing")
    return p


def _is_local_url(url: str) -> bool:
    try:
        host = urlparse(url).hostname
    except ValueError:
        return False
    return host is not None and host.lower() in _LOCAL_HOSTS


# ------------------------------------------------------------------ checks


def _model_present(name: str) -> bool:
    """Cheap preflight: every file of the model exists. The SHA-256 check happens once,
    in the engine constructor (model_store.ensure_present), not here."""
    folder = model_store.model_path(name)
    return all((folder / rel).is_file() for rel in model_store.MANIFESTS[name].files)


def _ollama_client(url: str):
    from audio_tool.translate.ollama_client import OllamaClient

    return OllamaClient(base_url=url)


def _has_model(installed: dict[str, int], name: str) -> bool:
    return name in installed or (":" not in name and f"{name}:latest" in installed)


def _ffmpeg_problem() -> str | None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        return f"{' and '.join(missing)} not found on PATH. Install ffmpeg (e.g. 'winget install Gyan.FFmpeg') and reopen the terminal."
    return None


def _music_possible(args: argparse.Namespace, inputs: list[Path]) -> bool:
    return bool(args.music or args.lyrics or any(find_sidecars(m).lyrics for m in inputs))


def _ollama_needed_models(args: argparse.Namespace) -> list[str]:
    return ([] if args.no_translate else [args.llm]) + ([args.check_llm] if args.check else [])


def _check_ollama(url: str, models: list[str]) -> str | None:
    if not models:
        return None
    try:
        installed = _ollama_client(url).list_models()
    except OllamaUnavailable:
        return f"Ollama is not running at {url}. Start it, or use --no-translate to skip the English track."
    for model in models:
        if not _has_model(installed, model):
            return f"Ollama does not have the model {model}. Install it with: ollama pull {model}"
    return None


# ------------------------------------------------------------------ engines


def _hinted(factory, failures: list[Exception]):
    """Wrap an engine constructor (which hashes the model once).

    A missing or corrupt model is remembered: later files re-raise the same error
    without hashing 3 GB again, and `failures` lets main() exit 2. The message
    always tells the user to run `audio-tool setup`.
    """
    remembered: list[Exception] = []

    def build():
        if remembered:
            raise remembered[0]
        try:
            return factory()
        except (model_store.ModelMissing, model_store.ModelCorrupt) as e:
            message = str(e)
            if "audio-tool setup" not in message:
                message = f"{message}. Repair the model files: {_SETUP_HINT}"
            error = type(e)(message)
            remembered.append(error)
            failures.append(error)
            raise error from e

    return build


def _build_engines(ollama_url: str, failures: list[Exception] | None = None):
    failures = [] if failures is None else failures
    from audio_tool.transcribe import audio
    from audio_tool.pipeline import Engines

    def transcriber():
        from audio_tool.transcribe.engine import Transcriber

        return Transcriber()

    def separator():
        from audio_tool.transcribe.separate import VocalSeparator

        return VocalSeparator()

    def energy(path: Path):
        from audio_tool.transcribe.separate import VocalEnergy

        return VocalEnergy(path)  # callable as (start, end) -> dBFS, and has onsets()

    from audio_tool.translate.ollama_client import OllamaClient

    return Engines(
        transcriber_factory=_hinted(transcriber, failures),
        separator_factory=_hinted(separator, failures),
        energy_factory=energy,
        ollama=OllamaClient(base_url=ollama_url),
        audio=audio,
        sleep=time.sleep,
    )


# ------------------------------------------------------------------ run


def _run(argv: list[str]) -> int:
    args = _run_parser().parse_args(argv)
    if args.version:
        print(f"audio-tool {__version__}")
        return EXIT_OK
    if not args.inputs:
        raise UsageError("no inputs given (try 'audio-tool --help')")
    if f"{_WHISPER_MANIFEST_PREFIX}{args.whisper_model}" not in model_store.MANIFESTS:
        known = ", ".join(n[len(_WHISPER_MANIFEST_PREFIX):] for n in model_store.MANIFESTS if n.startswith(_WHISPER_MANIFEST_PREFIX))
        raise UsageError(f"unknown --whisper-model '{args.whisper_model}' (available: {known})")
    try:
        timeline_start = parse_timeline_start(args.timeline_start)
    except ValueError as e:
        raise UsageError(f"--timeline-start: {e}") from e
    explicit = [(flag, getattr(args, dest)) for flag, dest in (("--lyrics", "lyrics"), ("--translation", "translation"), ("--roman", "roman"))]
    explicit = [(flag, Path(v)) for flag, v in explicit if v]
    for flag, path in explicit:
        if len(args.inputs) != 1:
            raise UsageError(f"{flag} works with exactly one input file")
        if not path.is_file():
            raise UsageError(f"{flag} file not found: {path}")
    try:
        inputs = expand_inputs(args.inputs)
    except InputError as e:
        raise UsageError(str(e)) from e
    if explicit and len(inputs) != 1:
        raise UsageError(f"{explicit[0][0]} works with exactly one input file")
    if not inputs:
        raise UsageError("no media files found in the inputs")

    if not _is_local_url(args.ollama_url):
        _eprint(f"warning: --ollama-url {args.ollama_url} is not local; your transcripts and lyrics will leave the machine.")
    os.environ["HF_HUB_OFFLINE"] = "1"  # before anything imports faster-whisper or huggingface_hub

    problem = _ffmpeg_problem()
    if problem:
        _eprint(f"error: {problem}")
        return EXIT_USAGE
    needed = [f"{_WHISPER_MANIFEST_PREFIX}{args.whisper_model}"] + ([_DEMUCS] if _music_possible(args, inputs) else [])
    for name in needed:
        if not _model_present(name):
            _eprint(f"error: model '{name}' is missing; {_SETUP_HINT}")
            return EXIT_USAGE
    problem = _check_ollama(args.ollama_url, _ollama_needed_models(args))
    if problem:
        _eprint(f"error: {problem}")
        return EXIT_USAGE

    from audio_tool import pipeline

    opts = pipeline.RunOptions(
        music=args.music,
        lyrics=Path(args.lyrics) if args.lyrics else None,
        translation=Path(args.translation) if args.translation else None,
        roman=Path(args.roman) if args.roman else None,
        realign=args.realign,
        check=args.check,
        check_llm=args.check_llm,
        lang=None if args.lang == "auto" else args.lang,
        cantonese_style=args.cantonese_style,
        out=Path(args.out) if args.out else None,
        no_romaji=args.no_romaji,
        no_translate=args.no_translate,
        llm=args.llm,
        ollama_url=args.ollama_url,
        whisper_model=args.whisper_model,
        overwrite=args.overwrite,
        quiet=args.quiet,
        lyric_marks=args.lyric_marks,
        timeline_start_s=timeline_start,
    )
    ui = Ui(quiet=args.quiet)
    started = time.monotonic()
    model_failures: list[Exception] = []
    try:
        results = pipeline.run(inputs, opts, _build_engines(args.ollama_url, model_failures), ui)
    except KeyboardInterrupt:
        ui.close()
        _eprint("interrupted")
        return EXIT_INTERRUPTED
    finally:
        ui.close()
    ui.summary(results, time.monotonic() - started)
    if model_failures:  # a missing or corrupt model is a setup problem, not a bad input
        _eprint(f"error: {model_failures[0]}")
        return EXIT_USAGE
    return EXIT_FAILED if any(r.status == "failed" for r in results) else EXIT_OK


# ------------------------------------------------------------------ setup


def _download_progress(name: str):
    last = [-1]

    def report(done: int, total: int) -> None:
        if total:
            pct = done * 100 // total // 10 * 10
            if pct != last[0]:
                last[0] = pct
                print(f"  {name}: {pct}%", flush=True)

    return report


def _setup(args: argparse.Namespace) -> int:
    problems = 0
    problem = _ffmpeg_problem()
    if problem:
        _eprint(f"error: {problem}")
        problems += 1
    else:
        print("ffmpeg: ok")

    if args.verify:
        os.environ["HF_HUB_OFFLINE"] = "1"
    for name in model_store.MANIFESTS:
        try:
            bad = model_store.verify(name)  # hashes the model once
            if bad and args.verify:
                _eprint(f"error: {name}: missing or failed SHA-256: {', '.join(bad)}; {_SETUP_HINT}")
                problems += 1
            elif bad:
                print(f"{name}: downloading (pinned revision, SHA-256 checked)...", flush=True)
                model_store.download(name, _download_progress(name))
                print(f"{name}: ok")
            else:
                print(f"{name}: ok")
        except _SETUP_ERRORS as e:
            _eprint(f"error: {name}: {e}")
            problems += 1

    url = DEFAULT_OLLAMA_URL
    try:
        installed = _ollama_client(url).list_models()
    except OllamaUnavailable:
        _eprint(f"error: Ollama is not running at {url}. Install and start it from https://ollama.com")
        problems += 1
    else:
        if _has_model(installed, DEFAULT_LLM):
            print(f"ollama {DEFAULT_LLM}: ok")
        else:
            _eprint(f"error: Ollama does not have {DEFAULT_LLM}. Install it with: ollama pull {DEFAULT_LLM}")
            problems += 1
        if _has_model(installed, DEFAULT_CHECK_LLM):
            print(f"ollama {DEFAULT_CHECK_LLM}: ok")
        else:
            print(f"notice: {DEFAULT_CHECK_LLM} is only needed for --check. Install it with: ollama pull {DEFAULT_CHECK_LLM}")
    return EXIT_USAGE if problems else EXIT_OK


# ------------------------------------------------------------------ entry


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _make_streams_safe()
    try:
        # "setup" is always the subcommand; a file or folder named setup is given as ./setup.
        if argv and argv[0] == "setup":
            return _setup(_setup_parser().parse_args(argv[1:]))
        return _run(argv)
    except UsageError as e:
        _eprint(f"audio-tool: error: {e}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        _eprint("interrupted")
        return EXIT_INTERRUPTED
