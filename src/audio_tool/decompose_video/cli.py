"""`audio-tool decompose-video`: video files to their audio."""

from __future__ import annotations

import time
from pathlib import Path

from audio_tool.common.cli_support import (
    EXIT_FAILED,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    INPUT,
    OUTPUT,
    ToolParser,
    UsageError,
    eprint,
)
from audio_tool.common.preflight import ffmpeg_problem
from audio_tool.common.progress import Ui
from audio_tool.common.sources import VIDEO_INPUTS, InputError, expand_inputs


def build_parser() -> ToolParser:
    p = ToolParser(
        prog="audio-tool decompose-video",
        description="Saves the audio of each video as a 16-bit .wav with the video's own sample rate and channels: "
        "clip.mp4 gives clip.audio.wav. Only the first audio track is read.",
        examples=[
            "audio-tool decompose-video clip.mp4",
            "audio-tool decompose-video videos/ --out audio",
        ],
    )
    g = p.add_argument_group(INPUT)
    g.add_argument("files", nargs="*", help="Video files, patterns such as *.mp4, or folders")
    g = p.add_argument_group(OUTPUT)
    g.add_argument("--out", metavar="DIR", help="Where to write  [default: next to each input]")
    g.add_argument("--overwrite", action="store_true", help="Replace existing files instead of skipping that input")
    g.add_argument("--quiet", action="store_true", help="Hide progress bars; keep warnings and errors")
    p.add_help_flag(g)
    return p


def _inputs(files: list[str]) -> list[Path]:
    if not files:
        raise UsageError("no files given (try 'audio-tool decompose-video --help')")
    try:
        inputs = expand_inputs(files, VIDEO_INPUTS)
    except InputError as e:
        raise UsageError(str(e)) from e
    if not inputs:
        raise UsageError("no video files found in the inputs")
    return inputs


def run(argv: list[str]) -> int:
    args = build_parser().parse_intermixed_args(argv)
    inputs = _inputs(args.files)
    problem = ffmpeg_problem()
    if problem:
        eprint(f"error: {problem}")
        return EXIT_USAGE

    from audio_tool.decompose_video import pipeline

    ui = Ui(quiet=args.quiet)
    started = time.monotonic()
    try:
        results = pipeline.run(inputs, out=Path(args.out) if args.out else None, overwrite=args.overwrite, ui=ui)
    except KeyboardInterrupt:
        ui.close()
        eprint("interrupted")
        return EXIT_INTERRUPTED
    finally:
        ui.close()
    ui.saved_summary(results, time.monotonic() - started)
    return EXIT_FAILED if any(r.status == "failed" for r in results) else EXIT_OK
