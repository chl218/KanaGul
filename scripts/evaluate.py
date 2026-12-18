"""Dev-only accuracy evaluation.

This runner is not installed, but the code it drives, audio_tool.evaluate, does ship in the
package (ruling, 2026-12-17), so this script and the tests share it. It is never run by
the audio-tool command.

Usage: python scripts/evaluate.py [--samples samples] [--work DIR] [--song SUBSTRING ...] [--keep] [--published]

Runs audio-tool transcribe on each sample mp3 alone (song mode, --timeline-start 0), then audio-tool
translate on its native SRT, and scores the output SRTs against the .lrc timeline and the .txt lyrics
next to it. Prints numbers and timestamps only.
With --published, the English lines of each sample's .txt alone are given as --translation (from a
temporary file in the work folder, deleted after the run), and the share of captions that got the
correct reference English line is reported.
"""

import argparse
import sys
import tempfile
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, default=Path("samples"))
    ap.add_argument("--work", type=Path, help="work folder (default: a temporary folder)")
    ap.add_argument("--keep", action="store_true", help="keep the output SRTs and reports (default: delete after scoring)")
    ap.add_argument("--song", action="append", default=[], help="only songs whose name contains this")
    ap.add_argument("--published", action="store_true", help="give each sample's English lines as --translation and score the matching")
    args = ap.parse_args(argv)

    from audio_tool.evaluate import SONGS, format_result, meets_target, run_song
    from audio_tool.translate.ollama_client import OllamaClient

    client = OllamaClient()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        work = args.work or Path(tmp)
        for spec in SONGS:
            if args.song and not any(s.casefold() in spec.stem.casefold() for s in args.song):
                continue
            res = run_song(spec, args.samples, work, client, keep=args.keep, published=args.published)
            if res is None:
                print(f"{spec.stem}: skipped (mp3, .lrc or .txt missing)")
                continue
            results.append(res)
            print(format_result(res), flush=True)
    print("\nsong | onset | coverage | transcription | same emotion | zero distortion | imagery | natural | readable")
    for r in results:
        t = r.translation
        img = "n/a" if t.imagery_pct is None else f"{t.imagery_pct * 100:.1f}"
        print(
            f"{r.stem[:24]} | {r.onset.pct * 100:.1f} | {r.coverage.pct * 100:.1f} | {'unreliable' if not r.transcription.reliable else format(r.transcription.accuracy * 100, '.1f')} | "
            f"{t.same_emotion_pct * 100:.1f} | {t.clean_pct * 100:.1f} | {img} | {t.natural_pct * 100:.1f} | {r.readable * 100:.1f}"
        )
    if args.published:
        print("\nsong | correct line | owned captions | from file | fallback")
        for r in results:
            p = r.published
            print(f"{r.stem[:24]} | {p.pct * 100:.1f} | {p.owned}/{p.captions} | {p.from_file} | {p.fallback}")
    return 0 if results and all(meets_target(r) for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
