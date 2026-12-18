"""Runs one job per input file and writes its files safely. Used by the decompose tools."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from audio_tool.common.progress import SavedResult, UiLike


@contextmanager
def finished_file(target: Path) -> Iterator[Path]:
    """Yield a temporary path beside `target`; it becomes `target` only if the block completes.

    On any exception, also Ctrl+C, it is removed and an older `target` is left as it was.
    """
    part = target.with_name(f".{target.name}.part")
    try:
        yield part
        os.replace(part, target)
    except BaseException:
        with suppress(OSError):
            part.unlink(missing_ok=True)
        raise


def _key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _names(paths: list[Path]) -> str:
    return " and ".join(p.name for p in paths)


def run_batch(
    inputs: list[Path],
    *,
    out: Path | None,
    overwrite: bool,
    names: Callable[[Path], list[str]],
    work: Callable[[Path, list[Path]], str],
    ui: UiLike,
) -> list[SavedResult]:
    """Make the files `names(media)` for every input, beside it or in `out`.

    `work(media, targets)` writes the targets that are still to be made and returns a message for
    the summary, or "". An exception from it fails that file only.
    """
    given = {_key(m) for m in inputs}
    claimed: dict[str, Path] = {}  # output -> the input that makes it

    def outputs(media: Path) -> list[Path]:
        return [(out or media.parent) / name for name in names(media)]

    def one(media: Path) -> SavedResult:
        targets = outputs(media)
        for t in targets:
            if _key(t) in claimed:
                return SavedResult(media, "failed", [], f"{t.name} is already made from {claimed[_key(t)].name}")
        if overwrite:
            for t in targets:
                if _key(t) in given:
                    return SavedResult(media, "failed", [], f"{t.name} is also an input and would be replaced")
        kept = [] if overwrite else [t for t in targets if t.exists()]
        if len(kept) == len(targets):
            verb = "exists" if len(kept) == 1 else "exist"
            return SavedResult(media, "skipped", [], f"{_names(kept)} {verb}; use --overwrite")
        todo = [t for t in targets if t not in kept]
        try:
            todo[0].parent.mkdir(parents=True, exist_ok=True)
            message = work(media, todo)
        except Exception as e:
            return SavedResult(media, "failed", [], str(e) or type(e).__name__)
        notes = [message, f"kept {_names(kept)}" if kept else ""]
        return SavedResult(media, "ok", todo, "; ".join(n for n in notes if n))

    results = []
    for index, media in enumerate(inputs, start=1):
        ui.file_start(media, index, len(inputs))
        result = one(media)
        if result.status != "failed":  # a failed input leaves its names to a later one
            claimed.update({_key(t): media for t in outputs(media)})
        results.append(result)
        ui.file_finish(results[-1])
    return results
