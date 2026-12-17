# kanagul

Offline Python CLI that makes SRT subtitle tracks (native, romanized, English) from songs.

Work in progress.

## Prerequisites

On a fresh Windows machine, `uv tool install .` may need the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++"). The Japanese dependency `mojimoji` (pulled in by
cutlet) ships only as source and is compiled during install.

## Romanization libraries

- **Japanese:** cutlet + fugashi + unidic-lite (modified Hepburn, with macrons added by kanagul).
- **Korean:** an in-repo rule set (`src/kanagul/romanize/korean_rules.py`) applies the
  pronunciation changes (liaison, nasalization, palatalization, ㅎ aspiration and dropping,
  ㄹ nasalization and lateralization), then a Revised Romanization table. It needs no extra
  dependency. Candidates tried first and rejected:
  - `korean-romanizer` 0.28.0: wrong output for 같이, 감사합니다 and 국물 (gati, gamsahapnida,
    gukmul), and it is GPLv3.
  - `g2pk2` 0.0.3: not offline. It downloads the NLTK `cmudict` corpus on import and
    pip-installs `python-mecab-ko` the first time it is used.

## Vocal separation

- **Separator:** `demucs` 4.1.0 from PyPI (Meta's package; it resolves cleanly against
  Python 3.13 and the CUDA torch 2.11 build, so no fork is needed). On Intel macOS the
  lock falls back to demucs 4.0.1, because 4.1.0 needs numpy < 2 there; that platform is
  not supported anyway.
- Only the model code (`demucs.htdemucs`, `demucs.apply`) is used. `demucs.pretrained`
  downloads from the internet and is never called. kanagul loads the pinned
  `htdemucs` checkpoint (`955717e8-8726e21a.th`, SHA-256 checked) from the model store
  with `torch.load(weights_only=True)`, allowlisting only `HTDemucs`, `fractions.Fraction`
  (its `segment` argument) and the numpy scalar / float64 dtype entries that rebuild the
  numbers in the checkpoint's saved metrics. It never uses `weights_only=False`.
- Separation streams the input in 5-minute blocks (with 10 s of context each side), and
  Demucs runs its own ~8 s chunks on the GPU, so memory does not grow with the length.
  Measured on the RTX 4090 Laptop: about 550 MB peak VRAM, 30 s of audio in about 1 s, and a
  1 h file in about 75 s with a host peak working set of about 2.9 GB.

## Translation quality notes

`scripts/translation_probe.py <song.lrc> <bilingual.txt>` (dev-only) translates a sample
`.lrc` with `qwen3.5:9b` in music mode, matches each caption to a published English line
by its native text, and has `gpt-oss:20b` judge whether the meanings agree (meaning, not
wording). Lines whose lyric is already English are skipped. Output goes to the gitignored
`samples/probe/`.

Result with the shipped prompt and batch size (no tuning needed), one run per song, judged
with a symmetric rule (our line must not omit or contradict the published meaning; extra
published text that belongs to a neighbouring line, and wording or style, are not differences):

| Song language | Captions | Match exact / fuzzy / none | English-lyric skipped | Judged n | Same meaning |
|---|---|---|---|---|---|
| Japanese | 32 | 18 / 13 / 1 | 12 | 13 | 12 (92%) |
| Korean | 51 | 3 / 44 / 4 | 2 | 19 | 16 (84%) |

- n is small, Blue's pairing is mostly fuzzy (the .lrc splits lines differently from the
  published pairs), and the margin is thin: one more mismatch would put Blue under 80%.
  Treat these as a sanity check, not a benchmark.
- Remaining mismatches: one dropped nuance (a question turned into a statement), one
  near-synonym verb that shifts the sense slightly, and units where our line covers only
  part of a longer published line, so the judge sees an omission or a change of subject.
  The last kind is a matching artefact, not a translation error.
- At least one Korean mismatch (the first unit) is a judge or matching artefact: the judge
  flagged extra published text that belongs to the next caption, which its own rule says is
  not a difference. Applied consistently, Korean would be about 17/19 (89%). Of the Korean
  mismatches, one is a real but minor wording shift (a near-synonym verb).
- The judge (gpt-oss:20b, one run per song) is noisy, so the numbers are indicative, not
  precise.
- A per-caption first attempt scored lower because of line-splitting differences; discarded.
- Ollama sometimes fails a model load with a CUDA init error right after another model
  was unloaded. The probe waits and retries.
