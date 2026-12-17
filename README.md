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

## Translation quality notes

`scripts/translation_probe.py <song.lrc> <bilingual.txt>` (dev-only) translates a sample
`.lrc` with `qwen3.5:9b` in music mode, matches each caption to a published English line
by its native text, and has `gpt-oss:20b` judge whether the meanings agree (meaning, not
wording). Lines whose lyric is already English are skipped. Output goes to the gitignored
`samples/probe/`.

Result with the shipped prompt and batch size (no tuning needed), one run per song:

| Song language | Judged lines | Same meaning |
|---|---|---|
| Japanese | 13 | 12 (92%) |
| Korean | 19 | 16 (84%) |

- The few mismatches were of three kinds: our line covering only half of a longer
  published line (a caption-splitting artefact, not a translation error), a near-synonym
  the judge treated as a change, and one line where the published English is a looser
  paraphrase than ours.
- Samples are small, and a published translation is itself an interpretation. Treat
  these as a sanity check, not a benchmark.
- Ollama sometimes fails a model load with a CUDA init error right after another model
  was unloaded. The probe waits and retries.
