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
