# kanagul

Offline Python CLI that makes SRT subtitle tracks (native, romanized, English) from songs
and video audio, for import into DaVinci Resolve. Japanese, Korean, Chinese (Mandarin and
Cantonese) and English are supported (English audio gets a native track only).

Everything runs on your machine: Whisper large-v3 and Demucs on the GPU, translation through
a local Ollama. Only `kanagul setup` downloads anything.

## Install

Needs Windows 11, an NVIDIA GPU with CUDA drivers (developed on an RTX 4090 Laptop, 16 GB),
[uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe on PATH, and
[Ollama](https://ollama.com).

```
uv tool install . -c constraints.txt
uv tool update-shell         # once: puts uv's tool folder on PATH (open a new terminal after)
kanagul setup
ollama pull qwen3.5:9b
ollama pull gpt-oss:20b      # only for --check
```

`-c constraints.txt` is the supported install: `uv tool install` does not read `uv.lock`, so
`constraints.txt` (exported from the lock) pins every dependency to the tested and audited
versions. torch and torchaudio still come from the PyTorch cu126 index set in `pyproject.toml`.
After changing `uv.lock`, regenerate it with
`uv export --frozen --no-dev --no-emit-project --no-hashes --format requirements-txt -o constraints.txt`
(a unit test fails while the two differ). To update an installed copy, re-run the install
line with `--force`.

`kanagul setup` downloads the pinned Whisper and Demucs models into
`%USERPROFILE%\.cache\kanagul\models` (override with `KANAGUL_HOME`), checks their SHA-256,
and checks ffmpeg and Ollama. `kanagul setup --verify` re-checks the files and downloads nothing.
`setup` as the first word is always this command; to transcribe a file or folder named `setup`,
write it as `./setup`.
Keep ffmpeg updated (`winget upgrade Gyan.FFmpeg`); old builds mis-read some containers.

## Usage

```
kanagul "song.mp3"                          # transcribe, romanize, translate
kanagul "song.mp3" --music                  # song mode: vocal separation, sung-line captions
kanagul "song.mp3" --realign                # re-time the .lrc lyrics against the audio
kanagul "C:\music\album"                   # every media file in a folder (one level)
kanagul "*.mp3" --out subs --overwrite
kanagul "song.mp3" --check                  # second model flags translation mismatches
kanagul "song.mp3" --music --lyric-marks notes   # English track as ♪ line ♪ (or italic: <i>line</i>)
kanagul "talk.mp4" --lang ja --no-translate
```

`--lyric-marks none|notes|italic` (default `none`) marks each English caption of a song as a
sung line, at write time and on the English track only. `italic` writes `<i>...</i>`; check
once in Resolve that its SRT import shows it as italics.

Outputs go next to each input (or into `--out`): `<stem>.<lang>.srt`, `<stem>.<lang>-romaji.srt`
(`-pinyin` for Mandarin, `-yale` or `-jyutping` for Cantonese) and `<stem>.<lang>-en.srt`, plus
`<stem>.kanagul-report.txt`, which lists every caption kanagul is unsure of. All three SRTs have
the same number of captions and identical timestamps. Existing outputs are skipped unless you pass
`--overwrite`. Run `kanagul --help` for every option. Exit codes: 0 ok, 1 a file failed, 2 usage
or setup problem, 130 interrupted.

Without `--music`, audio is treated as speech (VAD, captions up to 6 s). With it, or when a
lyrics file is found, the file is a song: Demucs isolates the vocals first, the hallucination
guard drops text sung over silence, and captions can run up to 8 s.

## Matching file names

Put these next to the media file, named after it (case does not matter):

| File | Meaning |
|---|---|
| `song.lrc` | lyrics with times; used as the native captions (an `.lrc` wins over a `.txt`) |
| `song.txt` | lyrics without times; Whisper aligns them to the audio |
| `song.en.txt` | published English translation, used instead of the model's |
| `song.roman.txt` | published romanization, used instead of the generated one |

Notes:

- A `.txt` that alternates native and English lines (a native line, then its Latin line) is split
  into lyrics and translation. A `.txt` whose blocks are native / romanization / English (3 lines
  each) is split into lyrics, romanization and translation; which Latin line is the romanization
  is decided by length (about one syllable per native character).
- When an `.lrc` is the lyrics, a `song.txt` beside it in either of those shapes still supplies
  your published English (and romanization for the 3-line form). Lines are paired to the `.lrc`
  by their native text, so repeated choruses all get it; an `.lrc` line with no match is generated,
  and the report says "N of M lines matched". Precedence: `song.en.txt` / `song.roman.txt` (or
  `--translation` / `--roman`), then the sibling `song.txt`, then lines embedded in the `.lrc`.
  A `.txt` in neither shape is ignored when an `.lrc` exists.
- Without lyrics, `song.en.txt` (or `--translation`) still fills the English track: kanagul
  transcribes and romanizes from the audio, drafts its own translation, then matches the file's
  lines to the captions stanza by stanza. Captions the file doesn't cover keep the draft and are
  listed in the report as "not from the published translation"; the report's sources line says
  how many captions came from the file. Native lines in the file (a bilingual copy) only help the
  matching. A `song.roman.txt` is ignored without lyrics.
- Write repeats (choruses) out in full in plain lyrics; kanagul does not expand "x2" markers.
- Files from Notepad (UTF-8 with BOM, CRLF) are fine. A file that is not UTF-8 (Shift-JIS, Big5)
  fails only that input, with a message naming the file; save it as UTF-8 and re-run.
- `--lyrics`, `--translation` and `--roman` give these files explicitly for a single input.

## When to use `--realign` and `--lang yue`

- `--realign`: the `.lrc` times are used as they are by default. Use `--realign` when they are
  off (lyrics timed for another version, or a rough hand-made `.lrc`). The line count stays the
  same; only the times change.
- `--lang yue`: Cantonese. Detection can label Cantonese speech as Mandarin, and sung Cantonese
  is often written in standard Chinese with no Cantonese-only characters, so ask for Cantonese
  explicitly with `--lang yue`. Its roman track is Yale by default; `--cantonese-style jyutping`
  gives Jyutping instead. Chinese text is always written Traditional (OpenCC `s2twp` for
  Mandarin, `s2hk` for Cantonese), including text taken from an `.lrc`.
- `--lang ja` / `ko` / `en` skips language detection, which is worth doing for mixed-language or
  very short audio.

## Importing into DaVinci Resolve

1. A Resolve timeline starts at 01:00:00:00, so kanagul adds `--timeline-start` (default
   `01:00:00`) to every SRT time; the report's times stay relative to the audio. If your timeline
   starts elsewhere, pass the matching `HH:MM:SS[.mmm]`; `--timeline-start 0` writes zero-based
   SRTs. Frame timecodes (`HH:MM:SS:FF`) are refused because the frame rate is unknown: give
   seconds instead.
2. Import each SRT into the Media Pool (File > Import > Media), then right-click it and choose
   "Insert Selected Subtitles to Timeline Using Timecode". Do this once per SRT so the native,
   romanized and English lines are separate tracks that can be styled and toggled separately.
3. In each track's subtitle style choose a font that covers CJK (for example Yu Gothic, Malgun
   Gothic or Microsoft JhengHei); the default font shows boxes instead of Japanese or Korean.

The SRTs are UTF-8 without a BOM. If Resolve shows garbled CJK text, report it: the plan is to
switch to a BOM then.

## Prerequisites

On a fresh Windows machine, `uv tool install . -c constraints.txt` may need the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++"). The Japanese dependency `mojimoji` (pulled in by
cutlet) ships only as source and is compiled during install.

## Romanization libraries

- **Chinese:**
  - `opencc` 1.4.x (official wheels for Windows and Python 3.13) converts to Traditional with
    the `s2twp` and `s2hk` configurations.
  - `pypinyin` gives Mandarin pinyin with tone marks, one syllable per character.
  - `pycantonese` gives Cantonese Jyutping, which kanagul turns into Yale (macron for tone 1,
    `h` for the low register). Its data ships inside the package, so it needs no download.
  - Characters with no reading stay as they are and are flagged in the report.
- **Japanese:** cutlet + fugashi + unidic-lite (modified Hepburn, with macrons added by kanagul).
- **Korean:** an in-repo rule set (`src/kanagul/romanize/korean_rules.py`) applies the
  pronunciation changes (liaison, nasalization, palatalization, ㅎ aspiration and dropping,
  ㄹ nasalization and lateralization), then a Revised Romanization table. It needs no extra
  dependency. Candidates tried first and rejected:
  - `korean-romanizer` 0.28.0: wrong output for 같이, 감사합니다 and 국물 (gati, gamsahapnida,
    gukmul), and it is GPLv3.
  - `g2pk2` 0.0.3: not offline. It downloads the NLTK `cmudict` corpus on import and
    pip-installs `python-mecab-ko` the first time it is used.

## PyTorch build

torch 2.13.0+cu126 from the PyTorch cu126 index (CUDA 12.x, so CTranslate2 finds the cuBLAS 12 and
cuDNN 9 DLLs in torch/lib). 2.13 is the first release that fixes PYSEC-2025-194. There is no
cu128 or cu129 build of torch 2.13 for Windows, and cu130 would ship cuBLAS 13 and break Whisper.
torchaudio has no 2.13 Windows build, so 2.11.0+cu126 is used (kanagul needs only what Demucs does).

## Vocal separation

- **Separator:** `demucs` 4.1.0 from PyPI (Meta's package; it resolves cleanly against
  Python 3.13 and the CUDA torch 2.13 build, so no fork is needed). On Intel macOS the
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

Songs are translated by stanza (a vocal gap of 2 s or more starts one, at most 12 captions),
after a whole-song pass that records the story, the perspective and notes on idioms. Replies
are requested as structured JSON with exactly one item per line, validated by item number; a
missing item is retried once inside its stanza. English captions above 20 characters per
second are flagged `reading speed` in the report, and `--check` also flags perspective changes
and stiff English.

`scripts/translation_probe.py <song.lrc> <bilingual.txt>` (dev-only) translates a sample
`.lrc` with `qwen3.5:9b` in music mode, matches each caption to a published English line
by its native text, and has `gpt-oss:20b` judge whether the meanings agree (meaning, not
wording). Lines whose lyric is already English are skipped. Output goes to the gitignored
`samples/probe/`.

The table below is historical: it was measured with the earlier per-batch prompt, before
songs were translated by stanza with a whole-song meaning pass, and it has not been re-run
with the shipped prompt. The current numbers come from `scripts/evaluate.py` (dev-only, needs
`samples/`): on the four sample songs, 36-75 % of lines keep the same meaning and emotion,
against the 95 % target. Where exact English matters, give a published translation with
`--translation`. One run per song, judged with a symmetric rule (our line must not omit or
contradict the published meaning; extra published text that belongs to a neighbouring line,
and wording or style, are not differences):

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
