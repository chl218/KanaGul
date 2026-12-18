# audio-tool

Offline command-line tools for songs and video audio: subtitles for DaVinci Resolve in Japanese, Korean,
Chinese (Mandarin and Cantonese) and English, and clean vocals for training voice models.

| Tool | Takes | Writes |
|---|---|---|
| `audio-tool transcribe` | audio or video | one SRT in the original script and one romanized |
| `audio-tool translate` | `.srt`, `.lrc` or `.txt` | the same file in English |
| `audio-tool decompose-song` | a song | its vocals and its music, as two `.wav` files |
| `audio-tool decompose-video` | a video | its audio, as a `.wav` file |

The tools share no state: files on disk are the only thing passed from one to the other, so you can
correct a transcription by hand before translating it, or translate subtitles from anywhere.

Everything runs on your machine: Whisper large-v3 and Demucs on the GPU, translation through
a local Ollama. Only `audio-tool setup` downloads anything.

## Install

Needs Windows 11, an NVIDIA GPU with CUDA drivers (developed on an RTX 4090 Laptop, 16 GB),
[uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe on PATH, and
[Ollama](https://ollama.com). `translate` alone needs only Ollama, and `decompose-video` only ffmpeg.

```
uv tool install . -c constraints.txt
uv tool update-shell         # once: puts uv's tool folder on PATH (open a new terminal after)
audio-tool setup
ollama pull qwen3.5:9b
ollama pull gpt-oss:20b      # only for --check
```

`-c constraints.txt` is the supported install: `uv tool install` does not read `uv.lock`, so
`constraints.txt` (exported from the lock) pins every dependency to the tested and audited
versions. torch and torchaudio still come from the PyTorch cu126 index set in `pyproject.toml`.
After changing `uv.lock`, regenerate it with
`uv export --frozen --no-dev --no-emit-project --no-hashes --format requirements-txt -o constraints.txt`
(a unit test fails while the two differ). To update an installed copy, re-run the install
line with `--force`, then run `audio-tool setup` again: it downloads only what is missing. `decompose-song`
needs this once, for its 84 MB vocals model.

`audio-tool setup` downloads the pinned Whisper and Demucs models into
`%USERPROFILE%\.cache\audio-tool\models` (or `models` inside the folder named by `AUDIO_TOOL_HOME`),
checks their SHA-256, and checks ffmpeg and Ollama. `audio-tool setup --verify` re-checks the files and
downloads nothing. Keep ffmpeg updated (`winget upgrade Gyan.FFmpeg`); old builds mis-read some
containers.

### Upgrading from kanagul

This project used to be one command called `kanagul`. Remove it, and move the models so that setup
does not download 3 GB again (PowerShell):

```
uv tool uninstall kanagul
New-Item -ItemType Directory -Force "$HOME\.cache\audio-tool"
Move-Item "$HOME\.cache\kanagul\models" "$HOME\.cache\audio-tool\models"
```

`KANAGUL_HOME` is no longer read; use `AUDIO_TOOL_HOME`. `kanagul song.mp3` is now two commands,
below, and `--no-translate` is gone because `transcribe` never translates.

## Usage

```
audio-tool transcribe "song.mp3" --music     # song.ja.srt and song.ja-romaji.srt
audio-tool translate "song.ja.srt" --music   # song.ja-en.srt
audio-tool decompose-song "song.mp3"         # song.vocals.wav and song.music.wav
audio-tool decompose-video "clip.mp4"        # clip.audio.wav
```

Help is `audio-tool --help`, and `audio-tool <tool> --help` for every flag of one tool. Files and
flags can come in any order.

More examples:

```
audio-tool transcribe "song.mp3" --realign            # re-time the .lrc lyrics against the audio
audio-tool transcribe "C:\music\album" --music        # every media file in a folder (one level)
audio-tool transcribe "*.mp3" --out subs --overwrite
audio-tool transcribe "talk.mp4" --lang ja

audio-tool translate "C:\music\album" --music         # every native .srt in a folder
audio-tool translate "*.lrc"                          # lyrics: song.ja-en.lrc
audio-tool translate "song.ja.srt" --check            # a second model flags doubtful lines
audio-tool translate "song.ja.srt" --music --lyric-marks notes   # ♪ line ♪ (or italic: <i>line</i>)

audio-tool decompose-song "C:\music\album" --out stems   # every song in a folder
audio-tool decompose-video "C:\videos"                  # every video in a folder
audio-tool decompose-song "C:\videos"                   # then split the audio of those videos
```

Outputs go next to each input, or into `--out`. Existing outputs are skipped unless you pass
`--overwrite`. Every tool shows a progress bar for the current step; `--quiet` hides it.
Exit codes: 0 ok, 1 a file failed, 2 usage or setup problem, 130 interrupted.

### What each tool writes

| Input | Output |
|---|---|
| `song.mp3` | `song.<lang>.srt`, `song.<lang>-romaji.srt` (`-pinyin` for Mandarin, `-yale` or `-jyutping` for Cantonese), `song.transcribe-report.txt` |
| `song.ja.srt` | `song.ja-en.srt`, `song.translate-report.txt` |
| `song.lrc` | `song.<lang>-en.lrc`, `song.lrc.translate-report.txt` |
| `song.txt` | `song.<lang>-en.txt`, `song.txt.translate-report.txt` |
| `song.mp3` (`decompose-song`) | `song.vocals.wav`, `song.music.wav` |
| `clip.mp4` (`decompose-video`) | `clip.audio.wav` |

The reports list every caption the tool is unsure of. The native, romanized and English SRTs have the
same number of captions and identical times. English audio gets a native track only.

If you transcribe again with `--overwrite`, an English track from before is out of date. `transcribe`
says so and leaves it alone; `audio-tool translate --overwrite` refreshes it.

### Splitting songs and videos

`decompose-song` writes 16-bit 44.1 kHz stereo:

- **Vocals are every voice in the song**, with harmonies, backing singers and reverb. For a voice model of
  one singer, pick songs or passages where only that person sings.
- The music is the song minus the vocals, so the two files add back up to the song.
- If either file would be louder than a `.wav` can hold, both are turned down by the same amount, and the
  summary says by how much. This is common with loud songs.
- If only one of the two files is there, only the missing one is made.
- In a folder it takes audio files. To split a music video, name it, or run `decompose-video` on the folder first.

`decompose-video` keeps the sample rate and channels of the video's audio. Only the first audio track is read.

The files they write are not taken for new songs when you run a tool on the same folder again:
`song.vocals.wav` and `song.music.wav` are left out while `song.mp3` (or any other audio or video called
`song`) is beside them. `transcribe` also leaves out `clip.audio.wav` while the video is beside it. Naming a
file directly always works.

A cut-off or damaged file is saved as far as it can be read, and the summary says `may be incomplete` or
`may be damaged`. Check for those before training on the result.

Two inputs that would write the same file, such as `song.mp3` and `song.flac`, do not overwrite each
other: the second one fails with a message.

### Songs and speech

Without `--music`, `transcribe` treats audio as speech (VAD, captions up to 6 s). With it, or when a
lyrics file is found, the file is a song: Demucs isolates the vocals first, the hallucination
guard drops text sung over silence, and captions can run up to 8 s.

`translate` treats `.lrc` and `.txt` files as songs. An `.srt` is a song with `--music`, or when its
`song.lrc` or `song.txt` is beside it; otherwise it is translated as speech. **Keep lyrics in the same
folder as the SRT, or pass `--music`**, because an SRT alone does not say that it was sung. This matters
after `transcribe --out subs`, which puts the SRT away from its lyrics. The summary says `as song` or
`as speech`.

`--lyric-marks none|notes|italic` (default `none`) marks each English caption of a song as a
sung line, in SRT output only. `italic` writes `<i>...</i>`; check once in Resolve that its SRT
import shows it as italics.

## Matching file names

Put these next to the media file or the SRT, named after it (case does not matter). `song` is the
name without the language, so `song.ja.srt` also finds `song.en.txt`:

| File | Used by | Meaning |
|---|---|---|
| `song.lrc` | both | lyrics with times; used as the native captions (an `.lrc` wins over a `.txt`) |
| `song.txt` | both | lyrics without times; Whisper aligns them to the audio |
| `song.roman.txt` | `transcribe` | published romanization, used instead of the generated one |
| `song.en.txt` | `translate` | published English translation, used instead of the model's |

Notes:

- A `.txt` that alternates native and English lines (a native line, then its Latin line) is split
  into lyrics and translation. A `.txt` whose blocks are native / romanization / English (3 lines
  each) is split into lyrics, romanization and translation; which Latin line is the romanization
  is decided by length (about one syllable per native character).
- When an `.lrc` is the lyrics, a `song.txt` beside it in either of those shapes still supplies
  your published lines: `transcribe` takes the romanization and `translate` the English. Lines are
  paired by their native text, so repeated choruses all get it; a line with no match is generated,
  and the report says "N of M lines matched". A `.txt` in neither shape is ignored when an `.lrc` exists.
- Precedence: `--roman` or `--translation`, then `song.roman.txt` or `song.en.txt`, then the sibling
  `song.txt`, then lines embedded in the `.lrc`.
- `transcribe` writes no English. When it finds some, its report tells you to run `audio-tool translate`.
- Without lyrics, `song.en.txt` (or `--translation`) still fills the English track: `translate`
  drafts its own translation, then matches the file's lines to the captions stanza by stanza.
  Captions the file doesn't cover keep the draft and are listed in the report as "not from the
  published translation"; the report's sources line says how many captions came from the file.
  Native lines in the file (a bilingual copy) only help the matching. A `song.roman.txt` is ignored
  without lyrics.
- Lyrics given to `transcribe` with `--lyrics` from another folder are not visible to `translate`, which
  then matches published English by stanza instead of line by line. Keep them beside the SRT to avoid that.
- Write repeats (choruses) out in full in plain lyrics; "x2" markers are not expanded.
- Files from Notepad (UTF-8 with BOM, CRLF) are fine. A file that is not UTF-8 (Shift-JIS, Big5)
  fails only that input, with a message naming the file; save it as UTF-8 and re-run.
- `--lyrics` and `--roman` (`transcribe`) and `--translation` (`translate`) give these files explicitly
  for a single input.

## When to use `--realign` and `--lang yue`

- `--realign`: the `.lrc` times are used as they are by default. Use `--realign` when they are
  off (lyrics timed for another version, or a rough hand-made `.lrc`). The line count stays the
  same; only the times change.
- `--lang yue`: Cantonese. Detection can label Cantonese speech as Mandarin, and sung Cantonese
  is often written in standard Chinese with no Cantonese-only characters, so ask for Cantonese
  explicitly with `--lang yue`. Its roman track is Yale by default; `--cantonese-style jyutping`
  gives Jyutping instead. Chinese text is always written Traditional (OpenCC `s2twp` for
  Mandarin, `s2hk` for Cantonese), including text taken from an `.lrc`. `translate` reads the language
  from the name (`song.yue.srt`), so it needs `--lang yue` only for names without one.
- `--lang ja` / `ko` / `en` skips language detection, which is worth doing for mixed-language or
  very short audio.

## Importing into DaVinci Resolve

1. A Resolve timeline starts at 01:00:00:00, so `transcribe` adds `--timeline-start` (default
   `01:00:00`) to every SRT time; its report's times stay relative to the audio. `translate` keeps the
   times it is given. If your timeline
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

On a fresh Windows machine, `uv tool install . -c constraints.txt` needs the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++"). The Japanese dependency `mojimoji` 0.0.13 (pulled in by
cutlet) has pre-built wheels only for Python 3.7 to 3.12, and this project needs 3.13 or newer, so
it is compiled from source during install.

## Romanization libraries

- **Chinese:**
  - `opencc` 1.4.x (official wheels for Windows and Python 3.13) converts to Traditional with
    the `s2twp` and `s2hk` configurations.
  - `pypinyin` gives Mandarin pinyin with tone marks, one syllable per character.
  - `pycantonese` gives Cantonese Jyutping, which audio-tool turns into Yale (macron for tone 1,
    `h` for the low register). Its data ships inside the package, so it needs no download.
  - Characters with no reading stay as they are and are flagged in the report.
- **Japanese:** cutlet + fugashi + unidic-lite (modified Hepburn, with macrons added by audio-tool).
- **Korean:** an in-repo rule set (`src/audio_tool/transcribe/romanize/korean_rules.py`) applies the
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
torchaudio has no 2.13 Windows build, so 2.11.0+cu126 is used (audio-tool needs only what Demucs does).

## Vocal separation

- **Separator:** `demucs` 4.1.0 from PyPI (Meta's package; it resolves cleanly against
  Python 3.13 and the CUDA torch 2.13 build, so no fork is needed). On Intel macOS the
  lock falls back to demucs 4.0.1, because 4.1.0 needs numpy < 2 there; that platform is
  not supported anyway.
- Only the model code (`demucs.htdemucs`, `demucs.apply`) is used. `demucs.pretrained`
  downloads from the internet and is never called. audio-tool loads its pinned
  checkpoints (SHA-256 checked) from the model store
  with `torch.load(weights_only=True)`, allowlisting only `HTDemucs`, `fractions.Fraction`
  (its `segment` argument) and the numpy scalar / float64 dtype entries that rebuild the
  numbers in the checkpoints' saved metrics. It never uses `weights_only=False`.
- Two models, both from Meta's Demucs:

  | Model | Used by | Why |
  |---|---|---|
  | `htdemucs` (`955717e8-8726e21a.th`) | `transcribe` | its captions and thresholds were tuned with it |
  | `htdemucs_ft-vocals` (`04573f0d-f3cf25b2.th`) | `decompose-song` | cleaner vocals; it is the one model of the `htdemucs_ft` set that makes the vocals, so the other three are not needed |

  Demucs' code is MIT licensed. No licence was found for its trained models, so check before using
  them, or a voice model trained on their output, commercially. The rights to the songs are separate again.
- Separation streams the input in 5-minute blocks (with 10 s of context each side), and
  Demucs runs its own ~8 s chunks on the GPU, so memory does not grow with the length.
  Measured on the RTX 4090 Laptop: about 550 MB peak VRAM, 30 s of audio in about 1 s, and a
  1 h file in about 75 s with a host peak working set of about 2.9 GB. `decompose-song` takes about 7 s
  for a 4-minute song.

## Translation quality notes

Songs are translated by stanza (a vocal gap of 2 s or more, or a blank line in a `.txt`, starts one;
at most 12 captions),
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
