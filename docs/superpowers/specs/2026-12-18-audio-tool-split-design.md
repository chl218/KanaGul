# audio-tool: separate transcribe and translate tools

Date: 2026-12-18
Status: approved 2026-12-18
Later: two more tools, in [decompose-song and decompose-video](2026-12-18-decompose-tools-design.md)

"(my call)" marks a choice the user has not been asked about. Everything the
[2026-12-16 spec](2026-12-16-offline-subtitle-transcriber-design.md) says about behaviour still
holds unless this document changes it. This document replaces its commands, report names and
single-pipeline structure.

## Intent

The repo becomes a set of audio tools behind one command, `audio-tool`. Each tool has its own
folder. The first two come from splitting today's `kanagul` command:

```
audio-tool transcribe <audio files> [flags]          # native + romanized tracks
audio-tool translate <srt/lrc/txt files> [flags]     # English
audio-tool setup [--verify]
```

**Why** (our reading, not corrected by the user): translation can be run or re-run without
processing the audio again, and later tools have an obvious place to go.

## Goals

1. `transcribe` never contacts Ollama. `translate` never needs the media file, ffmpeg, a GPU
   library (torch, faster-whisper) or the downloaded Whisper and Demucs models.
2. Neither tool imports the other. The only hand-off between them is files on disk.
3. Transcribing and then translating gives the same native and romanized tracks as today. The
   English uses the same prompts, stanza groups and checks.
4. Adding a tool means adding a folder and one entry in the command line.

## Non-goals

- Improving transcription or translation quality, or changing models or thresholds.
- A combined "do both" command. A full set of tracks takes two commands.
- A standalone romanize tool. Romanization belongs to transcribe (user decision).
- New tools beyond these two, new output formats for Resolve, or a GUI.
- Renaming the repo folder or the GitHub repository.

## Anti-goals

- An English track whose caption count or times differ from the SRT it was made from.
- Silent loss: a flag, file or embedded translation that used to have an effect being ignored
  without a message.
- Shared code that becomes a back door, where `common` imports a tool.

## Approaches

| Approach | Trade-off | |
|---|---|---|
| One package with a folder per tool | One install and one dependency list. Separation is enforced by tests, not by Python. Installing for translation alone still installs PyTorch. | **Picked by the user** |
| A package per tool directly under `src` | The most literal layout, but no stronger separation, and general names like `common` can clash with other code. | Rejected |
| A separate project per tool | Translate could install without PyTorch, but there would be several project files and the pinned install would need rebuilding. | Rejected |

## Layout

```
src/audio_tool/
  cli.py          chooses the tool; setup; exit codes
  evaluate.py     dev-only scoring; may use both tools
  common/         models, srt, lrc, sources, scripts, pairing, report, progress, shared constants,
                  text helpers: wrap/unwrap, normalize_for_match, to_traditional
  transcribe/     cli, pipeline, audio, gpu, model_store, separate, whisper engine, guard,
                  segment, timing, romanize/, constants
  translate/      cli, pipeline, ollama_client, prompts and replies, match_translation,
                  check, constants
tests/unit/{common,transcribe,translate}/   plus command-line and boundary tests
```

- Allowed imports: each tool may import `common`. `common` imports neither tool. Only `cli.py` and
  `evaluate.py` may import both, and `cli.py` does so inside functions so `--help` stays fast.
- Shared code that sits in a tool's module today moves to `common`: `normalize_for_match`
  (`transcribe.py`), `wrap_text` (`segment.py`), `to_traditional` (`romanize/chinese.py`) and the
  per-file result type the progress display uses (`pipeline.py`).
- `Caption`, `TrackKind` and `FlagReason` are the types most of the code depends on (confirmed in
  the graphify graph). They move to `common` first and unchanged.
- The exact file names inside each folder are left to the builder.

## Command line

- The first word selects the tool: `transcribe`, `translate` or `setup`. This replaces the
  `--transcribe` / `--translate` form first discussed and follows the user's `audio-tool transcribe
  --help` example. An unknown first word is a usage error (exit 2) that lists the tools. After the
  tool name, flags and files may come in any order. `audio-tool --version` stays.
- A flag that belongs to the other tool is a usage error that says so, for example
  "`--llm` is a translate flag".
- Both tools accept several files, glob patterns and folders (one level). Exit codes stay as today:
  0 ok, 1 a file failed, 2 usage or setup problem, 130 interrupted.
- `audio-tool` replaces `kanagul`, with no alias (stated to the user, no objection).
- `setup` keeps checking everything: ffmpeg, the models, and Ollama. It takes only
  `--verify` and `--help`.

| Flag | transcribe | translate |
|---|---|---|
| `--music`, `--lang`, `--out`, `--overwrite`, `--quiet` | yes | yes |
| `--lyrics`, `--roman`, `--realign`, `--cantonese-style`, `--no-romaji`, `--whisper-model`, `--timeline-start` | yes | |
| `--translation`, `--llm`, `--ollama-url`, `--check`, `--check-llm`, `--lyric-marks` | | yes |

`--no-translate` is gone. Defaults do not change.

### Help screens

Requested by the user: boxed, colour-coded help for the command and for each tool.

```
$ audio-tool --help
 audio-tool 0.2.0 - offline audio and subtitle tools
 Usage: audio-tool <tool> <files...> [flags]

╭─ Tools ───────────────────────────────────────────────────────────╮
│ transcribe    Audio or video to native and romanized subtitles    │
│ translate     Subtitles or lyrics (.srt .lrc .txt) to English     │
│ setup         Download the models and check ffmpeg and Ollama     │
╰───────────────────────────────────────────────────────────────────╯
 Flags for one tool: audio-tool <tool> --help
```

- Each tool's help has its description and usage line, then one box each for required input,
  optional input files, processing options and output options, then an Examples box. `setup --help`
  needs only its description and one box. Empty boxes are left out.
- Every row gives the flag, the kind of value it takes, a short comment, and its default or choices.
- `audio-tool` with nothing after it shows the main help (exit 0). A tool with no files is a usage
  error (exit 2) that points to its `--help`.
- **Colours** (my call): tool names and flags bold cyan, values yellow, defaults dim, "required" red,
  box titles bold, borders dim. Only the terminal's own basic colours are used, so it suits light and
  dark themes. Colour never carries meaning alone.
- Drawn with `rich`, already a dependency. Colour turns off when output is piped or `NO_COLOR` is
  set, boxes fall back to plain ASCII where the console cannot show the line characters, and long
  comments wrap inside the box in narrow windows.
- The screens are built from the same flag definitions the parser uses, so help cannot drift from
  behaviour. Text is escaped before drawing, because `rich` otherwise reads `[default: ...]` as a
  colour tag and drops it (seen in a trial render).
- Help imports no model libraries, so it stays fast.

## Transcribe

Takes media files. Runs today's stages up to and including romanization, then writes the report.

- Writes `song.<lang>.srt`, `song.<lang>-<roman suffix>.srt` and `song.transcribe-report.txt`.
- Lyrics files work as today, including published romanization from `song.roman.txt`, the `.lrc`, or
  a bilingual/trilingual `song.txt`.
- It writes no English. If it finds a published English translation (`song.en.txt`, or English lines
  in the lyrics), the report says to run `translate` to use it.
- The "outputs exist" skip looks only at the tracks transcribe writes, so an old `song.ja-en.srt`
  alone does not block it.
- When `--overwrite` replaces a native SRT that has an English track beside it, it warns that the
  English is now out of date and that `translate --overwrite` will refresh it. It does not delete
  the English.

## Translate

### Inputs and outputs

The result has the same format as its input:

| Input | Output |
|---|---|
| `song.ja.srt` | `song.ja-en.srt` |
| `movie.srt` (from anywhere) | `movie.<detected lang>-en.srt` |
| `song.lrc` | `song.<lang>-en.lrc` |
| `song.txt` | `song.<lang>-en.txt` |

- The report is `song.translate-report.txt` for an SRT, and `song.lrc.translate-report.txt` or
  `song.txt.translate-report.txt` for the others, so they never overwrite each other.
- **SRT:** same caption count and the same start and end times as the input, to the millisecond.
  English wraps at 42 characters and up to 3 lines, as today.
- **LRC:** one English line per lyric line, at its time with any `[offset:]` already applied. Where a
  lyric ends before the next begins, an empty timed line marks the break. Other metadata tags are
  not copied. No wrapping.
- **TXT:** one English line per lyric line, with the blank lines between stanzas kept. No wrapping.
- A folder means the native `.srt` files directly in it. `.lrc` and `.txt` files must be named or
  matched by a pattern, because a `.txt` in a folder could be anything. Tracks these tools generated
  (`-romaji`, `-pinyin`, `-yale`, `-jyutping`, `-en`), `.en.txt`, `.roman.txt` and reports are left
  out of folders and patterns. Naming one directly is an error that explains why.
- An existing output is skipped unless `--overwrite` is given. An English input is skipped with a
  message. Text that is not UTF-8 or an SRT that cannot be parsed fails that input only.

### Language

`--lang` first, then the suffix in the name (`song.yue.srt`), then the script of the text, as lyrics
are detected today. Cantonese written in standard Chinese still needs `--lang yue` when the name
has no suffix.

### Song or speech

- `.lrc` and `.txt` are songs, matching today's rule that a lyrics file means a song (my call).
- An `.srt` is a song with `--music`, or when `song.lrc` or `song.txt` sits beside it. Otherwise it
  is speech. The report says which was used.

### Reading an SRT back

An SRT has been through wrapping and timing rules, so reading it needs care to keep goal 3:

- **Times are not adjusted again.** Lead, linger and minimum duration were applied by transcribe.
  There is no `--timeline-start` here, because the file's times already include it.
- **Stanza gap.** Lead and linger shorten every written gap by 0.55 s. For SRT input the 2.0 s stanza
  threshold is lowered by `LEAD_S + LINGER_S`, to 1.45 s, so stanzas split where they do today.
  LRC input uses 2.0 s. TXT input starts a stanza at each blank line. The 12-line maximum applies to all.
- **Line breaks are undone** before translating. Korean and English join with a space. Japanese and
  Chinese join with a space if the caption has another space (it was wrapped at spaces) or if both
  sides of the break are Latin, and otherwise with nothing.
- **Reading-speed flags** use the on-screen duration from the file, so slightly fewer captions may be
  flagged than today. TXT has no durations and gets none.

### Published English

Sources, first match wins: `--translation FILE` (single input only), `song.en.txt`, a bilingual or
trilingual `song.txt`, then English lines in `song.lrc`. For an `.lrc` or `.txt` input, its own
embedded lines are the last choice. `song` is the input's name without its language suffix.

How lines are paired depends on whether the captions are known to be lyric lines. They are when the
input is an `.lrc` or `.txt`, or when the SRT's captions equal, in order, the lines of the
`song.lrc` or `song.txt` beside it. That comparison uses normalized text with Chinese converted to
Traditional, and the SRT may stop early because transcribe drops LRC lines past the end of the audio.

- **Lyric lines:** today's rules for songs with lyrics. Files with native lines pair by native text.
  English-only files pair by line count, and a wrong count is ignored with a warning. Anything
  uncovered is translated by the model.
- **Anything else:** today's rules for transcribed songs. Draft, match by stanza, and keep the draft
  where nothing matches. Equal line counts alone are never trusted, because a coincidence would
  shift every line.

One known change: lyrics given to transcribe with `--lyrics` from another folder are not visible to
translate, so that case uses matching instead of exact pairing. Keeping the lyrics beside the SRT
avoids it, and the README will say so.

### Check, marks and models

- `--check` translates every input, unloads the translation model, then checks every input. This is
  today's phased order, now always used with `--check` (my call). Published lines are not checked.
- `--lyric-marks` applies to the SRT output of songs. For other outputs it is ignored with a warning.
- If Ollama or a needed model is missing, the run stops before doing any work (exit 2). The warning
  for a non-local `--ollama-url` stays.

### Report

Same layout as today, with the English flags, sources, models and warnings. Times are those in the
input file, and the report says so. For TXT it gives line numbers instead of times.

## Names outside the code

- Project and installed command: `audio-tool`. Package: `audio_tool`. Report headings, messages and
  temporary folder names follow.
- Model folder: `~/.cache/audio-tool/models`, overridden by `AUDIO_TOOL_HOME`. `KANAGUL_HOME` is no
  longer read. The existing 3 GB folder is moved by hand once, with the user's go-ahead, rather than
  downloaded again or handled by migration code (my call).
- The old command is removed with `uv tool uninstall kanagul`. The README covers both steps.
- `uv.lock` and `constraints.txt` are regenerated with the dependency versions unchanged.
- README is rewritten around the two tools. The 2026-12-16 spec gets a line pointing here, and the
  old plan is left as history.

## Testing

- **Before any code moves:** save today's outputs for the four sample songs (with `--music`, and
  once with lyrics beside them) and one speech file, outside the repo.
- **Same transcription:** native and romanized SRTs match the saved ones byte for byte. If today's
  code does not reproduce its own output on a second run, compare text and times and report the
  difference.
- **Same translation requests:** for the same captions, a fake Ollama client receives the same
  prompts and stanza groups from the SRT path as from today's pipeline. Real English varies between
  runs, so it is compared through `scripts/evaluate.py` scores, not text.
- **Boundaries:** one test reads every import and fails on a forbidden one. Another runs `translate`
  with a fake client in a fresh process and checks that torch, faster-whisper and demucs were not
  loaded.
- **Round trips:** SRT counts and times unchanged. Unwrapping covers Japanese, Korean, Chinese and
  mixed English. LRC breaks and offsets, and TXT blank lines, are preserved.
- **Command line:** every row of the flag table, flags in any order, unknown tools, and folder
  filtering.
- **Help:** every flag the parser accepts appears with its comment and default, piped output has no
  colour codes, and nothing breaks on a cp1252 console or at 60 columns.
- The existing 512 unit tests move with their code. A test may change only for names, or where this
  document changes behaviour.
- `evaluate.py` runs transcribe, then translate, and keeps its scores.

## Left to the builder

File names inside each folder, how the two pipelines share their small runner code, the wording of
messages, and the order of the move, as long as tests pass at each commit.
