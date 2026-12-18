# audio-tool Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the single `kanagul` command into `audio-tool`, with independent `transcribe` and `translate` tools and boxed, coloured help.

**Architecture:** One package, `src/audio_tool/`, with `common/`, `transcribe/` and `translate/`. Files on disk are the only hand-off between tools. Code is renamed first, moved second and split third, so the tests pass at every commit. Recorded baselines prove that behaviour did not change.

**Tech Stack:** Python 3.13, uv, argparse, rich, httpx (Ollama), faster-whisper, stable-ts, Demucs, pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-audio-tool-split-design.md`. Where it is silent, `2026-12-16-offline-subtitle-transcriber-design.md` applies.

## Global Constraints

- `common` imports neither tool; neither tool imports the other. Only `audio_tool/cli.py` and `audio_tool/evaluate.py` may import both.
- `translate` must not load torch, faster-whisper or demucs, and needs no media file, ffmpeg or downloaded model. `transcribe` never contacts Ollama.
- Transcription and translation thresholds, prompts, models and flag defaults keep their current values.
- Dependency versions do not change. Only the project's own entry may change in `uv.lock`.
- Exit codes: 0 ok, 1 a file failed, 2 usage or setup problem, 130 interrupted.
- SRTs: UTF-8 without BOM, CRLF, numbered from 1.
- Model folder: `~/.cache/audio-tool/models`, or `$AUDIO_TOOL_HOME/models`. `KANAGUL_HOME` is not read.
- Work on branch `audio-tool`. Never commit anything from `samples/` or the baselines: the lyrics are copyrighted. Test data in the repo is invented.
- Existing tests change only for names, or where the spec changes behaviour.
- Leave the user's uncommitted `.gitignore` edit alone, and commit by path.

## Review Focus

1. **SRT captions with no words** (empty, `♪`, numbers only): kept as they are, never sent to the model, caption count unchanged. Pinned in Task 6.
2. **SRTs made by other programs** (BOM, LF endings, position data after the end time): read normally. Pinned in Task 4.
3. **SRTs kept away from their lyrics**, as after `transcribe --out subs`: the song is treated as speech unless `--music` is given, so the summary must say `as speech` or `as song`. Pinned in Task 6.
4. **Overlapping or out-of-order captions:** output keeps the input's order and times. Pinned in Task 6.
5. **Names with extra dots or unusual case** (`BIGBANG.-.Blue.ko.srt`, `song.JA.srt`, `my.trip-en.srt`): only a real final language suffix is removed, and only real generated tracks are refused. Pinned in Task 4.

## File Structure

```
src/audio_tool/
  __init__.py  cli.py  evaluate.py
  common/      models config scripts srt lrc sources naming text pairing report progress cli_support help
  transcribe/  cli pipeline config audio gpu model_store separate engine guard segment timing romanize/
  translate/   cli pipeline config ollama_client translator match_translation check documents published
tests/
  fakes.py  fixtures/translate_requests.json
  unit/        test_cli test_boundaries test_audit test_evaluate test_translation_probe
  unit/common/  unit/transcribe/  unit/translate/  gpu/
```

There are no `__init__.py` files under `tests/`, so test file names must be unique across folders (for example `test_translate_pipeline.py`). `pyproject.toml` gets `pythonpath = ["tests"]` so tests can import `fakes`.

---

### Task 1: Record today's behaviour

**Files:**
- Create: `tests/unit/test_request_golden.py`, `tests/fixtures/translate_requests.json`
- Create outside the repo: `%USERPROFILE%\audio-tool-baseline\`

**Interfaces:**
- Produces: the fixture, a JSON object of `case name -> {"files": {name: text}, "lang": str, "music": bool, "srt": str, "requests": [{"model", "system", "user", "temperature", "schema"}], "english": [str]}`. `files` holds the lyrics and translation files beside the media; `srt` is the native SRT the old pipeline wrote; `english` is the English SRT's caption texts.

- [ ] **Step 1: Create the branch and commit the two documents**

```bash
git switch -c audio-tool
git add -- docs/superpowers/specs/2026-12-18-audio-tool-split-design.md docs/superpowers/plans/2026-12-18-audio-tool-split.md
git commit -m "Spec and plan: audio-tool with separate transcribe and translate tools" -- docs/superpowers/specs/2026-12-18-audio-tool-split-design.md docs/superpowers/plans/2026-12-18-audio-tool-split.md
```

- [ ] **Step 2: Write the recording test**

`test_requests_match_the_fixture` runs the current `kanagul.pipeline.run` with the fakes from `test_pipeline.py` and a chat client that records every call. It writes the fixture when `UPDATE_GOLDEN=1` and compares otherwise. All text is invented. Cases:

| Case | Must contain |
|---|---|
| `ja_song` | music; vocal gaps of 1.98, 2.00 and 3.00 s; one line over 16 characters without spaces; one line with two or more English words that wraps; a repeated chorus line |
| `ko_speech` | speech; 25 captions, so there are two batches; one caption that wraps |
| `zh_song_published` | music; `song.en.txt` with a different line count from the captions |
| `ja_lrc_partial` | `song.lrc` plus a bilingual `song.txt` that covers only some lines |
| `ja_lrc_by_count` | `song.lrc` plus an English-only `song.en.txt` with the same line count: no requests |

- [ ] **Step 3: Record, then compare**

Run: `UPDATE_GOLDEN=1 uv run pytest tests/unit/test_request_golden.py -q`, then the same without the variable (Bash).
Expected: both pass. Check in the fixture that the 1.98 s gap does not start a stanza and the 2.00 s gap does.

- [ ] **Step 4: Save real outputs with the current code**

Needs the GPU and Ollama. Under `%USERPROFILE%\audio-tool-baseline\`, use copies of the samples, never `samples/` itself:

| Folder | Input | Command |
|---|---|---|
| `music1`, `music2` | four mp3s alone | `uv run kanagul <folder>\in --music --no-translate --out <folder>\out` |
| `lyrics` | four mp3s with their `.lrc` and `.txt` | `uv run kanagul <folder>\in --no-translate --out <folder>\out` |
| `speech` | First Love mp3 alone (there is no speech sample; this exercises the speech path) | `uv run kanagul <folder>\in --lang ja --no-translate --out <folder>\out` |

Run the Cantonese song (`Jacky.Cheung...`) separately with `--lang yue` in every set. Also save `uv run python scripts/evaluate.py` output as `evaluate.txt`.

- [ ] **Step 5: Check whether today's code repeats itself**

Compare the `.srt` files in `music1\out` and `music2\out` byte for byte. Write the result to `baseline.md` in the baseline folder. If they differ, Task 10 compares text and times instead and reports the differences.

- [ ] **Step 6: Commit** the test and fixture: `Record translation requests before the split`.

---

### Task 2: Rename the package to audio_tool

**Files:**
- Move: `src/kanagul/` to `src/audio_tool/`
- Modify: `pyproject.toml`, `uv.lock`, every import in `src`, `scripts` and `tests`, user-facing strings

**Interfaces:**
- Produces: package `audio_tool`, command `audio-tool = "audio_tool.cli:main"`, version `0.2.0`, `config.models_dir()` using `AUDIO_TOOL_HOME`.

- [ ] **Step 1: Change the name tests first** in `test_cli_stub.py`:

```python
assert capsys.readouterr().out.strip() == "audio-tool 0.2.0"
# with AUDIO_TOOL_HOME=tmp_path
assert config.models_dir() == tmp_path / "models"
# with AUDIO_TOOL_HOME unset and KANAGUL_HOME set to tmp_path
assert config.models_dir() == Path.home() / ".cache" / "audio-tool" / "models"
```

- [ ] **Step 2: Run** `uv run pytest tests/unit/test_cli_stub.py -q`. Expected: FAIL.

- [ ] **Step 3: Rename.** `git mv` the package, then update imports, project name, script entry, version, argparse names, messages (`run 'audio-tool setup'`), the temporary folder prefix (`audio-tool-`) and the first line of reports. Leave the `.kanagul-report.txt` file name for Tasks 6 and 7. Add `pythonpath = ["tests"]`.

- [ ] **Step 4: Update the lock** with `uv lock`, then `git diff uv.lock`. Expected: only the project's own name and version change. Run `uv sync`. `constraints.txt` must need no change.

- [ ] **Step 5: Run** `uv run pytest -q`, and `git grep -il kanagul -- src scripts tests pyproject.toml`. Expected: all pass. Remaining matches are only the report file name and the `KANAGUL_HOME` test.

- [ ] **Step 6: Commit** `Rename the package to audio_tool and the command to audio-tool`.

- [ ] **Step 7: Leave the downloaded models where they are.** The installed `kanagul` command still uses them. Until Task 10, every run that needs the models sets `AUDIO_TOOL_HOME` to `C:/Users/Jack/.cache/kanagul`. Check with `AUDIO_TOOL_HOME=C:/Users/Jack/.cache/kanagul uv run audio-tool setup --verify`. Expected: both models `ok`.

---

### Task 3: Put every module in its folder

**Files:**
- Move: see the table
- Create: `tests/unit/test_boundaries.py`, `tests/fakes.py`

**Interfaces:**
- Produces: the module paths below, with function names and signatures unchanged. `common/text.py` holds `wrap_text`, `normalize_for_match`, `to_traditional` and `is_latin_char` (was `segment._is_latin`). `common/progress.py` also holds `FileResult` and `UiLike`.

| Folder | From |
|---|---|
| `common/` | `models`, `scripts`, `srt`, `lrc`, `sources`, `pairing`, `report`, `progress` |
| `transcribe/` | `audio`, `gpu`, `model_store`, `separate`, `guard`, `segment`, `timing`, `romanize/`; `transcribe.py` becomes `engine.py` |
| `translate/` | `ollama_client`, `match_translation`, `check`; `translate.py` becomes `translator.py` |
| root for now | `cli`, `pipeline`, `evaluate` |

Constants move from `config.py` to the folder that uses them:
- `common/config.py`: `MAX_CHARS_LATIN`, `MAX_LINES_DERIVED`, `MIN_CAPTION_S`, `MAX_CAPTION_MUSIC_S`, `LRC_BREAK_MERGE_S`, `LEAD_S`, `LINGER_S`
- `translate/config.py`: `TRANSLATE_BATCH`, `STANZA_*`, `MAX_CPS`, `TRANSLATION_FAILED`, `MATCH_*`, `DEFAULT_LLM`, `DEFAULT_CHECK_LLM`, `DEFAULT_OLLAMA_URL`, `PHASED_MODEL_BYTES` (deleted in Task 7)
- `transcribe/config.py`: everything else, including `models_dir()`

- [ ] **Step 1: Write the boundary tests**

```python
def test_tools_do_not_import_each_other():
    assert forbidden_imports() == []

def test_translate_loads_no_audio_libraries():
    # fresh process: import every module under audio_tool.translate, then
    assert {"torch", "faster_whisper", "stable_whisper", "demucs"}.isdisjoint(loaded)
```

`forbidden_imports() -> list[str]` walks each file's syntax tree, including imports inside functions, and returns `"<file>:<line> imports <module>"`. Files directly under `audio_tool/` may import anything.

- [ ] **Step 2: Run them.** Expected: FAIL, because the folders do not exist.
- [ ] **Step 3: Move the modules, split the constants, and move the shared helpers.** Move tests into matching folders, and the `Fake*` classes from `test_pipeline.py` into `tests/fakes.py`. Keep `test_audit.py` where it is, since it finds the repo root by depth.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass, including the golden test.
- [ ] **Step 5: Commit** `Split modules into common, transcribe and translate`.

---

### Task 4: Shared file helpers

**Files:**
- Create: `common/naming.py`
- Modify: `common/sources.py`, `common/srt.py`, `common/lrc.py`, `common/text.py`, `common/report.py`
- Test: `tests/unit/common/test_naming.py` and the existing tests for the others

**Interfaces:**
- Produces:

```python
# naming.py
def split_lang_suffix(stem: str) -> tuple[str, Lang | None]
def is_generated(path: Path) -> bool
# sources.py
@dataclass(frozen=True)
class InputRules:
    what: str                                  # for messages, e.g. "media files"
    problem: Callable[[Path], str | None]      # a file named directly: why it is refused, or None
    in_pattern: Callable[[Path], bool]
    in_folder: Callable[[Path], bool]
def is_media(p: Path) -> bool
MEDIA_INPUTS: InputRules                       # named: anything; pattern and folder: is_media (today's rules)
def expand_inputs(args: list[str], rules: InputRules) -> list[Path]
def text_blocks(path: Path) -> list[list[str]] # non-empty lines grouped by blank lines
def find_sidecars(base: Path) -> Sidecars      # unchanged; base is any "<folder>/<name>.<ext>"
# text.py
def unwrap_text(text: str, lang: Lang) -> str
# lrc.py
def render_lrc(lines: list[LrcLine]) -> str    # LF endings, [mm:ss.xx]
# report.py: write_report gains keyword arguments
#   tool: str, time_label: Callable[[float], str] = format_timestamp, time_note: str | None = None
```

`time_note` replaces `srt_offset` and is the report's second line when set.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("stem, expected", [
    ("song.ja", ("song", "ja")), ("song.JA", ("song", "ja")), ("BIGBANG.-.Blue.ko", ("BIGBANG.-.Blue", "ko")),
    ("movie", ("movie", None)), ("my.trip-en", ("my.trip-en", None)), ("ja", ("ja", None)),
])
def test_split_lang_suffix(stem, expected):
    assert split_lang_suffix(stem) == expected

@pytest.mark.parametrize("name, generated", [
    ("song.ja-romaji.srt", True), ("song.yue-jyutping.srt", True), ("song.ja-en.lrc", True), ("song.en.txt", True),
    ("song.roman.txt", True), ("song.translate-report.txt", True), ("song.kanagul-report.txt", True),
    ("song.ja.srt", False), ("song.en.srt", False), ("my.trip-en.srt", False), ("song.txt", False),
])
def test_is_generated(name, generated):
    assert is_generated(Path(name)) is generated

@pytest.mark.parametrize("wrapped, lang, expected", [
    ("君の声が\n聞こえる", "ja", "君の声が聞こえる"), ("tell me\nwhy", "ja", "tell me why"),
    ("夜の I need\nあなた", "ja", "夜の I need あなた"), ("너의 목소리가\n들려", "ko", "너의 목소리가 들려"),
    ("我聽到\n你的聲音", "zh", "我聽到你的聲音"), ("one line", "ja", "one line"),
])
def test_unwrap_text(wrapped, lang, expected):
    assert unwrap_text(wrapped, lang) == expected

def test_parse_srt_accepts_other_programs_files():
    text = "\ufeff1\n00:00:01,000 --> 00:00:02,500  X1:10 X2:20 Y1:5 Y2:9\nこんにちは\n"
    assert parse_srt(text) == [Caption(1.0, 2.5, "こんにちは")]

def test_render_lrc_marks_breaks():
    lines = [LrcLine(1.0, 3.0, "One"), LrcLine(5.0, 6.0, "Two"), LrcLine(6.0, 8.0, "Three")]
    assert render_lrc(lines) == "[00:01.00]One\n[00:03.00]\n[00:05.00]Two\n[00:06.00]Three\n"
```

Also test: a named file with a `problem` raises `InputError` containing the file name and that text; a pattern drops refused files silently and raises `InputError` only if nothing is left; a folder uses `in_folder`; a report with `time_label=lambda t: f"line {t:.0f}"` prints `line 3` for a flag at 3.0.

- [ ] **Step 2: Run** `uv run pytest tests/unit/common -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Unwrap rule: Korean and English join with a space; Japanese and Chinese join with a space if the caption has any other space, or if both characters at the break pass `is_latin_char`, and otherwise with nothing. `split_bilingual_txt` and `split_trilingual_txt` use `text_blocks`. Existing callers pass `MEDIA_INPUTS`.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `Shared helpers for file names, unwrapping, LRC output and reports`.

---

### Task 5: Read and write translate documents

**Files:**
- Create: `translate/documents.py`
- Modify: `translate/translator.py`, `translate/check.py`, `translate/match_translation.py`
- Test: `tests/unit/translate/test_documents.py`

**Interfaces:**
- Consumes: Task 4 helpers.
- Produces:

```python
@dataclass
class Document:
    path: Path
    base: Path                      # "<folder>/<name without language suffix>.srt": the key for find_sidecars
    fmt: Literal["srt", "lrc", "txt"]
    lang: Lang
    music: bool
    captions: list[Caption]         # native text on one line
    stanza_gap: float
    lyric_lines: bool
    lyric_total: int                # lines in the lyrics, which can exceed len(captions); 0 if not lyric_lines
    embedded: list[str | None] | None   # this file's own English, one entry per caption
    stanza_sizes: list[int]         # txt only
    warnings: list[str]

def read_document(path: Path, *, lang: Lang | None, music: bool) -> Document
def output_path(doc: Document, out: Path | None) -> Path
def report_path(doc: Document, out: Path | None) -> Path
def write_document(doc: Document, english: list[str], path: Path, lyric_marks: str) -> None
def time_label(doc: Document) -> Callable[[float], str]
```

`plan_groups`, `translate_captions`, `match_published` and `check_translations` each gain a last keyword argument `stanza_gap: float = STANZA_GAP_S`.

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_srt_stanza_gap_matches_raw_gap` | raw gaps of 1.98 and 2.00 s, written by the timing rules and read back, group the same way as the raw captions do at 2.0. Use the fixture's `ja_song` SRT, because translate tests may not import `transcribe` |
| `test_language_order` | `--lang` beats the name, the name beats the text; `song.yue.srt` with no Cantonese-only characters is `yue` |
| `test_song_or_speech` | `.lrc` and `.txt` are songs; `.srt` is speech, or a song with `music=True` or with `song.lrc` or `song.txt` beside it |
| `test_lyric_lines_detected` | true when an SRT equals the lyrics beside it, including Simplified lyrics with a Traditional SRT, and an SRT that stops before the `.lrc` does; false when one line differs, and false when an SRT stops before a `.txt` does |
| `test_txt_blank_lines_are_stanzas` | native lines a, b, blank, c group as `[[0, 1], [2]]`, and the same lyrics in bilingual pairs group the same |
| `test_srt_round_trip` | count and timing lines are identical to the input, including hour-offset times |
| `test_lrc_round_trip` | times have `[offset:]` applied and breaks are kept |
| `test_txt_round_trip` | blank lines between stanzas are kept |
| `test_output_names` | the four rows of the spec's output table, and the three report names |
| `test_bad_files` | non-UTF-8 text and a broken SRT raise an error that names the file |

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - SRT `stanza_gap = STANZA_GAP_S - LEAD_S - LINGER_S - 0.001`. The last millisecond covers SRT rounding. Others use `STANZA_GAP_S`.
  - TXT captions use a position instead of a time, with `start == end`: each lyric line adds 1 and each blank-line break adds 1 more, so a break is a gap of 2.0. `time_label` turns a position into `line N`, the Nth lyric line. Zero length means no reading-speed flags.
  - Chinese `.lrc` and `.txt` text goes through `to_traditional`, as transcribe does today. SRT text does not.
  - SRT English is wrapped with `wrap_text(text, MAX_CHARS_LATIN, MAX_LINES_DERIVED)`. Lyric marks apply only to SRT songs.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass, with the golden test unchanged.
- [ ] **Step 5: Commit** `Translate: read and write SRT, LRC and TXT documents`.

---

### Task 6: Translate pipeline

**Files:**
- Create: `translate/published.py`, `translate/pipeline.py`
- Test: `tests/unit/translate/test_published.py`, `test_translate_pipeline.py`, `test_translate_golden.py`

**Interfaces:**
- Consumes: `Document` and its functions, `FileResult`, `UiLike`, `write_report`.
- Produces:

```python
# published.py
@dataclass
class Published:
    lines: list[str]
    natives: dict[int, str]             # index into lines -> native text
    name: str
    per_caption: list[str | None] | None = None   # already one entry per lyric line

def find_published(doc: Document, translation: Path | None) -> Published | None
def pair_lyric_lines(doc: Document, pub: Published) -> tuple[list[str | None] | None, Flag | None]
    # English per caption, or None with a PUBLISHED_IGNORED flag

# pipeline.py
@dataclass
class TranslateOptions:
    music: bool = False
    lang: Lang | None = None
    translation: Path | None = None
    out: Path | None = None
    overwrite: bool = False
    llm: str = DEFAULT_LLM
    check: bool = False
    check_llm: str = DEFAULT_CHECK_LLM
    lyric_marks: Literal["none", "notes", "italic"] = "none"

def run(inputs: list[Path], opts: TranslateOptions, client: ChatClientWithSizes, ui: UiLike,
        sleep: Callable[[float], None] = time.sleep) -> list[FileResult]
```

- [ ] **Step 1: Write the golden test.** For each fixture case, write `files` and the SRT into a folder, run `pipeline.run` with `lang` and `music` from the fixture, and assert:

```python
assert recorded_requests == case["requests"]
assert english_texts(out) == case["english"]
assert timing_lines(out) == timing_lines(native)
```

- [ ] **Step 2: Write the behaviour tests.** Copy the English, published, check, retry and lyric-mark tests from `test_pipeline.py` (the originals go in Task 7), starting each from an SRT. Add:

| Test | Asserts |
|---|---|
| `test_published_precedence` | `translation`, then `song.en.txt`, then bilingual `song.txt`, then `song.lrc`, then embedded |
| `test_equal_counts_are_not_trusted_for_transcribed_songs` | no lyrics beside the SRT and equal counts: matching requests are made |
| `test_wrong_count_for_lyrics_is_ignored_with_warning` | the model translates everything; the report has `published file ignored` |
| `test_captions_without_words_pass_through` | `""`, `♪` and `123` are unchanged, absent from every request, and the count is kept |
| `test_out_of_order_captions_keep_order_and_times` | timing lines equal the input's |
| `test_summary_says_song_or_speech` | `FileResult.message` is `as song` or `as speech` for ok files |
| `test_check_runs_after_all_translations` | event order: translate A, translate B, unload, check A, check B |
| `test_english_input_is_skipped` | status `skipped`, with a message |
| `test_existing_output_is_skipped_without_overwrite` | no requests made |
| `test_one_bad_file_does_not_stop_the_batch` | `failed`, then `ok` |
| `test_lyric_marks_on_lrc_warn` | output unmarked; one warning |
| `test_report_contents` | tool name, input file name, song or speech, `Times below are those in the input file.`, and `line N` labels for TXT |

- [ ] **Step 3: Run the three files.** Expected: FAIL.
- [ ] **Step 4: Implement.** Decisions:
  - Stages: `read`, `english`, `check`, `write`. The output is written at the end of `english`; the report in `write`, or on failure once there is output to report on.
  - Lyric-line documents use `per_caption` as it is, pair by `pair_by_native` when there are native lines, and otherwise by count against `doc.lyric_total`. Other documents use drafts plus `match_published`.
  - Captions with no letters are passed as `known` text. They do not count as published, and the check skips them.
  - Copy `_SwitchRetry` here unchanged; Task 7 deletes the original. Keep the sources wording `published (u/n captions from <name>)`, because `evaluate.py` reads it.
- [ ] **Step 5: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 6: Commit** `Translate pipeline for SRT, LRC and TXT files`.

---

### Task 7: Transcribe pipeline and the new command line

The old pipeline cannot lose its English stages while the old command still offers them, so both change together.

**Files:**
- Move: `pipeline.py` to `transcribe/pipeline.py`
- Create: `common/cli_support.py`, `transcribe/cli.py`, `translate/cli.py`
- Modify: `cli.py`, and `evaluate.py` only as far as its imports need
- Delete: `tests/unit/test_request_golden.py` (its fixture stays, used by Tasks 5 and 6)
- Test: `tests/unit/test_cli.py`, `transcribe/test_transcribe_pipeline.py`, `transcribe/test_transcribe_cli.py`, `translate/test_translate_cli.py`

**Interfaces:**
- Consumes: `translate.pipeline.run`, `TranslateOptions`, `InputRules`, `is_generated`.
- Produces:

```python
# common/cli_support.py
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
class UsageError(Exception)
class ToolParser(argparse.ArgumentParser)      # error() raises UsageError; allow_abbrev=False
# transcribe/cli.py and translate/cli.py
def build_parser() -> ToolParser
def run(argv: list[str]) -> int
# cli.py
@dataclass(frozen=True)
class Tool:
    name: str
    summary: str
    module: str
TOOLS: tuple[Tool, ...]                        # transcribe, translate
def main(argv: list[str] | None = None) -> int
```

Parsers use argument groups titled exactly `Input (required)`, `Optional input`, `Processing` and `Output`; Task 8 draws them. Flags go to the tools as in the spec's table.

- [ ] **Step 1: Write the failing command tests**

```python
@pytest.mark.parametrize("tool, flag, owner", [
    ("transcribe", "--llm", "translate"), ("transcribe", "--check", "translate"),
    ("translate", "--realign", "transcribe"), ("translate", "--timeline-start", "transcribe"),
])
def test_flag_of_the_other_tool(tool, flag, owner, capsys):
    assert main([tool, "x", flag]) == 2
    assert f"{flag} is a {owner} flag" in capsys.readouterr().err
```

Also: every row of the flag table is accepted by its tool; files and flags mix in any order; an unknown first word (including a bare `song.mp3` and `--transcribe`) exits 2 and lists the tools; a tool with no files exits 2 and mentions `--help`; `translate` runs with ffmpeg and both models missing; `transcribe` runs with Ollama down; a missing Ollama model exits 2 before any work; naming `song.ja-en.srt` exits 2 with the reason; a folder gives `translate` only native `.srt` files, while `*.lrc` finds lyrics; `--translation` with two inputs exits 2. Existing setup tests keep passing.

- [ ] **Step 2: Write the failing transcribe tests**

| Test | Asserts |
|---|---|
| `test_writes_no_english` | outputs are native, roman and `song.transcribe-report.txt` only |
| `test_published_english_is_mentioned` | with `song.en.txt`, or English inside the lyrics, the report says to run `audio-tool translate` |
| `test_old_english_alone_does_not_skip` | only `song.ja-en.srt` exists: status `ok` |
| `test_overwrite_warns_about_stale_english` | the warning names `song.ja-en.srt` and `translate --overwrite`; the file is unchanged |

- [ ] **Step 3: Run them.** Expected: FAIL.
- [ ] **Step 4: Implement.** In the pipeline, remove the English and check stages, phased mode, `_SwitchRetry` and the Ollama engine, plus their options and their tests in `test_pipeline.py`. Keep the roman half of `_sibling_text_lines` and `_read_lyrics`. `existing_outputs` matches only the native and roman suffixes. Look for the other tool's flags before parsing, stopping at `--`, and parse with `parse_intermixed_args`. Setup stays in the root `cli.py`.
- [ ] **Step 5: Run** `uv run pytest -q`. Expected: all pass, including `test_importing_cli_does_not_import_torch`. The `run_song` tests replace `cli.main` with a fake, so they still pass; real evaluation runs are broken until Task 9.
- [ ] **Step 6: Commit** `audio-tool transcribe and audio-tool translate as separate commands`.

---

### Task 8: Help screens

**Files:**
- Create: `common/help.py`
- Modify: `common/cli_support.py`, `cli.py`, both tool `cli.py` files
- Test: `tests/unit/common/test_help.py`

**Interfaces:**
- Consumes: `ToolParser`, `build_parser`, `TOOLS`.
- Produces:

```python
def render_tool_help(parser: argparse.ArgumentParser, examples: Sequence[str], console: Console) -> None
def render_main_help(tools: Sequence[tuple[str, str]], version: str, console: Console) -> None   # (name, summary)
```

`ToolParser` gains `examples: list[str]`, and its `print_help` calls `render_tool_help`. `setup` uses `ToolParser` too.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("tool", ["transcribe", "translate"])
def test_help_shows_every_flag_with_a_comment_and_default(tool):
    text = help_text(tool, width=100)          # helper: renders to a string
    for action in flags(tool):                 # helper: the parser's optional arguments
        assert action.help and action.option_strings[-1] in text
        if action.default not in (None, False, argparse.SUPPRESS):
            assert f"[default: {action.default}]" in text
```

Also: `main([])` and `main(["--help"])` return 0 and list transcribe, translate and setup with their comments; each tool's `--help` and `setup --help` return 0; captured output has no `\x1b`; a forced-colour console does emit colour, and `NO_COLOR` removes it; a cp1252 stream does not crash and shows `+`, `-` and `|` borders; at 60 columns no line is longer than 60; showing help in a fresh process does not import torch.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** One `rich` `Panel` per non-empty argument group in the parser's order, then Examples. Put all text in `rich.text.Text` objects, never markup strings, so `[default: ...]` survives. Styles: tool names and flags `bold cyan`, values `yellow`, defaults `dim`, "required" `red`, titles `bold`, borders `dim`. Choices are listed in the comment. Defaults that argparse stores as `None` are written in the comment, for example `--out`: `Where to write  [default: next to each input]`. Tool summaries:
  - transcribe: `Audio or video to native and romanized subtitles`
  - translate: `Subtitles or lyrics (.srt .lrc .txt) to English`
  - setup: `Download the models and check ffmpeg and Ollama`
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Look at it.** Run `uv run audio-tool --help` and both tools' `--help`, and compare with the spec's sketch.
- [ ] **Step 6: Commit** `Boxed, colour-coded help for audio-tool and each tool`.

---

### Task 9: Evaluation, scripts and GPU tests

**Files:**
- Modify: `src/audio_tool/evaluate.py`, `scripts/evaluate.py`, `scripts/translation_probe.py`, `tests/unit/test_evaluate.py`, `tests/gpu/*.py`

**Interfaces:**
- Consumes: `cli.main(["transcribe", ...])` and `cli.main(["translate", ...])`.
- Produces: `run_song` with its signature and scores unchanged.

- [ ] **Step 1: Change the `run_song` tests** to expect two calls, in this order:

```python
["transcribe", mp3, "--music", "--out", out, "--timeline-start", "0", "--quiet", *extra]
["translate", f"{out}/{stem}.{lang}.srt", "--music", "--out", out, "--quiet", *extra]   # plus --translation FILE
```

Add `test_run_song_skips_translate_when_transcribe_fails`: one call, and the result carries its exit code. Retried and published counts come from `<stem>.translate-report.txt`.

- [ ] **Step 2: Run** `uv run pytest tests/unit/test_evaluate.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement,** then update the GPU tests to run the two commands. In the offline test, both commands must pass with only local connections allowed.
- [ ] **Step 4: Run** `uv run pytest -q`, then `uv run pytest -m "gpu or ollama or e2e" -v`. Expected: unit tests pass. Compare any accuracy failure with the baseline `evaluate.txt`, since translation scores were already below target; only a new failure is a regression.
- [ ] **Step 5: Commit** `Evaluation and GPU tests run transcribe, then translate`.

---

### Task 10: Prove nothing changed, then document and install

**Files:**
- Modify: `README.md`, `docs/superpowers/specs/2026-12-16-offline-subtitle-transcriber-design.md`

- [ ] **Step 1: Compare transcriptions.** Repeat Task 1 Step 4 with `uv run audio-tool transcribe` (no `--no-translate`) into new `out-new` folders. Compare every native and romanized SRT with the baseline. Expected: identical bytes, or identical text and times if Task 1 found that the old code does not repeat itself. Any other difference stops the plan.
- [ ] **Step 2: Compare translations.** Run `uv run python scripts/evaluate.py` and compare with the baseline `evaluate.txt`. The model and the judge vary between runs, so report the two sets side by side. If a song's meaning score drops by more than 10 points, run that song once more before calling it a regression.
- [ ] **Step 3: Rewrite the README** around the two tools: install, moving the model folder, `uv tool uninstall kanagul`, the two-command workflow, help, matching files, report names, and Resolve import. Say to keep lyrics beside the SRT or pass `--music`, and why. Keep the sections on PyTorch, romanization and vocal separation, with names updated. Check each flag against `--help`.
- [ ] **Step 4: Add a line under the old spec's status** pointing to the new spec for commands, report names and structure.
- [ ] **Step 5: Run** `uv run pytest -q` and `git grep -il kanagul -- src scripts tests pyproject.toml README.md constraints.txt`. Expected: all pass. Matches are only the old report name in `naming.py` and its test, the `KANAGUL_HOME` test and the README's upgrade notes.
- [ ] **Step 6: Commit** `README and old spec point to audio-tool`.
- [ ] **Step 7: Switch over, after asking the user once.** Show both model paths. With their yes: if `~/.cache/audio-tool/models` already exists, stop and report it; otherwise move `~/.cache/kanagul/models` there, run `uv tool uninstall kanagul` and `uv tool install . -c constraints.txt`, then run `audio-tool --help` and `audio-tool setup --verify` in a new terminal without `AUDIO_TOOL_HOME`. Expected: the help screen, and every check `ok`.
