# decompose-song and decompose-video Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `audio-tool decompose-song` (vocals and music as WAV) and `audio-tool decompose-video` (a video's audio as WAV), with real progress bars.

**Architecture:** The separation, ffmpeg, GPU and model-store code moves from `transcribe/` to `common/` unchanged, then gains progress callbacks. Each new tool is a folder with a `cli` and a `pipeline`, both driven by one small batch runner in `common/` that owns skipping, collisions and safe writing.

**Tech Stack:** Python 3.13, uv, argparse, rich, ffmpeg, Demucs (`htdemucs_ft` vocals checkpoint), soundfile, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-decompose-tools-design.md`

## Global Constraints

- `common` imports no tool; no tool imports another. Only `audio_tool/cli.py` and `audio_tool/evaluate.py` may import several.
- Importing any `cli` module, and showing help, loads no torch, demucs, faster-whisper or stable-whisper. `translate` loads none of them at all.
- `transcribe` keeps model `htdemucs`, its seed and every threshold. Its SRTs stay byte-identical for songs that repeat exactly. Its only behaviour changes are the progress percentages and the folder rule in Task 4.
- No dependency is added or changed. `uv.lock` and `constraints.txt` do not change.
- Outputs are 16-bit PCM WAV: `<stem>.vocals.wav` and `<stem>.music.wav` at 44.1 kHz stereo; `<stem>.audio.wav` at the source's rate and channels.
- An existing file is never replaced without `--overwrite`.
- Exit codes: 0 ok, 1 a file failed, 2 usage or setup problem, 130 interrupted.
- Work on branch `decompose-tools`. Commit by path. Never commit anything from `samples/`, separated audio or baselines.
- Run tests with `uv run pytest -q`, and lint with `uvx ruff check --isolated --target-version py313 --select F src tests scripts`.

## Review Focus

1. **Ctrl+C or a crash while writing:** no partial WAV under a final name, and an older output survives an interrupted `--overwrite`. Pinned in Task 5.
2. **A video whose length is not recorded** (browser and screen recordings in `.webm`/`.mkv`): still extracted, with a moving bar instead of a percentage. Pinned in Tasks 2 and 6.
3. **`--overwrite` with both `a.mp3` and `a.vocals.wav` given as inputs:** an input is never overwritten. Pinned in Task 5.
4. **Loud songs whose vocals or music exceed full volume:** both files are turned down equally, never clipped, also when only one file is being written. Pinned in Task 7.
5. **Very long videos** (over 4 GB of WAV): the file stays readable. Pinned in Task 6.

## File Structure

```
src/audio_tool/
  common/          + audio.py gpu.py model_store.py separate.py (moved)  preflight.py  batch.py
                   ~ config.py naming.py sources.py progress.py
  transcribe/      + energy.py (VocalEnergy)   ~ cli.py pipeline.py engine.py config.py
  decompose_song/  cli.py pipeline.py stems.py
  decompose_video/ cli.py pipeline.py
tests/unit/
  common/            test_audio test_model_store test_separate_load (moved)  test_preflight test_batch
  decompose_song/    test_decompose_song_cli test_decompose_song_pipeline test_stems
  decompose_video/   test_decompose_video_cli test_decompose_video_pipeline
tests/gpu/           test_decompose_gpu
```

Test file names must stay unique across folders, because there are no `__init__.py` files under `tests/`.

---

### Task 1: Move the shared code to common

**Files:**
- Move: `transcribe/{audio,gpu,model_store,separate}.py` to `common/`; their unit tests to `tests/unit/common/`
- Create: `transcribe/energy.py`, `common/preflight.py`, `tests/unit/common/test_preflight.py`
- Modify: `common/config.py`, `transcribe/config.py`, `transcribe/cli.py`, `transcribe/engine.py`, `cli.py`, tests that import or patch the old places (including `tests/gpu/`)

**Interfaces:**
- Produces:

```python
# common/config.py gains, moved from transcribe/config.py
DEMUCS_SEED = 0
def models_dir() -> Path
# transcribe/energy.py: VocalEnergy, moved from separate.py with its two constants
# common/preflight.py, moved from transcribe/cli.py
SETUP_HINT = "run 'audio-tool setup'"
def ffmpeg_problem() -> str | None
def model_present(name: str) -> bool
def hinted(factory: Callable[[], T], failures: list[Exception]) -> Callable[[], T]   # was _hinted
```

- [ ] **Step 1:** Run `uv run pytest -q`. Expected: all pass; note the count.
- [ ] **Step 2: Make the moves** with `git mv`, then fix imports. No logic changes. `transcribe/cli.py` imports `model_present` and `ffmpeg_problem` by name, so tests can still patch them there.
- [ ] **Step 3: Move the tests** that cover `hinted`, `ffmpeg_problem` and `model_present` from `test_transcribe_cli.py` to `test_preflight.py`, changing only names. Keep one test in `test_transcribe_cli.py` showing that a missing model during a run still exits 2.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: the same count passes, including `test_importing_does_not_load_the_engines`, `test_translate_loads_no_audio_libraries` and the import-boundary test.
- [ ] **Step 5:** Run `git diff -M --stat HEAD`. Expected: the four files show as renames with only import lines changed, apart from `separate.py` losing `VocalEnergy`.
- [ ] **Step 6: Commit** `Move separation, ffmpeg and model store to common`.

---

### Task 2: Progress from ffmpeg and from separation

**Files:**
- Modify: `common/audio.py`, `common/separate.py`, `transcribe/pipeline.py`, `tests/fakes.py`
- Test: `tests/unit/common/test_audio.py`, `tests/unit/common/test_separate_load.py`, `tests/unit/transcribe/test_transcribe_pipeline.py`

**Interfaces:**
- Produces:

```python
# common/audio.py
def extract_audio(src: Path, dst: Path, rate: int | None, channels: int | None,
                  on_progress: Callable[[float], None] | None = None) -> Path   # seconds done; None keeps the source's
def duration_if_known(src: Path) -> float | None      # None if not recorded; MediaError if there is no audio stream
# common/separate.py
class VocalSeparator:
    def separate(self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None) -> Path
```

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_extract_reports_ffmpeg_progress` | a 5 s tone made with ffmpeg `lavfi`: calls never decrease and the last is 5.0 ± 0.1 |
| `test_extract_failure_with_progress_names_the_file` | a text file named `bad.mp3` with `on_progress`: `MediaError` naming `bad.mp3`, with ffmpeg's message |
| `test_extract_keeps_rate_and_channels_when_none` | source at 48 kHz mono, `rate=None, channels=None`: output is 48 kHz mono PCM_16 |
| `test_duration_if_known` | 12.5 for a normal file; `None` when stream and container both say `N/A`; `MediaError` when there is no audio stream |
| `test_separation_progress_rises_to_the_end` | with a stub `apply_model` that calls its callback per segment, over a file spanning three blocks: never decreases, ends exactly at the file's length in seconds |
| `test_transcribe_reports_progress_for_audio_and_separation` | a recording UI gets `progress` during stages `audio` and `separate`, with `done <= total` |

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - `extract_audio` without `on_progress` keeps using `subprocess.run`, so its existing tests stand. With it, use `Popen` with `-progress pipe:1 -nostats` and read `out_time_us` lines (skip `N/A`). Send stderr to a temporary file, because an unread pipe could fill and hang. Kill ffmpeg if the callback raises or the user interrupts.
  - `separate` passes `callback=` to `apply_model` and uses `segment_offset` from entries with `state == "end"`. Segments are submitted with a random shift, so clamp to the block and never report less than before. Seconds done are `keep_start` plus the share of the current block.
  - In `transcribe`, pass `lambda s: rt.ui.progress(job.media, min(s, job.duration), job.duration)` to both. A song extracts audio twice, so report each extraction as half.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `Real progress for extracting audio and separating vocals`.

---

### Task 3: The vocals model

**Files:**
- Modify: `common/model_store.py`, `common/separate.py`, `transcribe/cli.py`, `tests/gpu/test_separate_gpu.py`, `tests/gpu/test_setup_live.py`
- Test: `tests/unit/common/test_model_store.py`, `tests/unit/common/test_separate_load.py`

**Interfaces:**
- Produces: `HTDEMUCS = "htdemucs"`, `HTDEMUCS_FT_VOCALS = "htdemucs_ft-vocals"`, and `VocalSeparator(model: str = HTDEMUCS, device: str = "cuda")`.

The manifest entry, checked on 2026-12-18 (84,141,271 bytes; loads through `load_demucs_safely`; sources drums, bass, other, vocals; 44.1 kHz):

```python
"htdemucs_ft-vocals": Manifest(
    name="htdemucs_ft-vocals", kind="url",
    source="https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th",
    revision="04573f0d-f3cf25b2",
    files={"04573f0d-f3cf25b2.th": "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49"},
),
```

It is the fourth model of `htdemucs_ft`, whose weights give it alone the vocals, so running it by itself equals that set's vocals.

- [ ] **Step 1: Write the failing tests:** the manifest has the pinned source and hash; `VocalSeparator(HTDEMUCS_FT_VOCALS)` asks the store for that name and loads that checkpoint file (patch `ensure_present` and `load_demucs_safely`); the default still loads `955717e8-8726e21a.th`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Replace the module constant `_CHECKPOINT` with a lookup in the model's manifest. `setup` needs no change because it walks `MANIFESTS`. Add the new name to `test_setup_live.py`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `Pin the htdemucs_ft vocals model`.

---

### Task 4: Folder rules for the new files

**Files:**
- Modify: `common/naming.py`, `common/sources.py`
- Test: `tests/unit/common/test_naming.py`, `tests/unit/common/test_sources.py`

**Interfaces:**
- Produces:

```python
# common/sources.py
AUDIO_EXTS, VIDEO_EXTS: set[str]          # MEDIA_EXTS stays, as their union
def is_split_off(path: Path, kinds: Collection[str] = ("vocals", "music", "audio")) -> bool
SONG_INPUTS: InputRules                   # decompose-song
VIDEO_INPUTS: InputRules                  # decompose-video
```

`is_split_off` is true for `<name>.<kind>.wav`, ignoring case, while a media file with stem `<name>` is beside it. For `audio` that file must be a video.

- [ ] **Step 1: Write the failing tests**

| Folder holds | transcribe (`MEDIA_INPUTS`) | `SONG_INPUTS` | `VIDEO_INPUTS` |
|---|---|---|---|
| `song.mp3 song.vocals.wav song.music.wav` | `song.mp3` | `song.mp3` | nothing |
| `clip.mp4 clip.audio.wav` | `clip.mp4` | `clip.audio.wav` | `clip.mp4` |
| `song.vocals.wav` only | it | it | nothing |
| `SONG.MP3 song.Vocals.WAV` | `SONG.MP3` | `SONG.MP3` | nothing |
| `a.mp3 b.music.wav` | both | both | nothing |

Patterns follow the same rules. Naming any of these files directly is accepted by `MEDIA_INPUTS` and `SONG_INPUTS`. `VIDEO_INPUTS` refuses a named audio file with `is already audio`. `SONG_INPUTS` accepts a named `.mp4`.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `SONG_INPUTS` uses kinds `("vocals", "music")` and only `AUDIO_EXTS` in folders and patterns; its `what` is `audio files`. `VIDEO_INPUTS` uses only `VIDEO_EXTS`; its `what` is `video files`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `Folder runs skip split-off audio beside its source`.

---

### Task 5: Batch runner and safe writing

**Files:**
- Create: `common/batch.py`
- Modify: `common/progress.py`
- Test: `tests/unit/common/test_batch.py`, `tests/unit/common/test_progress.py`

**Interfaces:**
- Produces:

```python
# common/progress.py
@dataclass
class SavedResult:
    media: Path
    status: Status
    written: list[Path]
    message: str = ""
# Ui gains saved_summary(results: list[SavedResult], elapsed_s: float); label "save" -> "save files"

# common/batch.py
@contextmanager
def finished_file(target: Path) -> Iterator[Path]
    # yields ".<target name>.part" in the target's folder; renamed over target on success, removed on any exception
def run_batch(inputs: list[Path], *, out: Path | None, overwrite: bool, names: Callable[[Path], list[str]],
              work: Callable[[Path, list[Path]], str], ui: UiLike) -> list[SavedResult]
    # work(media, targets still to write) returns a message for the summary
```

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_finished_file_appears_only_when_complete` | target absent inside the block, present after, no `.part` left |
| `test_interrupted_write_keeps_the_old_file` | `KeyboardInterrupt` and `RuntimeError` inside the block: old bytes intact, no `.part`, exception passed on |
| `test_existing_outputs_are_skipped` | both exist: `skipped`, message names them and `--overwrite`, `work` not called |
| `test_only_the_missing_file_is_made` | one of two exists: `work` gets only the other, and the existing one is unchanged |
| `test_overwrite_makes_both` | `work` gets both |
| `test_same_output_twice_fails_the_second` | `song.mp3` and `song.flac`: first `ok`, second `failed`, message names the file |
| `test_an_input_is_never_overwritten` | inputs `a.mp3` and `a.vocals.wav` with `overwrite=True`: `a.mp3` is `failed`, and `a.vocals.wav` keeps its bytes |
| `test_one_failure_does_not_stop_the_batch` | `work` raises for the first: `failed` with its message, second `ok` |
| `test_out_folder_is_created` | `--out` folder made when missing |
| `test_saved_summary` | table lists each file, written names and status, plus the same totals line as `summary`; names with `[` or CJK print safely |

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Check order in `run_batch`: name already claimed in this run, then target is an input (only with `overwrite`), then existing files. `KeyboardInterrupt` is not caught. `summary` and `saved_summary` share the totals line.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `Batch runner that never leaves half-written files`.

---

### Task 6: decompose-video

**Files:**
- Create: `decompose_video/__init__.py`, `decompose_video/cli.py`, `decompose_video/pipeline.py`
- Modify: `common/audio.py`, `cli.py` (`TOOLS`), `tests/unit/test_boundaries.py`, `tests/unit/test_cli.py`, `tests/unit/common/test_help.py`
- Test: `tests/unit/decompose_video/test_decompose_video_cli.py`, `test_decompose_video_pipeline.py`

**Interfaces:**
- Consumes: `VIDEO_INPUTS`, `run_batch`, `finished_file`, `extract_audio`, `duration_if_known`, `ffmpeg_problem`.
- Produces: `pipeline.run(inputs: list[Path], *, out: Path | None, overwrite: bool, ui: UiLike) -> list[SavedResult]`; `cli.build_parser()`, `cli.run(argv) -> int`; `Tool("decompose-video", "Video to its audio as a .wav", "audio_tool.decompose_video.cli")`.

- [ ] **Step 1: Write the failing tests.** Pipeline tests use real ffmpeg on 2 s clips made with `lavfi`, and are skipped if ffmpeg is missing:

| Test | Asserts |
|---|---|
| `test_video_audio_is_saved` | `clip.mp4` with 48 kHz stereo sound gives `clip.audio.wav`: PCM_16, 48 kHz, 2 channels, 2.0 ± 0.1 s; `clip.wav` beside it is untouched |
| `test_video_without_sound_fails_and_the_rest_continue` | first `failed` with `no audio stream`, second `ok` |
| `test_unknown_length_still_extracts` | `duration_if_known` patched to `None`: `ok`, no `progress` call, file complete |
| `test_first_audio_track_only` | two tracks with different tones: the output is the first |
| `test_big_files_stay_readable` | the ffmpeg arguments contain `-rf64 auto` |
| `test_progress_reaches_the_end` | last `progress` call has `done == total` |

CLI tests: `--out`, `--overwrite`, `--quiet` reach the run, and `--quiet` reaches `Ui`; a named `.mp3` exits 2 with `is already audio`; no files exits 2 and mentions `--help`; a folder without videos exits 2; missing ffmpeg exits 2; it runs with every model missing; a failed file exits 1; Ctrl+C exits 130.

Extend `TOOLS` in the boundary test, the import-without-engines test and the help tests. Help tests need to turn `-` into `_` for the module name, and allow for tools with no `Optional input` box.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** One stage, `audio`. ffmpeg writes to the `.part` name, so `extract_audio` must pass `-f wav`. Help: required `files`; Output group with `--out`, `--overwrite`, `--quiet`, `-h`; examples `audio-tool decompose-video clip.mp4` and `audio-tool decompose-video videos/ --out audio`. The description says only the first audio track is read.
- [ ] **Step 4:** Run `uv run pytest -q`, then `uv run audio-tool --help` and `uv run audio-tool decompose-video --help`. Expected: all pass; the tool is listed; one line per flag.
- [ ] **Step 5: Commit** `audio-tool decompose-video`.

---

### Task 7: decompose-song

**Files:**
- Create: `decompose_song/__init__.py`, `decompose_song/cli.py`, `decompose_song/pipeline.py`, `decompose_song/stems.py`
- Modify: `cli.py` (`TOOLS`), `tests/fakes.py`, the three shared tests named in Task 6
- Test: `tests/unit/decompose_song/test_stems.py`, `test_decompose_song_pipeline.py`, `test_decompose_song_cli.py`

**Interfaces:**
- Consumes: `VocalSeparator(HTDEMUCS_FT_VOCALS)`, `SONG_INPUTS`, `run_batch`, `finished_file`, `extract_audio`, `hinted`, `model_present`.
- Produces:

```python
# stems.py
def save_stems(mix: Path, vocals: Path, *, vocals_to: Path | None, music_to: Path | None,
               on_progress: Callable[[float], None] | None = None) -> float    # the gain used, 1.0 if unchanged
# pipeline.py
class Separator(Protocol):
    def separate(self, wav44: Path, out_dir: Path, on_progress: Callable[[float], None] | None = None) -> Path: ...
    def close(self) -> None: ...
def run(inputs: list[Path], *, out: Path | None, overwrite: bool, separator: Callable[[], Separator], ui: UiLike) -> list[SavedResult]
```

`Tool("decompose-song", "Song to its vocals and its music as .wav", "audio_tool.decompose_song.cli")`.

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_stems_add_back_to_the_mix` | random 16-bit stereo mix and float vocals: the two outputs sum to the mix within 1 step of 16-bit; both PCM_16, 44.1 kHz, same length |
| `test_loud_stems_are_turned_down_together` | vocals peaking at 1.5: gain is below 1, no sample clips, and the sum equals the mix times the gain within 1 step |
| `test_gain_is_the_same_when_one_file_is_written` | `vocals_to=None`: `music.wav` is byte-identical to the one from a run that writes both |
| `test_long_files_are_read_in_blocks` | with the block size patched small, the output equals the one-block output |
| `test_song_gives_vocals_and_music` | with a fake separator: `song.vocals.wav` and `song.music.wav`; temporary folder removed |
| `test_turned_down_is_in_the_summary` | message contains `turned down` and the amount in dB |
| `test_separator_is_made_once_and_closed` | three songs: one construction, one `close`, also when a song fails |
| `test_nothing_loaded_when_all_are_skipped` | outputs exist: the separator is never made |
| `test_progress_for_each_stage` | stages `audio`, `separate`, `save`, each ending with `done == total` |

CLI tests: flags reach the run, and `--quiet` reaches `Ui`; a missing `htdemucs_ft-vocals` exits 2 with `audio-tool setup` before any work, while a missing `whisper-large-v3` or `htdemucs` does not matter; missing ffmpeg exits 2; a model that proves corrupt during a run exits 2; `--music` exits 2 with `--music is a transcribe flag`; exit codes 1 and 130.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Stages: `audio` extracts 44.1 kHz stereo to a temporary folder (`audio-tool-` prefix), `separate` runs the model, `save` writes both files through `finished_file`. After extraction use the WAV's own length as the total.
  - `save_stems` makes two streaming passes: the first finds the highest peak of the vocals and of `mix - vocals`; the second writes. Work in units of 1/32768: samples are `rint(x * gain * 32768)`, limited to the 16-bit range. The gain is `(32767/32768) / peak` when the peak is above `32767/32768`, otherwise 1.
  - The CLI sets `HF_HUB_OFFLINE=1` like `transcribe`. Help has the same groups as `decompose-video`; the description says vocals include every voice and its reverb. Examples: `audio-tool decompose-song song.mp3` and `audio-tool decompose-song album/ --out stems`.
- [ ] **Step 4:** Run `uv run pytest -q` and look at `uv run audio-tool decompose-song --help`. Expected: all pass.
- [ ] **Step 5: Commit** `audio-tool decompose-song`.

---

### Task 8: Prove it on real songs, document, install

**Files:**
- Create: `tests/gpu/test_decompose_gpu.py`
- Modify: `README.md`, `docs/superpowers/specs/2026-12-18-audio-tool-split-design.md`

- [ ] **Step 1: Set up a test model folder** in the scratch directory: hard-link the two models from `~/.cache/audio-tool/models` and download the new one with `model_store.download`. Set `AUDIO_TOOL_HOME` to it, so the user's own folder is not touched yet.
- [ ] **Step 2: Write and run the GPU tests** (`pytestmark` gpu and e2e, skipped without samples or CUDA):
  - `test_song_splits_and_adds_back`: First Love; both files match the song's length; their sum equals ffmpeg's own 44.1 kHz decode within 1 step, times the gain; a second run is byte-identical.
  - `test_a_folder_of_songs`: two songs; four files; a second run skips both.
  - `test_video_then_song`: an `.mp4` made from a sample with ffmpeg; `decompose-video` then `decompose-song` on the folder gives `clip.audio.vocals.wav`.

  Run: `uv run pytest -m gpu tests/gpu/test_decompose_gpu.py tests/gpu/test_separate_gpu.py -v -s`. Expected: PASS. Note the time per song and the peak VRAM.
- [ ] **Step 3: Compare `transcribe` with before.** Using the inputs in `~/audio-tool-baseline` (`music1`, `lyrics`, `speech`) and its `out-new` folders from the previous release, transcribe again and compare every SRT. If that folder is gone, record a fresh baseline from `main` first. Expected: byte-identical, except Blue and Li Xiang Lan, which already vary between runs of the same code. Any other difference stops the plan.
- [ ] **Step 4: Watch the bars.** Run both tools and `transcribe --music` in a real console window. Expected: percentages rise to 100 % in each stage, batches show `file 1/2`, and `--quiet` shows none.
- [ ] **Step 5: README:** add both tools to the tool table, usage, output table and folder rules; say that vocals include harmonies and reverb, that only the first audio track of a video is read, and that `setup` must be run once for the new 84 MB model. Update the vocal-separation section (two models, what each is for, the licence note). Under the split spec's status, add a line pointing to the decompose spec. Check each flag against `--help`.
- [ ] **Step 6:** Run `uv run pytest -q` and the lint command. Expected: all pass, no findings. `git diff main --stat -- uv.lock constraints.txt` is empty.
- [ ] **Step 7: Commit** `README and GPU tests for the decompose tools`.
- [ ] **Step 8: Install, after asking the user once:** `uv tool install . -c constraints.txt --force`, then `audio-tool setup`, which downloads 84 MB into `~/.cache/audio-tool/models`. Check with the installed `audio-tool.exe`, not the one in `.venv`. Expected: every check `ok`, and one song splits.
