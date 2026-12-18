# decompose-song and decompose-video

Date: 2026-12-18
Status: draft, waiting for approval

"My call" marks choices made by the author of this document rather than by the user.

## Why

The user wants clean audio to **train voice models**. Two new tools supply it:

- `audio-tool decompose-song` splits a song into its vocals and its music.
- `audio-tool decompose-video` saves a video's audio.

```
audio-tool decompose-song "song.mp3"       # song.vocals.wav and song.music.wav
audio-tool decompose-song "C:\music\album" # every song in the folder
audio-tool decompose-video "clip.mp4"      # clip.audio.wav
```

## Goals

1. Vocals as clean as the chosen model can make them, in a format voice-training tools accept.
2. Both work on one file, several files, patterns and whole folders.
3. `transcribe` and `translate` give the same output as before, byte for byte where they repeat.

**Not in scope:** removing harmonies, backing singers or reverb; cutting clips; splitting the music into
instruments; speech input for `decompose-song`; training itself.

**Would be a failure:** overwriting a file the user made, leaving a half-written WAV that looks finished,
or a later folder run treating these outputs as new songs.

## Decided by the user

- Both results of `decompose-song` are saved, as `.wav`. The input is always treated as a song.
- No folder flag, because naming a folder already works in the other tools.
- Model: option B below. Option C is kept for a later decision.
- Every tool shows a progress bar while it runs.

## Approaches considered

| | Trade-off |
|---|---|
| A. `htdemucs`, the model `transcribe` uses | Nothing to download. Weaker vocals: 8.5 dB against 9.2 dB for B in one published comparison. |
| **B. `htdemucs_ft`, vocals specialist only (picked)** | Same design, tuned for vocals, so the same loading code and about the same speed. One 84 MB download. |
| C. Mel-Band RoFormer by Kimberley Jensen | Among the best reported for vocals, MIT licence. Needs new software and about 900 MB. |

**If C is looked at again:** compare it with B by ear on the same songs. Licences found on 2026-12-18: C's
code and that model are MIT; other RoFormer models vary and some ban commercial use. Demucs' code is MIT,
but no licence has been found for its trained models, which applies to A and B.

## decompose-song

- **Input:** audio or video files, patterns or folders. In a folder it takes audio files only; a music
  video must be named directly (my call).
- **Output:** `song.vocals.wav` and `song.music.wav`, 44.1 kHz stereo, 16-bit. 44.1 kHz is what the model
  works at; 16-bit is the most widely accepted (my call).
- **Music is the song minus the vocals** (my call), so the two files add back up to the original, apart from
  rounding. One pass of the model gives both.
- **No clipping:** if either file would exceed full volume, both are turned down by the same amount and the
  summary says so (my call).
- "Vocals" means every voice in the song, with its reverb. The README and help say so.
- Needs the GPU and the new model. `audio-tool setup` downloads it with a pinned SHA-256, as for the others.
  If it is missing, the run stops before any work and says to run setup (exit 2).
- Running it again on the same song gives the same files.

## decompose-video

- **Input:** video files (`.mp4 .mov .mkv .webm .avi .mxf`), patterns or folders, where other files are left
  out. Naming an audio file directly is an error that says it is already audio (my call).
- **Output:** `clip.audio.wav`, 16-bit, with the sample rate and channels of the video's audio. The name has
  `.audio` in it so it can never replace a `clip.wav` the user already has (my call).
- It reads the first audio track only, as `transcribe` does. A video with no audio fails with a message and
  the rest of the batch continues.
- Needs only ffmpeg: no GPU, no models.

## Both tools

- Flags: `--out DIR`, `--overwrite`, `--quiet`, `--help`, meaning what they mean in the other tools.
- An existing output is never replaced without `--overwrite`. If only one of a song's two files exists, only
  the missing one is written (my call).
- Files are written under a temporary name and renamed when complete, so an interrupted run leaves nothing
  that looks finished.
- If two inputs would write the same file (`song.mp3` and `song.flac`), the second fails with a message.
- One bad file does not stop the batch. Exit codes are unchanged: 0 ok, 1 a file failed, 2 usage or setup
  problem, 130 interrupted.
- The summary shows each file, what was written and its status. There is no report file (my call).

## Progress bars

```
file 2/5: song.mp3
  done: extract audio (1s)
song.mp3: separate vocals  ━━━━━━━━━━━━━━━━━━────────────  61%  0:00:05  0:00:03
```

- Both new tools use the display `transcribe` and `translate` already have: which file of how many, and for the
  current step a bar with percentage, time spent and time left.
- The percentages are real: separation counts the audio done so far, and reading or writing audio with ffmpeg
  follows ffmpeg's own progress.
- `transcribe` gains the same percentages for extracting audio and separating vocals, which today only show a
  moving bar (my call, since it shares that code). Lining lyrics up with the audio still shows a moving bar,
  because that step does not report how far it is. `translate` already counts its batches and does not change.
- `--quiet` hides the bars. When output goes to a file or another program, no bar is drawn. Progress never
  changes the results.

## Later folder runs

The outputs are audio files, so folder runs and patterns must not take them for new songs:

- `song.vocals.wav` and `song.music.wav` are skipped by every tool while a media file named `song` is beside them.
- `transcribe` also skips `clip.audio.wav` while the video is beside it, because it would do the same work twice.
  `decompose-song` takes it, so `decompose-video` then `decompose-song` works on one folder.
- Naming any of them directly always works. So does a folder that holds only outputs, as after `--out`.

Apart from the progress bars, this is the only change to `transcribe`'s behaviour.

## Structure

- Each tool gets its own folder, `decompose_song/` and `decompose_video/`, and one entry in the tool list, which
  adds it to the main help. The tools still may not import each other, and the import test covers the new ones.
- The separation code, model store, GPU setup and ffmpeg wrappers move from `transcribe/` to `common/`, since more
  than one tool now needs them. They keep loading the heavy libraries only when used, so help stays fast and
  `translate` still loads none of them.
- `transcribe` keeps `htdemucs` and its current settings.
- The model sits behind one small interface, so C could replace B without touching the tool. No model flag now.

Left to the builder: module names inside `common/`, the summary table's layout, and help wording.

## Testing

- Unit tests with fake engines: names, skipping, `--overwrite`, missing halves, collisions, interrupted writes,
  turning down, progress reaching 100 % and never going backwards, `--quiet` showing no bar, folder rules for all tools, exit codes, help, import rules.
- On the GPU with sample songs: lengths match the song, vocals plus music give back the original within rounding,
  a second run is identical, and the vocals checkpoint loads through the existing safe loader.
- `transcribe` before and after the move: identical files for the songs that repeat exactly.
- Nothing from `samples/` or any separated audio is committed.
