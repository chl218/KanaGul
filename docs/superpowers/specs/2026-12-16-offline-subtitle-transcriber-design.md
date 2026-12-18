# kanagul — offline subtitle transcriber design

Date: 2026-12-16
Status: approved 2026-12-16
Superseded for commands, report names and structure by
[2026-12-18-audio-tool-split-design.md](2026-12-18-audio-tool-split-design.md)

## Intent

A command-line tool that turns the speech or singing in audio and video files into
subtitle files for video editing in **DaVinci Resolve**. It supports English, Japanese,
Korean, Mandarin and Cantonese. Every non-English file gets three subtitle tracks with
identical timing: the native script, a romanized version, and an English translation.
Everything runs on the user's own machine with no internet after a one-time setup, and
it uses the GPU so it runs fast.

**What goes in:** mostly **songs (3–4 min)**, sometimes **long video audio (1 hr+)**.
Sometimes the user has the song's lyrics, as plain text or a timed `.lrc` file. Sometimes
they also have a published English translation and/or romanization from a lyrics site.

**Why:** the user edits videos and needs subtitles. They want the native text,
romanization and English as separate tracks, so each can be styled, placed or hidden
on its own in Resolve.

**Key constraint: the user reads only English.** They can't check the native or
romanized tracks, and they can't judge whether the English matches the original. That
shapes the design in three ways:
- kanagul prefers **published human sources** (lyrics, translation, romanization)
  whenever they exist.
- It **reports everything it's unsure of**, so the user knows where to look.
- It offers an automatic **translation check**.

## Who and where

- One user, on their own Windows 11 laptop: i9-14900HX, **RTX 4090 Laptop GPU (16 GB)**.
- Already installed there: Python 3.13, ffmpeg 9.1, DaVinci Resolve 21.2, and Ollama
  0.40.22 with `qwen3.5:9b` (Q4_K_M, 6.6 GB) and `gpt-oss:20b` (13 GB) pulled.
- Installed as a global `kanagul` command with `uv tool install`, run from the user's
  export folders.
- Not built for distribution to other people (see Non-goals).
- **Workflow:** the user runs kanagul on a **finished timeline export** and imports the
  SRTs back into that same Resolve timeline. SRT times start at 0 at the start of the
  export, so no offset option is needed. The Resolve import check must confirm that
  captions line up when the timeline starts at Resolve's default 01:00:00:00, where
  Resolve should map SRT 0 to the timeline start.

## Goals

1. `kanagul <inputs...>` takes one or more audio or video files, or folders (anything ffmpeg reads), and writes `.srt` files next to each input.
2. Detects the main language (en / ja / ko / zh / yue) per file automatically, choosing only among these five. `--lang` forces one. Whisper sometimes labels Cantonese as Mandarin, so the README tells the user to pass `--lang yue` if the detection is wrong.
3. Output per file:
   - English → `song.en.srt`
   - Japanese → `song.ja.srt`, `song.ja-romaji.srt`, `song.ja-en.srt`
   - Korean → `song.ko.srt`, `song.ko-romaji.srt`, `song.ko-en.srt`
   - Mandarin → `song.zh.srt`, `song.zh-pinyin.srt`, `song.zh-en.srt`
   - Cantonese → `song.yue.srt`, `song.yue-yale.srt` (or `song.yue-jyutping.srt` with the flag), `song.yue-en.srt`
   - Chinese text is always written in **Traditional characters**.
   - Plus `song.kanagul-report.txt` (see Report).
4. All tracks of one file have **exactly the same caption count and timestamps**. Caption N in every file covers the same span of time.
5. Fully offline after setup. Speech model: Whisper **large-v3** (~3 GB), downloaded once.
6. Fast: runs on the GPU and finishes well under the input's real-time length. In a batch, models load once.
7. The files import cleanly into DaVinci Resolve as subtitle tracks, with the text displaying correctly.
8. **Songs:** `--music` isolates the vocals before transcribing and builds captions per sung line.
9. **Known lyrics:** plain-text or `.lrc` lyrics are used word for word. Plain text gets its timing from the audio. `.lrc` times are used as they are, unless `--realign` is given.
10. **Published sources:** a published English translation or romanization, paired line by line with the lyrics, is used as written instead of kanagul generating that track. A published English translation also works on a transcribed song: kanagul matches its lines to the transcribed captions (user decision, 2026-12-17).
11. **Report:** every caption kanagul is unsure of is listed in a report file, with timestamps.
12. **Translation check:** optional `--check` has a second model flag translations whose meaning doesn't match the source.
13. **Progress display:** every stage shows progress, so a 1 hr+ job never looks stuck.

## Non-goals

- Packaging for other people or other machines (no installer, no single `.exe`).
- Detecting the language line by line. Each file has one main language, and English lines inside it are allowed (see Mixed English).
- Chinese varieties other than Mandarin and Cantonese, and Simplified-character output.
- Rebuilding the derived tracks from a hand-corrected native SRT (`--from-srt`). This was considered and dropped, because the user can't correct native text. Fix a bad transcription by re-running with real lyrics.
- Telling speakers apart (diarization).
- Formats other than SRT. Styled captions are done in Resolve.
- Any GUI.

## Anti-goals (failure even if it "works")

- Tracks whose captions drift out of sync with each other, or have different caption counts.
- Translation that silently drops, merges or shifts lines, or puts captions in the wrong order.
- **Silent uncertainty.** kanagul knows a caption is doubtful, but the report doesn't say so.
- Needing the internet after setup, or failing with an unclear error when something is missing.
- Captions too long to read on screen, or captions made up during silence (Whisper's known habit of hallucinating text when there's no speech).
- Warning markers or other non-subtitle text ending up inside the SRTs, where they'd show in the exported video.

## Approaches considered (decided with the user)

**Output layout**
- *Chosen:* separate SRT file per track. Each becomes its own Resolve track, so it can be styled or hidden on its own.
- *Rejected:* one SRT with two lines per caption. Fewer imports, but one style for both lines and no way to hide one.

**Translation**
- *Rejected:* Whisper's built-in translate mode. It re-segments the audio, so its timing would not line up with the other tracks, and it is weak on casual speech.
- *Rejected:* NLLB, a dedicated translation model. Fast, but translates each line in isolation, which gives stiff results and breaks on sentences split across captions.
- *Chosen:* a local LLM, **Qwen3.5-9B through the user's Ollama** (`qwen3.5:9b`). It translates caption by caption, so timing matches exactly, and it sees neighbouring lines for natural English.
- *Chosen:* use the user's existing Ollama instead of bundling llama.cpp. It still runs fully offline, but Ollama must be running when translating.
- *Chosen:* a published human translation, when one is supplied, replaces the LLM's output.

**Songs**
- *Chosen:* separate the vocals with Demucs before Whisper when `--music` is set. Whisper is tuned for speech, mishears vocals over instruments, and invents lyrics during instrumental breaks. The speech detector (VAD) can also throw away sung parts.
- *Chosen:* support **both** transcribing songs and using lyrics the user supplies, as plain text (aligned to the audio) or `.lrc` (already timed).

**Fixing mistakes**
- *Rejected:* `--from-srt`, which rebuilds the derived tracks from a corrected native track, with a sidecar file that keeps hand-edited English. The user can't correct native text, so it would almost never be used.
- *Chosen:* the fix for a bad transcription is to re-run with real lyrics. The report shows where to look.

**Uncertainty reporting**
- *Rejected:* terminal summary only. It's gone once the window closes.
- *Rejected:* `⚠` markers inside the SRTs. A forgotten marker would end up in an exported video.
- *Chosen:* a report file per input, listing flagged captions with their timestamps.

**Language**
- *Chosen:* **Python**. The GPU does the heavy work either way, so speed is equal. Python has clearly the best Japanese romaji tooling (cutlet + fugashi/UniDic).
- *Rejected:* Rust (whisper-rs + lindera + wana_kana). Gives a tidier single exe, but Japanese romaji would be mostly hand-written and the CUDA build on Windows is fiddly.

## The how, as decided

| Piece | Choice |
|---|---|
| Audio extraction | ffmpeg (on PATH) → 16 kHz mono WAV in a temp dir |
| Speech-to-text | `faster-whisper`, model `large-v3`, CUDA, float16, word timestamps on. VAD on for speech, off in song mode |
| Vocal separation (`--music`) | Demucs `htdemucs` on CUDA, keep the vocals stem (my call; any offline separator of similar quality is fine) |
| Lyrics alignment (plain text, or `.lrc` with `--realign`) | forced alignment of the given text to the vocals, e.g. `stable-ts`'s `align()` on the faster-whisper model (my call; builder may choose another offline aligner) |
| Japanese romaji | `cutlet` (Hepburn **with macrons**) with `fugashi` + UniDic |
| Korean romanization | Revised Romanization **following pronunciation** (sound changes applied first, e.g. a `g2pk`-style step, then romanized) |
| Mandarin romanization | `pypinyin`, pinyin **with tone marks** (wǒ ài nǐ) |
| Cantonese romanization | `pycantonese` for Jyutping, converted to **Cantonese Yale with tone marks** by default (ngóh oi néih). Jyutping (ngo5 oi3 nei5) with `--cantonese-style jyutping` |
| Traditional characters | OpenCC conversion of Whisper's output: Mandarin → Taiwan standard (`s2twp`), Cantonese → Hong Kong standard (`s2hk`) (my call) |
| Translation | Ollama HTTP API, model `qwen3.5:9b` |
| Translation check (`--check`) | Ollama, model `gpt-oss:20b` |
| Progress display | `rich` progress bars (my call) |
| Project | Python 3.13 project managed with `uv`, CLI entry point `kanagul`, installed with `uv tool install` |

## Behaviour details

### Commands
```
kanagul setup [--verify]        # download Whisper large-v3 + Demucs model, check Ollama + models, check ffmpeg
kanagul <inputs...> [options]   # files and/or folders

  --music                         song mode: vocal separation, no VAD, sung-line captions
  --lyrics FILE                   lyrics (.txt or .lrc) for a single input; implies --music
  --translation FILE              published English translation for a single input (works with or without lyrics)
  --roman FILE                    published romanization for a single input
  --realign                       re-time .lrc lyrics against the audio instead of using its times
  --check                         flag translation mismatches with a second model
  --check-llm MODEL               default gpt-oss:20b
  --lang auto|en|ja|ko|zh|yue     default auto (applies to every input in the run)
  --cantonese-style yale|jyutping default yale
  --out DIR                       default: next to each input file
  --no-romaji                     skip the romanization track
  --no-translate                  skip the English track
  --llm MODEL                     default qwen3.5:9b
  --ollama-url URL                default http://localhost:11434
  --whisper-model NAME            default large-v3
  --overwrite                     replace existing outputs (otherwise skip that input)
  --quiet                         hide progress bars; keep warnings and errors
```
- `--lyrics`, `--translation` and `--roman` work only with exactly one input file. With several inputs, kanagul uses the matching files described below.
- After `setup`, every run loads models from the local cache only and makes no network calls except to Ollama (Hugging Face offline mode is forced).
- If a model is missing, it says to run `kanagul setup`. If Ollama isn't reachable or doesn't have a required model, it says exactly that. With `--no-translate` (and no `--check`), Ollama isn't needed at all.

### Batch runs and matching files
- Inputs can be files, glob patterns or folders. A folder means every media file directly inside it (not subfolders, my call). Files are processed one after another, and the models load once for the whole run.
- For each media file `song.<ext>`, kanagul looks in the same folder for files with the same name:
  - `song.lrc` or `song.txt` → lyrics. If both exist, `.lrc` wins.
  - `song.en.txt` → published English translation.
  - `song.roman.txt` → published romanization.
  - Explicit `--lyrics`, `--translation` or `--roman` override the matching files for a single input.
- `song.en.txt` and `song.roman.txt` are never treated as lyrics.
- A file that fails (unreadable media, an error in any stage) is reported and skipped, and the batch continues. The exit code is non-zero if any input failed.
- If an input's outputs already exist and `--overwrite` isn't given, it is skipped with a notice (my call).
- The final summary is a table: each input, its language, which sources it used (transcribed / lyrics / lrc / published translation / published romanization), its caption count, its number of flags, and ok, skipped or failed.

### Captions (segmentation)
- Without lyrics, captions are built from Whisper's word timestamps, not taken as raw Whisper segments, so lengths stay readable.
- Limits (my call, tweakable constants): at most 2 lines, about 42 characters per line for English and about 16 for Japanese/Korean/Chinese, at least 1 s per caption, and at most 6 s for speech or about 8 s in song mode. Breaks prefer punctuation and pauses.
- The native track defines the caption list. Romanization and English are derived from it one caption to one caption, so counts and timestamps are identical by construction.
- Line wrapping is done separately per track, because romanization and English are longer than the native text.
- **Overflow on derived tracks (my call):** romanization and English may use up to **3 lines** of about 42 characters. If tests show derived text often overflows even so, tighten the native caption limits (shorter captions) rather than letting the timing differ between tracks.
- With lyrics, **one lyric line = one caption**. A long line is wrapped, never split.

### Timing rules (decided with the user, 2026-12-17)
These apply to every caption on every track, whether timed from Whisper, from alignment or from an `.lrc`. The SRT is written with these adjustments; the report's times stay the raw audio times.
- **In-time: on the first syllable, never late** (user's practical timing rule, 2026-12-17). Sync the start to the first syllable. The target lead is **1–2 frames** (taken as **0.05 s**). A caption may be nudged back at most **3 frames or 100 ms**, taken as **0.1 s** early. It is never late. The allowed window is **0.1 s early to 0 s late**. A caption that starts after the vocals come in is a defect.
- **Out-time: linger.** A caption stays up about **0.5 s** past the end of the vocals so the viewer can finish reading, unless the next caption needs the screen sooner.
- **Minimum duration:** **1.0 s** (in the 0.8–1 s practice range), so nothing flashes.
- **Gap between cues:** at least **2 frames** between one caption's end and the next caption's start, taken as **0.084 s** (2 frames at 24 fps, which is also at least 2 frames at 30 and 60 fps). The frame rate isn't known, because kanagul only sees audio.
- **Linger can pass the duration cap** (user ruling, 2026-12-17). The 6 s and 8 s limits apply when captions are built; the linger is added when the SRT is written, so a written cue can last up to the cap plus the 0.5 s linger and the 0.05 s lead (6.55 s for speech, 8.55 s for songs).
- **Priority when they conflict:** never late > gap > minimum duration > linger > lead. The previous caption's end is pulled back to make room. The next caption's start is never pushed later.
- **Shot changes:** not applied. kanagul only sees the audio of a finished export and can't detect cuts. Snapping to cuts is left to the editor in Resolve.
- **Accuracy target:** at least **98 %** of reference lines start inside the window, measured against the reference timelines (see Testing). The accuracy test measures with a wider window, **0.3 s early to 0.2 s late**, as a tolerance for hand-timed `.lrc` files (user decision, 2026-12-17). The output rule above is unchanged: 0.05 s lead, never late, at most 0.1 s early.

### Song mode (`--music`)
- Pipeline: extract audio → Demucs separates the vocals (on the GPU) → Whisper transcribes **the vocals stem** with VAD **off** (or aligns lyrics, see below) → captions. Whisper decodes the vocals without conditioning on its previous text (`condition_on_previous_text=False`): with it on, a song's repeated lines make Whisper skip most of the lyrics (user decision, 2026-12-17). Speech mode keeps Whisper's default.
- Captions follow sung phrases and break at pauses in the vocals.
- Merged lines are split where the vocals go quiet and the voice comes back in (decided from the 2026-12-17 diagnosis; transcription only). Whisper often runs two sung lines into one caption. An onset is where the 50 ms level of the vocals stem crosses up through -35 dBFS after at least 0.15 s below it. A caption is cut at each onset more than 0.6 s after its start and more than 0.4 s before its end, before the word whose start is nearest the onset. Both pieces keep a word. The new piece starts at the onset, because Whisper's word starts run about 0.5 s early, and the piece before it ends at its last word's end, capped at the onset. Snapping starts to onsets and forced re-alignment were tried and rejected.
- Hallucination guard (transcription only): drop any caption whose time span has near-silent vocals in the separated stem. Also drop runs of the same text repeated over silence, a known Whisper failure.
- Supplied lyrics (`.txt` or `.lrc`, given explicitly or found as matching files) imply `--music`.

### Lyrics
**Plain text (`song.txt`)**
- UTF-8 text in the native script (or English). One non-empty line = one caption, and blank lines are ignored. The user writes out repeats as they're sung, for example each chorus in full. The README says so.
- Timing comes from aligning each line to the vocals stem. The words are never changed.
- If a line can't be placed confidently, it gets a best-guess time from its neighbours and is flagged in the report. It is never dropped.

**Timed lyrics (`song.lrc`)**
- Lines like `[mm:ss.xx]text` are parsed. A line with several timestamps (`[00:12.00][01:30.00]chorus`) becomes a caption at each time. The `[offset:±ms]` tag is applied. Metadata tags (`[ti:]`, `[ar:]` …) and inline word-timing tags (enhanced LRC `<mm:ss.xx>`) are ignored.
- Each caption runs from its timestamp to the next caption's timestamp, capped at about 8 s. A timed line with empty text (an instrumental break marker) ends the previous caption. The last caption ends after 8 s or at the end of the audio, whichever comes first.
- **Bilingual `.lrc`:** when lines share the same timestamp, the native-script line is the lyric and a Latin-script line is its translation, used like `song.en.txt`. If there are two Latin lines at one timestamp, the first is the romanization and the second the translation (my call). Embedded tracks are used as written, like other published sources.
- `--realign` keeps the `.lrc` text but re-times it against the vocals, as with plain text. The README explains when it's needed: lyrics timed for a different version of the song (radio edit, live version, an intro of a different length).
- Without `--realign`, `.lrc` times are trusted as they are. kanagul still separates the vocals, but only to flag captions that sit over near-silent vocals in the report, as a hint that the `.lrc` belongs to a different version (my call).

**Language of lyrics.** It comes from `--lang` if given. Otherwise it's taken from the script of the text: any kana → ja, Hangul → ko, Chinese characters with no kana → zh, otherwise en. Chinese text containing Cantonese-only characters (係, 唔, 嘅, 咗, 佢, 哋, 冇) → yue (my call). For a Cantonese song written without these characters, the user passes `--lang yue`, and the README says so.

### Published translation and romanization
- `song.en.txt` / `song.roman.txt` (or `--translation` / `--roman`, or the lines embedded in a bilingual `.lrc`) hold one line per lyric line, in the same order, with blank lines ignored.
- **With lyrics** (`.txt` or `.lrc`): the file pairs line by line with the lyrics. If the line count doesn't match the lyrics, the file is ignored with a warning, and kanagul generates that track itself. The mismatch is noted in the report.
- A published romanization is used only with lyrics. On a transcribed song it is ignored with a warning.
- **On a transcribed song** (user decision, 2026-12-17): a published English translation (`--translation FILE` or `song.en.txt`) is taken as the English translation of the song. kanagul transcribes the native lyrics from the audio, romanizes them, and fills the English track from the file. The file's lines rarely match the transcribed captions one for one: line breaks differ, the transcription has mistakes, and a chorus may be written once. So kanagul matches them:
  - **Timing comes from the audio.** Each English caption keeps its native caption's start and end, so the three tracks always line up.
  - **Draft first.** kanagul translates every caption with the LLM as usual. The drafts are used for matching, and as the fallback.
  - **Matching, per stanza.** The LLM gets the numbered captions (native text plus draft) and the nearby numbered lines of the file. The window covers the stanza's share of the file plus a margin of lines on each side. It answers, in JSON, which file line or lines each caption corresponds to, or none.
  - **Checked in code.** Matches must move forward through the file. A match that jumps back is dropped, except that a caption whose native text repeats an earlier caption's reuses that caption's English, which covers a chorus written only once.
  - **Uneven splits.** Two or more file lines in one caption are joined with a space. One file line spread over several captions is shown on each of them.
  - **Never empty.** A caption the file doesn't cover (an ad-lib, a misheard line, a low-confidence match) gets the LLM draft. The report lists it as "not from the published translation". The report's sources line gives how many English captions came from the file.
  - **Native lines in the file.** If the file also holds native-script lines (a bilingual copy from a lyrics site), they are used only to help matching, by native-text similarity, and never appear in the output. English lines are the Latin-script lines.
  - Matched lines are used exactly as written. Lyric marks (`--lyric-marks`) and the write-time timing rules still apply.
- Published text is used **exactly as written**, even if its style differs (for example `arigatou` instead of `arigatō`). Correct readings matter more than consistent style. This matters most for Japanese songs, where lyricists use unusual kanji readings (本気 sung as *maji*) that automatic romaji gets wrong.
- The report states which tracks came from published sources.

### Mixed English
- English words or lines inside a non-English file stay in the native track as they are. When transcribed words are joined without spaces (Japanese, Chinese), a space is kept where Whisper starts a new word (its token began with a space) and both sides of the join are Latin (a letter or digit, Latin punctuation before it, or an opening quote or bracket after it). Token pieces of one word or number are glued back together, so a sung "I love you" stays three words and "Butterfly" or "2026" stays one, on all three tracks.
- Romanization passes Latin-script text through unchanged.
- Translation keeps lines that are already English as they are. The prompt tells the model to do this. A line that is entirely Latin script skips the LLM.
- Known limit: when transcribing, Whisper may write sung English in katakana or Hangul, or garble it. Supplying lyrics fixes this.

### Romanization
- It runs on the text of each caption, **after** the Traditional-character conversion, on the same text shown in the native track.
- **Japanese:** cutlet Hepburn, lower-case, spaces between words, particles read as pronounced (は → wa, を → o), **long vowels with macrons** (東京 → tōkyō, ありがとう → arigatō). Macrons are applied per word, from the reading, and not by blindly replacing `ou`. A boundary like 思う → omou must stay `omou`. Wrong kanji readings, especially for names and poetic readings, are a known limit, and published romanization fixes them.
- **Korean:** Revised Romanization **following the sound as sung**. Sound changes between syllables are applied first, then romanized: 같이 → gachi, 감사합니다 → gamsahamnida, 국물 → gungmul. Spaces are kept as in Hangul.
- **Mandarin:** pinyin with tone marks, lower-case, one syllable per character, separated by spaces. Punctuation is kept. Characters with more than one reading (多音字) are resolved from `pypinyin`'s phrase data, and a wrong reading now and then is a known limit.
- **Cantonese:** syllables from `pycantonese` (it uses word segmentation to pick readings), output as Yale with tone marks by default. Tone 1 uses a macron (ā), and low-register tones add `h` after the vowel (`néih`, `chàih`). With `--cantonese-style jyutping`, the output is Jyutping with tone numbers. Unknown characters are left as they are and flagged.

### Translation
- Skipped for captions covered by a published translation paired with lyrics. On a transcribed song with a published translation, drafts are still made, for matching and as the fallback.
- Speech: captions go to Ollama in numbered batches of 20, each numbered 1..k for its request. There are no separate context lines: the request carries the previous batch's finished English as a reference block, labelled as not for translation (aligned with the code, 2026-12-17; the song-mode design below came first). Songs go by stanza, see "How songs are sent".
- The model must return JSON containing exactly one English string per input caption number.
- Ollama settings: **thinking off** (this model has thinking on by default, which would make it very slow), low temperature (about 0.2), JSON format.
- Each reply is checked: same numbers, none missing, none extra. Items that are missing or malformed are retried once, together, inside their batch or stanza (at a lower temperature), with the English already done as the reference block. There is no one-caption-at-a-time fallback. A caption that still fails gets a visible placeholder, `[translation failed]`, and is flagged. It is never left out silently.
- **Style:** faithful meaning in plain, concise subtitle English. Not poetic rewriting, and not word-for-word literal. Each line's meaning stays inside its own caption, even when a sentence spans several captions.
- **Repeated lines** (choruses) are translated once and reused, so identical lines always get identical English.
- **Long inputs:** a batch that fails gets placeholders and the run continues. It never aborts the whole job.
- **Song lyrics: keep the ambiguity the lyric intends** (decided with the user, 2026-12-17). These rules apply in song mode, and they go into the translation prompt:
  - **Prefer openness to forced specificity.** Japanese, Korean and Chinese lyrics often drop the subject ("I", "you", "we") and plural markers so the line fits any listener. Don't add a subject or a number the line doesn't have.
  - **Use context-neutral English where it sounds natural:** imperatives, fragments, "-ing" forms or passives ("Missing you", "Still waiting"), rather than inventing who does what.
  - **Follow the song's arc when English needs a pronoun.** When the line can't work without one, choose the perspective (I / you / we) that fits the surrounding lines, and keep it the same through the whole song. Pass 1's perspective and the previous stanza's reference block carry this. Because choruses are translated once and reused, the chorus perspective is always consistent.
  - **Don't over-explain wordplay or double meanings** (Japanese kakekotoba, Korean or Chinese puns). Pick the main emotional image that fits the line, and don't fit both meanings into one subtitle.
  - **No gender that the lyric doesn't give.** Korean and Japanese lyrics rarely say he or she. Don't gender the love interest in English unless the lyric itself does, and prefer "you" or a neutral wording.
  - **Speech level (Korean banmal / jondaetmal, Japanese casual / polite):** when a song shifts between casual and polite speech, reflect it in tone. Use more direct, intimate English for casual lines and softer, more formal English for polite ones. Don't add words to explain the shift.
  - These rules sit under the existing style rule: faithful meaning, plain and concise. They don't permit poetic rewriting.
- **Song lyrics: meaning, emotion and flow** (decided with the user, 2026-12-17; reconciled with the style rule above):
  - **Faithful meaning includes the feeling.** Render what the line means and how it feels, in natural, idiomatic English. Avoid stiff translationese: awkward passives, calqued word order, unnatural metaphors. This is still not a free rewrite. The meaning of each line stays in its own caption, and nothing is added that the line doesn't say.
  - **Keep the imagery.** Japanese and Korean lyrics carry feelings through nature, weather, seasons (kigo) and the senses. Keep the image ("the cherry blossoms are falling") rather than flattening it into the feeling it implies ("I'm sad").
  - **Idioms and wordplay:** translate the underlying meaning, or use an English equivalent. For double meanings, follow the ambiguity rule above.
  - **English hooks and loanwords stay as sung.** Lines already in English are kept unchanged. This was already the rule, so the subtitle matches what the viewer hears.
  - **Don't force rhymes** that bend the meaning. kanagul makes viewing subtitles, not singable lyrics.
- **Lyric formatting on the English track** (song mode):
  - Capitalize the first word of each caption.
  - Drop a final period, and keep `?`, `!` and `…`.
  - **Sung-line marks:** `--lyric-marks none|notes|italic`, default `none` (my call, because Resolve styles the whole track). `notes` wraps each English caption in `♪ … ♪`. `italic` writes `<i>…</i>`, which Resolve's SRT import shows as italics. The README notes that this should be checked once in Resolve.
- **Reading speed:** English captions above **20 characters per second** get a `READING_SPEED` flag in the report. Timing comes from the native track, so kanagul can't stretch a caption. The flag tells the editor where to check.
- **Out of scope:** singable or dubbed lyrics (syllable count, rhyme scheme), and summarizing background music under dialogue (for example "♪ soft ballad playing ♪").

- **How songs are sent to the translation model** (decided with the user, 2026-12-17). These are guardrails for a 9B-class model, which tends to guess pronouns, switch perspective partway through a verse, render metaphors literally, and lose context when it sees isolated lines:
  - **Whole stanzas, not isolated lines.** In song mode, captions are grouped into stanzas: a gap in the vocals of **≥ 2.0 s** starts a new stanza, and a stanza is at most **12 captions** (my call). Each stanza is sent whole, as numbered items **1..k** for that request. The program maps the numbers back to captions, so the model never numbers context. No separate `context:` lines are sent. Instead, the request carries the previous stanza's finished English as a plain-text reference block, labelled as not for translation.
  - **Two passes per song (song mode only):**
    - **Pass 1, meaning:** the whole song at once. It returns JSON with a short summary of the story and feeling, the **perspective** (who speaks to whom, for example "I → you" or "unspecified"), and notes on idioms, double meanings and imagery.
    - **Pass 2, subtitles:** stanza by stanza, using pass 1's notes. It writes natural, concise English lines, at most 42 characters per line, keeping the perspective from pass 1 and the ambiguity and imagery rules above.
    - Speech mode keeps one pass, because 1 h+ inputs make two passes too slow.
  - **Strict replies:** Ollama structured output with a JSON schema that requires exactly k items. The reply is validated by item number, and a missing item is retried on its own, inside its stanza, never as an isolated line.
  - **Expectations:** a 9B model typically gives about 85–90 % usable raw output on lyrics. The report's flags and `--check` are the post-editing guide. The ≥ 95 % emotional-accuracy target is the goal the accuracy test measures, not a promise.
  - **QA flags** (from `--check`, judged by gpt-oss:20b): `PERSPECTIVE_FLIP` when a line changes person with no cue in the lyric, `STIFF_ENGLISH` for robotic or literal phrasing, and `READING_SPEED` for more than 20 characters per second (computed, not judged).

- **How song translation quality is measured** (decided with the user, 2026-12-17). It's scored by functional equivalence, not by matching words: does an English viewer get the same story and feeling as a native listener? For standard subtitles, the accuracy test uses these targets against the user's reference translations:
  - semantic and emotional accuracy **≥ 95 %**
  - **zero** factual or intent distortion (100 %)
  - imagery preserved **≥ 85 %** of the lines that carry an image
  - natural English flow **100 %**
  - **100 %** of English captions at **≤ 20 characters per second**
  - literal word overlap is reported only, with an expected band of 70–85 %

### Translation check (`--check`)
- After translation, each source line goes to `gpt-oss:20b` with its English (in batches, with context). The model answers per line: does the meaning match, and if not, a short reason.
- Mismatches are flagged in the report. The translation itself isn't changed (my call).
- Lines from a published translation are skipped. Captions that fell back to the LLM draft are checked as usual.
- It roughly doubles translation time. It is optional and off by default.

### Report (`song.kanagul-report.txt`)
- Written for every input, even when nothing is flagged, so the user knows the check ran. Plain UTF-8 text. It starts with the sources used per track (transcribed / lyrics / lrc / published / generated) and the models used.
- Then one entry per flagged caption: timestamp (`HH:MM:SS,mmm`), track, reason, and the caption's text (native, plus English when relevant). Entries are sorted by time.
- Reasons:
  - low-confidence transcription (Whisper's per-segment confidence below a threshold: `avg_logprob` below **-1.0** for speech and below **-0.75** in song mode. Songs decode without previous-text conditioning, which keeps their `avg_logprob` near -0.2 on clean vocals, so -1.0 never fired on the four samples; every segment below -0.75 there had a local character error rate of 0.5 or more. Measured 2026-12-17.)
  - caption dropped by the hallucination guard (time noted, text included)
  - lyric line placed with low confidence
  - `.lrc` caption over near-silent vocals
  - translation retried or failed
  - `--check` mismatch (with the model's reason)
  - published file ignored (with the reason)
  - unknown characters in romanization
- Nothing is marked inside the SRTs.

### Progress display
- Shown in the terminal with `rich`. In a batch it shows the current file (n of N), then one line per stage: extract audio → separate vocals (songs) → transcribe or align → romanize → translate → check → write files.
- Transcription progress shows the audio time processed against the total, with the elapsed time and an estimated time remaining. Translation and check show batches done against the total.
- It ends with the summary table (see Batch runs), plus warnings and total time.

### GPU memory
- Demucs (~1–2 GB), Whisper large-v3 in float16 (~4–5 GB) and `qwen3.5:9b` (~6.6 GB) fit in 16 GB together, so in a batch they stay loaded across files.
- **Phased mode (my call):** when a configured Ollama model doesn't fit next to Whisper, kanagul runs in phases instead of file by file. This applies to `gpt-oss:20b` (13 GB), whether used for `--check` or as the translator through `--llm`. The rule is simple: any Ollama model over about 8 GB triggers it.
  1. Transcribe or align every input with Demucs and Whisper loaded, and write the native SRTs.
  2. Free Demucs and Whisper.
  3. Translate every input.
  4. If `--check` is on, unload the translation model in Ollama, then run the check pass.
  5. Write the remaining SRTs and the reports.

### Output files
- SRT, UTF-8, CRLF line endings, numbered from 1, `HH:MM:SS,mmm` timestamps.
- The builder generates sample files, and the **user** imports them into Resolve 21.2 as the check (my call). Default to UTF-8 without a BOM, and add one only if that check shows garbled CJK text. CJK text also needs a CJK-capable font, chosen in Resolve's subtitle style; this goes in the README.

## Security

None of the tools has had a formal security audit. These rules keep the exposure small:

1. **Safe model loading.** Load PyTorch model files (Demucs) with `weights_only=True`. Never load a pickle-format model with full code execution enabled.
2. **Pinned, checksummed models.** `setup` downloads each model (Whisper large-v3 CTranslate2 conversion, Demucs `htdemucs`) at a **fixed revision** and checks its **SHA-256** against values recorded in the code. A mismatch stops setup with a clear error. Normal runs check that the cached files are present, and `setup --verify` re-checks their hashes. The Ollama models are managed by Ollama itself, and kanagul only checks that they're listed.
3. **Locked dependencies.** All Python packages are pinned with exact versions and hashes in `uv.lock`. `uv tool install` does not read the lock, so the documented install passes `-c constraints.txt`, a file exported from `uv.lock` (exact versions, no hashes) and checked against it by a unit test. `pip-audit` runs as part of the test suite and before any dependency update. Updates are deliberate, never automatic.
4. **No network after setup.** Runs make no network calls except to Ollama. Hugging Face offline mode is forced, and any other outbound request is a bug.
5. **Ollama stays local.** The default `--ollama-url` is `http://localhost:11434`. Ollama on the user's laptop currently listens only on 127.0.0.1 (checked 2026-12-16). If `--ollama-url` points anywhere other than localhost, kanagul prints a warning, because transcripts would leave the machine.
6. **Untrusted input.** ffmpeg parses media files, and its security bugs have historically been in parsing. The README says to keep ffmpeg up to date. kanagul passes file paths to ffmpeg as argument lists (no shell), so file names can't inject commands. Lyrics, translation and `.lrc` files are read as text only, never evaluated.
7. **Temp files.** The extracted audio and the vocals stem go in a per-run temp directory that is deleted at the end, including after errors.

## Testing

- **Unit tests:**
  - SRT writer and caption segmentation.
  - Romanization on known phrases:
    - Japanese macrons: 東京 → tōkyō, ありがとう → arigatō, and 思う → omou unchanged.
    - Korean sound changes: 같이 → gachi, 감사합니다 → gamsahamnida.
    - Mandarin, Cantonese Yale and Jyutping: 我愛你 → wǒ ài nǐ / ngóh oi néih / ngo5 oi3 nei5.
    - Latin text passes through unchanged.
  - Simplified → Traditional conversion.
  - Lyrics language detection, including Mandarin vs Cantonese.
  - `.lrc` parsing: multiple timestamps, offset, metadata, enhanced tags, empty-line breaks, end-time rules, bilingual and trilingual lines.
  - File matching in batches, including `.lrc` winning over `.txt`, and `song.en.txt` never being read as lyrics.
  - Published files: line-count mismatch → fallback and a report entry.
  - Published translation on a transcribed song: matching with fake Ollama replies, forward-only checks, chorus reuse, joined and shared lines, and fallback to the draft with a report entry.
- **Published translation matching in the accuracy evaluation:** each sample's English lines alone (native lines removed) are given as `--translation`. The score is the share of captions that got the correct English line, judged by pairing on native text against the sample's bilingual `.txt`.
  - Translation: reply validation and fallback, chorus reuse, and English lines passed through, all with fake Ollama responses.
  - `--check` result parsing, report contents and ordering, the hallucination guard on synthetic silence, and the batch failure path (one bad file, the rest succeed, non-zero exit).
  - `pip-audit` clean.
- **Reference timing in the accuracy evaluation** (user decision, 2026-12-17): each song's reference `.lrc` is corrected by its measured offset (corrected time = `.lrc` time + offset; the per-song values are in `evaluate.py`, from the Task 24 diagnosis) when the evaluation reads it. The sample files are not edited.
- **End-to-end on songs:** one Japanese, Korean or Chinese song run three ways: transcribed with `--music`, with plain lyrics, and with an `.lrc`. Check that the captions land on the sung lines in Resolve.
- **End-to-end on long input:** one 1 hr+ video audio file. It must finish, keep the progress display moving, and keep tracks matched.
- **End-to-end batch:** a folder of several songs with mixed matching files. The summary table must be right.
- **End-to-end:** one short real clip per language, checking that the files exist, the counts and timestamps match across tracks, and Resolve imports them.
- **Early translation-quality check (before polishing the rest):**
  - The user supplies one Japanese, Korean or Chinese song **that has a published English translation**, along with that translation's text.
  - kanagul translates the song without seeing the published translation. The two are then compared line by line, with a `gpt-oss:20b` judging pass plus a human (Claude) read, and the lines where the meaning differs are reported to the user.
  - If quality is poor (my call on the order): first tune the prompt and batch size, then try `gpt-oss:20b` as the translator (`--llm`). It runs in phased mode, see GPU memory.

## Left to the builder

- Module layout, the exact prompt wording, and the exact caption-limit and confidence-threshold numbers.
- The Korean pronunciation and romanization libraries, the UniDic variant (full vs lite), and how macrons are produced from cutlet, as long as the output meets the rules and test phrases above.
- How the CUDA libraries reach faster-whisper (pip `nvidia-*` wheels vs a system CUDA install). It must work on the user's machine without manual DLL copying.
- The exact song-mode thresholds (vocal silence level, maximum caption length) and which aligner to use, as long as the rules above hold.
- The `.lrc` edge cases not covered above (malformed lines, out-of-order timestamps). Be lenient, flag what you skip, and never crash.
