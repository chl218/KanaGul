# Lyrics and translation files

`transcribe` and `translate` pick up these files when they are next to the media file or the SRT and named
after it. Case does not matter. `song` is the name without the language, so `song.ja.srt` also finds
`song.en.txt`.

| File | Used by | Meaning |
|---|---|---|
| `song.lrc` | both | lyrics with times, used as the native captions (an `.lrc` wins over a `.txt`) |
| `song.txt` | both | lyrics without times; Whisper aligns them to the audio |
| `song.roman.txt` | `transcribe` | published romanization, used instead of the generated one |
| `song.en.txt` | `translate` | published English translation, used instead of the model's |

To name a file yourself for a single input, use `--lyrics` or `--roman` (`transcribe`) or `--translation`
(`translate`).

## Which file wins

1. `--roman` or `--translation`
2. `song.roman.txt` or `song.en.txt`
3. a `song.txt` that also holds the romanization or the English
4. lines embedded in the `.lrc`

## A `song.txt` with several languages

- If native and English lines alternate (a native line, then its Latin line), the file is split into lyrics
  and translation.
- If every block is native, romanization, English (3 lines each), it is split into all three. Which Latin
  line is the romanization is decided by length: about one syllable per native character.
- When an `.lrc` is the lyrics, a `song.txt` in either shape still supplies your published lines.
  `transcribe` takes the romanization and `translate` the English. Lines are paired by their native text, so
  repeated choruses all get theirs. A line with no match is generated, and the report says "N of M lines
  matched". A `.txt` in neither shape is ignored when there is an `.lrc`.

## Published English without lyrics

`song.en.txt` or `--translation` still fills the English track. `translate` drafts its own translation, then
matches the file's lines to the captions stanza by stanza. Captions the file does not cover keep the draft
and are listed in the report as "not from the published translation". The report's sources line says how
many captions came from the file. Native lines in the file (a bilingual copy) only help the matching.

A `song.roman.txt` is ignored without lyrics.

## Good to know

- `transcribe` writes no English. When it finds some, its report tells you to run `audio-tool translate`.
- Lyrics given to `transcribe` with `--lyrics` from another folder are not visible to `translate`, which then
  matches published English by stanza instead of line by line. Keep them beside the SRT to avoid that.
- Write repeats (choruses) out in full in plain lyrics; "x2" markers are not expanded.
- Files from Notepad (UTF-8 with BOM, CRLF) are fine. A file that is not UTF-8 (Shift-JIS, Big5) fails only
  that input, with a message naming the file. Save it as UTF-8 and run again.
