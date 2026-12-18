# Importing into DaVinci Resolve

1. A Resolve timeline starts at 01:00:00:00, so `transcribe` adds `--timeline-start` (default `01:00:00`) to
   every SRT time. Its report's times stay relative to the audio, and `translate` keeps the times it is
   given. If your timeline starts elsewhere, pass the matching `HH:MM:SS[.mmm]`; `--timeline-start 0` writes
   zero-based SRTs. Frame timecodes (`HH:MM:SS:FF`) are refused because the frame rate is unknown, so give
   seconds instead.
2. Import each SRT into the Media Pool (File > Import > Media), then right-click it and choose "Insert
   Selected Subtitles to Timeline Using Timecode". Do this once per SRT, so the native, romanized and
   English lines are separate tracks that can be styled and toggled separately.
3. In each track's subtitle style choose a font that covers CJK, for example Yu Gothic, Malgun Gothic or
   Microsoft JhengHei. The default font shows boxes instead of Japanese or Korean.

The SRTs are UTF-8 without a BOM. If Resolve shows garbled CJK text, report it: the plan is to switch to a
BOM then.
