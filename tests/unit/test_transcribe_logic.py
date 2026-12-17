import struct
import subprocess
import sys
import wave
from types import SimpleNamespace as NS

import pytest

from kanagul.config import LOW_ALIGN_CONF, LOW_CONF_LOGPROB
from kanagul.models import Word
from kanagul.transcribe import (
    AlignedLine,
    MonotonicProgress,
    Transcriber,
    _read_wav,
    fill_unplaced,
    lines_from_segments,
    low_conf_spans,
    pick_language,
    words_from_segments,
)


def _w(start, end, word, probability):
    return NS(start=start, end=end, word=word, probability=probability)


def _seg(start, end, words, text="", avg_logprob=-0.2):
    return NS(start=start, end=end, words=words, text=text, avg_logprob=avg_logprob)


def test_import_is_cheap():
    code = (
        "import sys, kanagul.transcribe; "
        "print(sorted(m for m in ('torch', 'faster_whisper', 'stable_whisper', 'ctranslate2')"
        " if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_pick_language_restricted():
    assert pick_language({"fr": 0.6, "ja": 0.3, "zh": 0.1}) == "ja"
    assert pick_language({"yue": 0.5, "zh": 0.4}) == "yue"


def test_pick_language_no_supported_language_raises():
    with pytest.raises(ValueError):
        pick_language({"fr": 0.9, "de": 0.1})


def test_fill_unplaced_interpolates_between_neighbours():
    lines, guessed = fill_unplaced(
        [AlignedLine(0, 2, 0.9), None, None, AlignedLine(8, 10, 0.9)], 12.0
    )
    assert guessed == [1, 2]
    assert [(l.start, l.end) for l in lines[1:3]] == [(2.0, 5.0), (5.0, 8.0)]
    assert lines[0] == AlignedLine(0, 2, 0.9) and lines[3] == AlignedLine(8, 10, 0.9)


def test_fill_unplaced_at_edges():
    lines, guessed = fill_unplaced([None, None, AlignedLine(4, 6, 0.8), None], 30.0)
    assert guessed == [0, 1, 3]
    assert [(l.start, l.end) for l in lines] == [(0.0, 2.0), (2.0, 4.0), (4, 6), (6.0, 14.0)]
    lines, _ = fill_unplaced([AlignedLine(0, 2, 0.8), None], 5.0)
    assert (lines[1].start, lines[1].end) == (2.0, 5.0)


def test_fill_unplaced_guessed_lines_have_zero_confidence():
    lines, _ = fill_unplaced([None], 3.0)
    assert lines == [AlignedLine(0.0, 3.0, 0.0)]


def test_fill_unplaced_overlapping_neighbours_never_go_backwards():
    lines, guessed = fill_unplaced([AlignedLine(0, 5, 0.9), None, AlignedLine(4, 6, 0.9)], 10.0)
    assert guessed == [1]
    assert lines[1].start == 5 and lines[1].end == 5


def test_fill_unplaced_nothing_to_fill():
    aligned = [AlignedLine(0, 1, 0.9), AlignedLine(1, 2, 0.7)]
    assert fill_unplaced(aligned, 5.0) == (aligned, [])
    assert fill_unplaced([], 5.0) == ([], [])


def test_lines_from_segments_maps_in_order_with_confidence():
    segs = [
        _seg(1.0, 2.0, [_w(1.0, 1.5, "a", 0.8), _w(1.5, 2.0, "b", 0.6)]),
        _seg(3.0, 4.0, [_w(3.0, 4.0, "c", 0.9)]),
    ]
    out = lines_from_segments(segs, 2)
    assert out[0] == AlignedLine(1.0, 2.0, pytest.approx(0.7))
    assert out[1] == AlignedLine(3.0, 4.0, pytest.approx(0.9))


def test_lines_from_segments_low_confidence_or_no_words_is_none():
    low = LOW_ALIGN_CONF - 0.1
    segs = [_seg(0, 1, [_w(0, 1, "a", low)]), _seg(1, 2, []), _seg(2, 3, None)]
    assert lines_from_segments(segs, 3) == [None, None, None]


def test_lines_from_segments_count_mismatch_does_not_crash():
    segs = [_seg(0, 1, [_w(0, 1, "a", 0.9)])]
    out = lines_from_segments(segs, 3)
    assert out[0] == AlignedLine(0, 1, 0.9) and out[1:] == [None, None]
    many = [_seg(i, i + 1, [_w(i, i + 1, "x", 0.9)]) for i in range(4)]
    assert len(lines_from_segments(many, 2)) == 2


def test_words_from_segments_flattens_and_strips():
    segs = [
        _seg(0, 2, [_w(0, 1, " hello", 0.9), _w(1, 2, " ", 0.5)]),
        _seg(2, 3, [_w(2, 3, "world ", 0.8)]),
        _seg(3, 4, None),
    ]
    assert words_from_segments(segs) == [Word(0, 1, "hello", 0.9), Word(2, 3, "world", 0.8)]


def test_low_conf_spans_uses_threshold():
    segs = [
        _seg(0, 1, [], text=" keep ", avg_logprob=LOW_CONF_LOGPROB - 0.01),
        _seg(1, 2, [], text="fine", avg_logprob=LOW_CONF_LOGPROB),
        _seg(2, 3, [], text="none", avg_logprob=None),
    ]
    assert low_conf_spans(segs) == [(0, 1, "keep")]


def test_monotonic_progress_never_goes_backwards_and_clamps():
    seen = []
    p = MonotonicProgress(seen.append, duration=10.0)
    for t in [1.0, 3.0, 2.0, 3.0, 12.0, 5.0]:
        p(t)
    p.finish()
    assert seen == [1.0, 3.0, 10.0]
    assert all(isinstance(x, float) for x in seen)


def test_monotonic_progress_finish_reports_duration():
    seen = []
    p = MonotonicProgress(seen.append, duration=4.0)
    p(1.5)
    p.finish()
    assert seen == [1.5, 4.0]


class _FakeModel:
    def __init__(self, segments):
        self.segments = segments
        self.calls = []
        self.model = NS(unload_model=lambda: self.calls.append("unload"))

    def align(self, audio, text, **kw):
        self.calls.append((audio, text, kw))
        return NS(segments=self.segments)


def _write_wav(path, frames, rate=16000, sample=16384):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", sample) * frames)
    return path


def _fake_transcriber(model):
    t = object.__new__(Transcriber)
    t._model = model
    return t


def test_align_skips_blank_lines_and_maps_back(tmp_path):
    fake = _FakeModel([_seg(0, 1, [_w(0, 1, "a", 0.9)]), _seg(2, 3, [_w(2, 3, "b", 0.9)])])
    t = _fake_transcriber(fake)
    out = t.align(_write_wav(tmp_path / "v.wav", 1600), ["la  la", "  ", "da da"], "ja")
    assert out == [AlignedLine(0, 1, 0.9), None, AlignedLine(2, 3, 0.9)]
    audio, text, kw = fake.calls[0]
    assert len(audio) == 1600  # decoded array, not a path
    assert text == "la la\nda da"
    assert kw["language"] == "ja" and kw["original_split"] is True


def test_align_all_blank_does_not_call_model(tmp_path):
    fake = _FakeModel([])
    assert _fake_transcriber(fake).align(tmp_path / "v.wav", ["", " "], "ko") == [None, None]
    assert fake.calls == []


def test_close_unloads_once_and_blocks_further_use(tmp_path):
    fake = _FakeModel([])
    t = _fake_transcriber(fake)
    t.close()
    t.close()
    assert fake.calls == ["unload"]
    with pytest.raises(RuntimeError):
        t.align(tmp_path / "v.wav", ["la"], "ja")


def test_read_wav_reads_only_the_first_seconds(tmp_path):
    path = _write_wav(tmp_path / "t.wav", 16000 * 3)
    pcm = _read_wav(path, 2)
    assert len(pcm) == 32000 and str(pcm.dtype) == "float32"
    assert abs(float(pcm[0]) - 0.5) < 1e-6
    assert len(_read_wav(path)) == 48000


def test_read_wav_rejects_other_rates(tmp_path):
    path = _write_wav(tmp_path / "t.wav", 10, rate=44100)
    with pytest.raises(ValueError, match="t.wav"):
        _read_wav(path)
