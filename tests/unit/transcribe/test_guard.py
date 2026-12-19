import subprocess
import sys

from audio_tool.transcribe.config import SILENCE_DB
from audio_tool.transcribe.guard import apply_guard, lrc_silence_flags
from audio_tool.common.models import Caption, FlagReason, TrackKind

E = lambda quiet: (lambda s, e: -80.0 if any(a <= s < b for a, b in quiet) else -20.0)  # noqa: E731


def _const(db):
    return lambda s, e: db


def test_import_is_pure():
    code = "import sys, audio_tool.transcribe.guard; print('torch' in sys.modules, 'numpy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"


def test_guard_drops_captions_over_silence():
    caps = [Caption(0, 2, "あ"), Caption(10, 12, "ご視聴ありがとうございました")]
    kept, flags = apply_guard(caps, E([(9, 13)]))
    assert [c.text for c in kept] == ["あ"]
    assert flags[0].reason == FlagReason.HALLUCINATION_DROPPED and flags[0].text == "ご視聴ありがとうございました"
    assert len(flags) == 1
    assert flags[0].time == 10 and flags[0].track == TrackKind.NATIVE


def test_guard_keeps_everything_when_voiced():
    caps = [Caption(0, 2, "a"), Caption(2, 4, "b")]
    kept, flags = apply_guard(caps, _const(-20.0))
    assert kept == caps and flags == []


def test_guard_drops_quiet_repeated_runs():
    # 4 identical captions at -40 dB: quiet but above SILENCE_DB (-45), below SILENCE_DB + 10.
    assert SILENCE_DB < -40.0 < SILENCE_DB + 10
    caps = [Caption(0, 2, "intro")] + [Caption(2 + 2 * i, 4 + 2 * i, "la la") for i in range(4)]
    quiet = lambda s, e: -20.0 if s < 2 else -40.0  # noqa: E731
    kept, flags = apply_guard(caps, quiet)
    assert [c.text for c in kept] == ["intro"]
    assert len(flags) == 4
    assert all(f.reason == FlagReason.HALLUCINATION_DROPPED and f.text == "la la" for f in flags)
    assert [f.time for f in flags] == [2, 4, 6, 8]

    # the same run at -20 dB is a real repeated chorus: all kept
    kept, flags = apply_guard(caps, _const(-20.0))
    assert kept == caps and flags == []


def test_guard_quiet_run_of_two_is_kept():
    caps = [Caption(0, 2, "la"), Caption(2, 4, "la"), Caption(4, 6, "other")]
    kept, flags = apply_guard(caps, _const(-40.0))
    assert kept == caps and flags == []


def test_guard_run_with_one_loud_caption_is_kept():
    caps = [Caption(2 * i, 2 * i + 2, "la") for i in range(4)]
    energy = lambda s, e: -20.0 if s == 4 else -40.0  # noqa: E731
    kept, flags = apply_guard(caps, energy)
    assert kept == caps and flags == []


def test_guard_run_ignores_surrounding_whitespace():
    caps = [Caption(0, 2, "la"), Caption(2, 4, " la "), Caption(4, 6, "la")]
    kept, flags = apply_guard(caps, _const(-40.0))
    assert kept == [] and len(flags) == 3


def test_guard_calls_energy_once_per_caption():
    calls = []
    caps = [Caption(2 * i, 2 * i + 2, "la") for i in range(5)]
    apply_guard(caps, lambda s, e: calls.append((s, e)) or -20.0)
    assert calls == [(c.start, c.end) for c in caps]


def test_guard_does_not_mutate_input():
    caps = [Caption(0, 2, "a"), Caption(10, 12, "b")]
    before = list(caps)
    apply_guard(caps, E([(9, 13)]))
    assert caps == before


def test_guard_empty():
    assert apply_guard([], _const(-80.0)) == ([], [])


def test_lrc_silence_flags_only_flags():
    caps = [Caption(0, 2, "あ"), Caption(10, 12, "い"), Caption(12, 14, "う")]
    before = [Caption(c.start, c.end, c.text) for c in caps]
    flags = lrc_silence_flags(caps, E([(9, 13)]))
    assert caps == before
    assert [(f.caption, f.time, f.text, f.reason) for f in flags] == [
        (1, 10, "い", FlagReason.LRC_OVER_SILENCE),
        (2, 12, "う", FlagReason.LRC_OVER_SILENCE),
    ]
    assert all(f.track == TrackKind.NATIVE for f in flags)


def test_lrc_silence_flags_quiet_repeats_are_not_flagged():
    caps = [Caption(2 * i, 2 * i + 2, "la") for i in range(4)]
    assert lrc_silence_flags(caps, _const(-40.0)) == []
