"""Small sound and video files for tests."""

import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 44100


def wav(path: Path, left, right=None, rate: int = RATE) -> Path:
    right = left if right is None else right
    pcm = np.stack([left, right], axis=1)
    data = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)
    return path


def sine(seconds: float, amp: float, rate: int = RATE):
    t = np.arange(int(seconds * rate)) / rate
    return amp * np.sin(2 * np.pi * 440 * t)


def video(path: Path, seconds: float = 2.0, tones: tuple[int, ...] = (440,), rate: int = 44100) -> Path:
    """A small clip made by ffmpeg, with one stereo audio track per tone."""
    args = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=s=64x64:r=10:d={seconds}"]
    for hz in tones:
        args += ["-f", "lavfi", "-i", f"sine=f={hz}:r={rate}:d={seconds}"]
    for track in range(len(tones) + 1):
        args += ["-map", str(track)]
    subprocess.run([*args, "-ac", "2", str(path)], check=True)
    return path
