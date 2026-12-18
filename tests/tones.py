"""Small WAV files for tests, made from numbers."""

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
