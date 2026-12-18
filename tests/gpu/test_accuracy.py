"""Accuracy against the user's reference timelines and lyrics, from audio only.

Needs samples/ (gitignored, copyrighted: nothing from it is copied here), CUDA and a live Ollama
with qwen3.5:9b and gpt-oss:20b. Anything missing skips. These are expected to FAIL until the
pipeline is tuned: the targets are the user's and are not lowered. The metric table printed with
-s holds numbers and timestamps only.
Run with: uv run pytest tests/gpu/test_accuracy.py -v -s
"""

from __future__ import annotations

from pathlib import Path

import pytest

from audio_tool import evaluate as ev
from audio_tool.translate.ollama_client import OllamaClient

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.ollama]

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def _need_environment() -> None:
    try:
        from audio_tool.transcribe import gpu

        gpu.ensure_cuda_dlls()
        import torch
    except ImportError:
        pytest.skip("torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    import httpx

    try:
        names = [m["name"] for m in httpx.get("http://127.0.0.1:11434/api/tags", timeout=3).json()["models"]]
    except (httpx.HTTPError, KeyError, ValueError):
        pytest.skip("Ollama is not running at 127.0.0.1:11434")
    for model in ("qwen3.5:9b", ev.JUDGE_MODEL):
        if model not in names:
            pytest.skip(f"Ollama does not have {model}")


@pytest.mark.parametrize("spec", ev.SONGS, ids=[s.stem for s in ev.SONGS])
def test_accuracy(spec, tmp_path):
    for ext in (".mp3", ".lrc", ".txt"):
        if not (SAMPLES / f"{spec.stem}{ext}").is_file():
            pytest.skip(f"sample missing: {spec.stem}{ext}")
    _need_environment()
    res = ev.run_song(spec, SAMPLES, tmp_path, OllamaClient())
    assert res is not None
    print("\n" + ev.format_result(res))
    failed = ev.failures(res)
    assert not failed, "; ".join(failed)
