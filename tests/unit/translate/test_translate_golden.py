"""Translating an SRT asks the model exactly what the old single pipeline asked."""

import json
from pathlib import Path

import pytest

from audio_tool.translate.pipeline import TranslateOptions, run
from fakes import FakeOllama, FakeUi, texts, timing_lines

CASES = json.loads((Path(__file__).resolve().parents[2] / "fixtures" / "translate_requests.json").read_text("utf-8"))


class RecordingOllama(FakeOllama):
    def __init__(self):
        super().__init__()
        self.requests = []

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        self.requests.append(
            {"model": model, "system": system, "user": user, "temperature": temperature, "schema": schema}
        )
        return super().chat_json(model, system, user, temperature, schema)


@pytest.mark.parametrize("name", CASES)
def test_same_requests_and_english_as_before_the_split(tmp_path, name):
    case = CASES[name]
    for file, text in case["files"].items():
        (tmp_path / file).write_text(text, encoding="utf-8")
    native = tmp_path / f"song.{case['lang']}.srt"
    native.write_bytes(case["srt"].encode("utf-8"))
    ollama = RecordingOllama()
    [result] = run([native], TranslateOptions(music=case["music"], lang=case["lang"]), ollama, FakeUi())
    assert result.status == "ok", result.message
    assert json.loads(json.dumps(ollama.requests)) == case["requests"]
    out = tmp_path / f"song.{case['lang']}-en.srt"
    assert texts(out) == case["english"]
    assert timing_lines(out) == timing_lines(native)
