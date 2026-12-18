"""Records what the translation model is asked, so the split into tools can prove it asks the same.

Run with UPDATE_GOLDEN=1 to rewrite tests/fixtures/translate_requests.json. All text is invented.
"""

import json
import os
from pathlib import Path

import pytest

from audio_tool.common.models import Word
from fakes import FakeOllama, FakeTranscriber, media, texts
from test_pipeline import Rig

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "translate_requests.json"


class RecordingOllama(FakeOllama):
    def __init__(self):
        super().__init__()
        self.requests = []

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        self.requests.append(
            {"model": model, "system": system, "user": user, "temperature": temperature, "schema": schema}
        )
        return super().chat_json(model, system, user, temperature, schema)


def _lines(*timed):
    """One word per caption: (start, end, text); pauses are long enough to split captions."""
    return [Word(s, e, t, 0.9, space_before=True) for s, e, t in timed]


def _ja_song():
    return _lines(
        (0.0, 2.0, "朝の光が窓をたたく"),
        (3.98, 6.0, "まだ眠い目をこすりながら君の名前を呼んだ"),  # 1.98 s gap; 20 characters, wraps
        (8.0, 10.0, "青い自転車で走ろう"),  # 2.00 s gap: a new stanza
        (13.0, 14.0, "ねえ"),  # 3.00 s gap
        (14.0, 14.6, "ride"), (14.6, 15.2, "along"), (15.2, 15.8, "with"), (15.8, 16.4, "me"), (16.4, 17.0, "tonight"),
        (20.0, 22.0, "青い自転車で走ろう"),  # the chorus again
    )  # fmt: skip


def _ko_speech():
    out = [(i * 3.0, i * 3.0 + 1.5, f"오늘은 {i}번 버스를 탔어요.") for i in range(24)]
    out.append((72.0, 75.0, "비가 많이 와서 우산을 하나 더 샀는데 금방 그쳤어요."))
    return _lines(*out)


def _zh_song():
    return _lines((0.0, 2.0, "小貓坐在門口"), (4.5, 6.5, "等著下雨"), (9.0, 11.0, "小貓回家了"))


_LRC = "[00:01.00]赤い傘をさして\n[00:04.00]駅まで歩く\n[00:07.00]\n[00:10.00]猫がついてくる\n[00:13.00]赤い傘をさして\n"

CASES = {
    "ja_song": dict(lang="ja", music=True, words=_ja_song(), files={}),
    "ko_speech": dict(lang="ko", music=False, words=_ko_speech(), files={}),
    "zh_song_published": dict(
        lang="zh", music=True, words=_zh_song(),
        files={"song.en.txt": "A kitten sits by the door\nWaiting\nFor the rain\nThe kitten went home\n"},
    ),
    "ja_lrc_partial": dict(
        lang="ja", music=True, words=None,
        files={"song.lrc": _LRC, "song.txt": "赤い傘をさして\nUnder a red umbrella\n\n猫がついてくる\nA cat follows me\n"},
    ),
    "ja_lrc_by_count": dict(
        lang="ja", music=True, words=None,
        files={"song.lrc": _LRC, "song.en.txt": "Red umbrella up\nWalking to the station\nA cat comes along\nRed umbrella up\n"},
    ),
}  # fmt: skip


def record(case: dict, folder: Path) -> dict:
    m = media(folder)
    for name, text in case["files"].items():
        (folder / name).write_text(text, encoding="utf-8")
    events: list[str] = []
    ollama = RecordingOllama()
    rig = Rig(ollama=ollama, transcriber=FakeTranscriber(events, lang=case["lang"], words=case["words"] or []))
    [result] = rig.run([m], music=case["music"], lang=case["lang"])
    assert result.status == "ok", result.message
    lang = case["lang"]
    return {
        "files": case["files"],
        "lang": lang,
        "music": case["music"],
        "srt": (folder / f"song.{lang}.srt").read_bytes().decode("utf-8"),
        "requests": ollama.requests,
        "english": texts(folder / f"song.{lang}-en.srt"),
    }


def _all(tmp_path: Path) -> dict:
    out = {}
    for name, case in CASES.items():
        folder = tmp_path / name
        folder.mkdir()
        out[name] = record(case, folder)
    return json.loads(json.dumps(out))


def test_requests_match_the_fixture(tmp_path):
    got = _all(tmp_path)
    if os.environ.get("UPDATE_GOLDEN"):
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    assert got == json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.skipif(not FIXTURE.is_file(), reason="fixture not recorded yet")
def test_the_fixture_covers_the_hard_cases():
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    stanzas = [r["user"] for r in cases["ja_song"]["requests"] if '"translations"' in r["system"]]
    assert "朝の光" in stanzas[0] and "まだ眠い" in stanzas[0]  # 1.98 s does not start a stanza
    assert "青い自転車" not in stanzas[0]  # 2.00 s does
    srt = cases["ja_song"]["srt"].replace("\r\n", "\n")
    assert any(a and b and "-->" not in a for a, b in _wrapped_pairs(srt))
    assert len([r for r in cases["ko_speech"]["requests"]]) == 2
    assert cases["ja_lrc_partial"]["requests"] and not cases["ja_lrc_by_count"]["requests"]


def _wrapped_pairs(srt: str):
    for block in srt.strip().split("\n\n"):
        lines = block.split("\n")[2:]
        yield from zip(lines, lines[1:])
