import json
import re
from pathlib import Path

import pytest

from audio_tool.audio import MediaError
from audio_tool.config import LEAD_S, LINGER_S, MAX_CAPTION_MUSIC_S, PHASED_MODEL_BYTES
from audio_tool.models import Word, TrackKind
from audio_tool.ollama_client import OllamaUnavailable
from audio_tool.pipeline import Engines, RunOptions, existing_outputs, needs_phased, run
from audio_tool.transcribe import AlignedLine, Transcript

JA_WORDS = [
    Word(0.0, 1.0, "こんにちは", 0.9),
    Word(2.0, 3.0, "世界", 0.9),
    Word(4.0, 5.0, "さようなら", 0.9),
]


class FakeAudio:
    def __init__(self, durations=None):
        self.durations = durations or {}
        self.dsts: list[Path] = []

    def probe_duration(self, src):
        d = self.durations.get(src.name, 60.0)
        if isinstance(d, Exception):
            raise d
        return d

    def extract_audio(self, src, dst, rate, channels):
        self.dsts.append(dst)
        return dst


class FakeTranscriber:
    def __init__(self, events, lang="ja", words=None, aligned=None):
        self.events = events
        self.lang = lang
        self.words = JA_WORDS if words is None else words
        self.aligned = aligned
        self.detect_calls = 0
        self.align_calls: list[list[str]] = []
        self.condition_calls: list[bool] = []
        self.threshold_calls: list[float | None] = []

    def detect_language(self, wav16):
        self.detect_calls += 1
        return self.lang

    def transcribe(self, wav16, lang, vad, on_progress, condition_on_previous_text=True, low_conf_logprob=None):
        self.condition_calls.append(condition_on_previous_text)
        self.threshold_calls.append(low_conf_logprob)
        self.events.append("transcribe")
        on_progress(1.0)
        return Transcript(lang, list(self.words), [(2.0, 3.0, "世界")])

    def align(self, wav16, lines, lang):
        self.align_calls.append(list(lines))
        if self.aligned is not None:
            return self.aligned
        return [AlignedLine(i * 3.0, i * 3.0 + 2.0, 0.9) for i in range(len(lines))]

    def close(self):
        self.events.append("close")


class FakeSeparator:
    def __init__(self):
        self.closed = False

    def separate(self, wav44, out_dir):
        return out_dir / "vocals.wav"

    def close(self):
        self.closed = True


class FakeOllama:
    def __init__(self, events=None, sizes=None, fail_first=0, crash=None, forbid=False, audio=None):
        self.events = events if events is not None else []
        self.sizes = sizes or {}
        self.fail_first = fail_first
        self.crash = crash
        self.forbid = forbid
        self.audio = audio
        self.translate_calls: list[str] = []
        self.check_calls: list[str] = []
        self.match_calls: list[str] = []
        self.unloaded: list[str] = []
        self.attempts = 0
        self.items = 0

    def list_models(self):
        assert not self.forbid, "Ollama must not be called"
        return self.sizes

    def unload(self, model):
        assert not self.forbid
        self.events.append(f"unload:{model}")
        self.unloaded.append(model)

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        assert not self.forbid, "Ollama must not be called"
        self.attempts += 1
        if self.attempts <= self.fail_first:
            raise OllamaUnavailable("HTTP 500")
        if self.crash:
            raise self.crash
        ids = [int(m) for m in re.findall(r"^\[(\d+)\]", user, re.M)]
        if '"summary"' in system:  # the whole-song meaning pass of music mode
            return json.dumps({"summary": "A song.", "perspective": "I to you", "notes": []})
        if '"matches"' in system:  # published translation matching: caption n -> the window's n-th line, if any
            self.match_calls.append(user)
            window = [int(k) for k in re.findall(r"^L(\d+):", user, re.M)]
            ns = [int(m) for m in re.findall(r"^(\d+): ", user, re.M)]
            return json.dumps({"matches": [{"n": n, "lines": window[n - 1 : n]} for n in ns]})
        if '"translations"' in system:
            self.events.append("translate")
            if self.audio is not None:
                self.events.append(f"tmp-alive:{all(d.parent.is_dir() for d in self.audio.dsts)}")
            self.translate_calls.append(user)
            out = []
            for n in ids:  # requests number their items from 1, so the fake counts items itself
                self.items += 1
                out.append({"n": n, "en": f"T{self.items}"})
            return json.dumps({"translations": out})
        self.events.append("check")
        self.check_calls.append(user)
        return json.dumps({"results": [{"n": n, "ok": True, "reason": ""} for n in ids]})


class FakeUi:
    def __init__(self):
        self.warnings: list[str] = []
        self.finished = []
        self.stages: list[str] = []

    def file_start(self, media, index, total):
        pass

    def stage(self, media, name):
        self.stages.append(name)

    def progress(self, media, done, total):
        pass

    def file_finish(self, result):
        self.finished.append(result)

    def warn(self, message):
        self.warnings.append(message)


def make_opts(**kw):
    base = dict(
        music=False, lyrics=None, translation=None, roman=None, realign=False, check=False,
        check_llm="gpt-oss:20b", lang=None, cantonese_style="yale", out=None, no_romaji=False,
        no_translate=False, llm="qwen3.5:9b", ollama_url="http://localhost:11434",
        whisper_model="large-v3", overwrite=False, quiet=True,
    )  # fmt: skip
    base.update(kw)
    return RunOptions(**base)


class Rig:
    def __init__(self, **kw):
        self.events = []
        self.audio = kw.pop("audio", None) or FakeAudio()
        self.transcriber = kw.pop("transcriber", None) or FakeTranscriber(self.events)
        self.ollama = kw.pop("ollama", None) or FakeOllama(self.events, audio=self.audio)
        self.separator = FakeSeparator()
        self.sleeps: list[float] = []
        self.factory_calls = 0
        self.ui = FakeUi()

    def engines(self):
        def tf():
            self.factory_calls += 1
            return self.transcriber

        return Engines(
            transcriber_factory=tf,
            separator_factory=lambda: self.separator,
            energy_factory=lambda p: (lambda s, e: -20.0),
            ollama=self.ollama,
            audio=self.audio,
            sleep=self.sleeps.append,
        )

    def run(self, inputs, **opt_kw):
        return run(inputs, make_opts(**opt_kw), self.engines(), self.ui)


def media(tmp_path, name="song.mp3"):
    p = tmp_path / name
    p.write_bytes(b"x")
    return p


def srt_blocks(path: Path):
    text = path.read_bytes().decode("utf-8")
    return [b.split("\r\n") for b in text.strip().split("\r\n\r\n")]


def timing_lines(path: Path):
    return [b[1] for b in srt_blocks(path)]


def texts(path: Path):
    return ["\n".join(b[2:]) for b in srt_blocks(path)]


def test_japanese_transcription_writes_three_matched_tracks(tmp_path):
    m = media(tmp_path)
    rig = Rig()
    [res] = rig.run([m])
    assert res.status == "ok" and res.lang == "ja"
    assert res.sources == {TrackKind.NATIVE: "transcribed", TrackKind.ROMAN: "generated", TrackKind.EN: "generated"}
    for suffix in ("ja", "ja-romaji", "ja-en"):
        assert (tmp_path / f"song.{suffix}.srt").exists()
    assert (tmp_path / "song.kanagul-report.txt").exists()
    native = timing_lines(tmp_path / "song.ja.srt")
    assert len(native) == 3 == res.captions
    assert timing_lines(tmp_path / "song.ja-romaji.srt") == native
    assert timing_lines(tmp_path / "song.ja-en.srt") == native
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", "T3"]
    assert texts(tmp_path / "song.ja-romaji.srt")[0].startswith("konnichi")


def test_lrc_with_published_translation_uses_it_verbatim(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text("[00:00.00]こんにちは\n[00:10.00]世界\n", encoding="utf-8")
    (tmp_path / "song.en.txt").write_text("Hello there\nThe world\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.status == "ok"
    assert res.sources[TrackKind.NATIVE] == "lrc"
    assert res.sources[TrackKind.EN] == "published"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello there", "The world"]
    assert rig.ollama.translate_calls == []
    assert rig.ollama.match_calls == []
    assert rig.transcriber.detect_calls == 0


def test_published_count_mismatch_falls_back_and_reports(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text("[00:00.00]こんにちは\n[00:10.00]世界\n", encoding="utf-8")
    (tmp_path / "song.en.txt").write_text("only one\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.EN] == "generated"
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2"]
    assert "published file ignored" in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_published_roman_file_is_used(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n世界\n", encoding="utf-8")
    (tmp_path / "song.roman.txt").write_text("kon\nsekai\n", encoding="utf-8")
    [res] = Rig().run([m])
    assert res.sources[TrackKind.ROMAN] == "published"
    assert texts(tmp_path / "song.ja-romaji.srt") == ["kon", "sekai"]


def test_bilingual_lrc_translation_used(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(
        "[00:00.00]こんにちは\n[00:00.00]Hello\n[00:10.00]世界\n[00:10.00]World\n", encoding="utf-8"
    )
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.EN] == "lrc-embedded"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "World"]
    assert rig.ollama.translate_calls == []


def test_bilingual_txt_pairs_are_published_and_en_txt_wins(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n\n世界\nWorld\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert rig.transcriber.align_calls == [["こんにちは", "世界"]]
    assert res.sources[TrackKind.NATIVE] == "lyrics"
    assert res.sources[TrackKind.EN] == "published"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "World"]
    assert rig.ollama.translate_calls == []
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "native + Latin line pairs" in report
    assert "English" not in report

    (tmp_path / "song.en.txt").write_text("One\nTwo\n", encoding="utf-8")
    rig2 = Rig()
    rig2.run([m], overwrite=True)
    assert texts(tmp_path / "song.ja-en.srt") == ["One", "Two"]
    assert "song.en.txt used instead" in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_published_roman_without_lyrics_is_ignored_with_warning(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.roman.txt").write_text("kon\nsekai\nsayo\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.ROMAN] == "generated"
    assert texts(tmp_path / "song.ja-romaji.srt")[0].startswith("konnichi")
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "published file ignored: no lyrics to pair with (song.roman.txt)" in report
    assert any("no lyrics to pair with" in w for w in rig.ui.warnings)


def test_transcribed_song_takes_english_from_published_translation(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.en.txt").write_text("Hello\nWorld\nGoodbye\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.status == "ok"
    assert res.sources[TrackKind.NATIVE] == "transcribed"
    assert res.sources[TrackKind.ROMAN] == "generated"
    assert res.sources[TrackKind.EN] == "published (3/3 captions from song.en.txt)"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "World", "Goodbye"]
    assert texts(tmp_path / "song.ja-romaji.srt")[0].startswith("konnichi")
    assert timing_lines(tmp_path / "song.ja-en.srt") == timing_lines(tmp_path / "song.ja.srt")
    assert rig.ollama.translate_calls and len(rig.ollama.match_calls) == 1  # drafts first, then matching
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "published file ignored" not in report
    assert "en=published (3/3 captions from song.en.txt)" in report
    assert "translate=qwen3.5:9b" in report  # the drafts and the matching used it


def test_transcribed_song_unmatched_caption_gets_draft_flag_and_check(tmp_path):
    m = media(tmp_path)
    rig = Rig()
    en = tmp_path / "mine.en.txt"
    en.write_text("Hello\nWorld\n", encoding="utf-8")
    [res] = rig.run([m], translation=en, check=True)
    assert res.sources[TrackKind.EN] == "published (2/3 captions from mine.en.txt)"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "World", "T3"]
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert report.count("not from the published translation") == 1
    assert "detail: T3" in report
    [checked] = rig.ollama.check_calls
    assert "さようなら" in checked and "こんにちは" not in checked


def test_language_comes_from_lyrics_not_audio(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("안녕하세요\n세계\n", encoding="utf-8")
    rig = Rig(transcriber=FakeTranscriber([], lang="ja"))
    [res] = rig.run([m])
    assert res.lang == "ko"
    assert rig.transcriber.detect_calls == 0
    assert (tmp_path / "song.ko-romaji.srt").exists()


def test_lang_flag_overrides_lyrics_detection(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n", encoding="utf-8")
    [res] = Rig().run([m], lang="en", no_translate=True)
    assert res.lang == "en"
    assert (tmp_path / "song.en.srt").exists()
    assert not (tmp_path / "song.en-romaji.srt").exists()


def test_existing_outputs_skip_without_overwrite(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.ja.srt").write_text("old", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.status == "skipped"
    assert rig.factory_calls == 0
    assert (tmp_path / "song.ja.srt").read_text(encoding="utf-8") == "old"
    [res2] = Rig().run([m], overwrite=True)
    assert res2.status == "ok"


def test_existing_outputs_matching(tmp_path):
    m = media(tmp_path, "a.b [x].mp3")
    for name in ("a.b [x].ja.srt", "a.b [x].ja-romaji.srt", "a.b [x].english.srt", "a.b [x].mp3.srt", "other.ja.srt"):
        (tmp_path / name).write_text("x")
    found = sorted(p.name for p in existing_outputs(m, tmp_path))
    assert found == ["a.b [x].ja-romaji.srt", "a.b [x].ja.srt"]
    assert existing_outputs(m, tmp_path / "missing") == []


def test_batch_continues_after_failure_and_reports_failed(tmp_path):
    m1, m2 = media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")
    rig = Rig(audio=FakeAudio({"a.mp3": MediaError("a.mp3: no audio stream")}))
    r1, r2 = rig.run([m1, m2])
    assert r1.status == "failed" and "a.mp3" in r1.message
    assert r2.status == "ok"
    assert [r.status for r in rig.ui.finished] == ["failed", "ok"]


def test_bad_lyrics_encoding_fails_only_that_file(tmp_path):
    m1, m2 = media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")
    (tmp_path / "a.txt").write_bytes("こんにちは\n世界\n".encode("shift_jis"))
    r1, r2 = Rig().run([m1, m2])
    assert r1.status == "failed" and "a.txt" in r1.message
    assert r2.status == "ok"


def test_model_loaded_once_per_batch(tmp_path):
    ms = [media(tmp_path, f"s{i}.mp3") for i in range(3)]
    rig = Rig()
    results = rig.run(ms)
    assert [r.status for r in results] == ["ok"] * 3
    assert rig.factory_calls == 1
    assert rig.events.count("close") == 1  # closed once, at the end of the run


def test_needs_phased():
    big = PHASED_MODEL_BYTES + 1
    sizes = {"qwen3.5:9b": int(6.6e9), "gpt-oss:20b": int(13e9)}
    assert not needs_phased(make_opts(), sizes)
    assert needs_phased(make_opts(check=True), sizes)
    assert needs_phased(make_opts(llm="gpt-oss:20b"), sizes)
    assert needs_phased(make_opts(llm="big"), {"big": big})
    assert not needs_phased(make_opts(), {})


def test_phased_mode_order(tmp_path):
    ms = [media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")]
    audio = FakeAudio()
    events: list[str] = []
    ollama = FakeOllama(events, sizes={"qwen3.5:9b": int(6.6e9), "gpt-oss:20b": int(13e9)}, audio=audio)
    rig = Rig(audio=audio, ollama=ollama, transcriber=FakeTranscriber(events))
    results = rig.run(ms, check=True)
    assert [r.status for r in results] == ["ok", "ok"]
    assert events == [
        "transcribe", "transcribe", "close",
        "translate", "tmp-alive:True", "translate", "tmp-alive:True",
        "unload:qwen3.5:9b",
        "check", "check",
    ]  # fmt: skip
    assert all(not d.parent.exists() for d in audio.dsts)
    assert (tmp_path / "a.kanagul-report.txt").exists() and (tmp_path / "b.ja-en.srt").exists()


def test_cantonese_lrc_traditional_and_yale(tmp_path):
    m = media(tmp_path, "a.mp3")
    (tmp_path / "a.lrc").write_text("[00:00.00]我爱你\n[00:05.00]佢哋喺度\n", encoding="utf-8")
    [res] = Rig().run([m], no_translate=True)
    assert res.status == "ok" and res.lang == "yue"
    assert texts(tmp_path / "a.yue.srt")[0] == "我愛你"
    assert texts(tmp_path / "a.yue-yale.srt")[0] == "ngóh oi néih"


def test_mandarin_lrc_gives_zh_pinyin_tracks(tmp_path):
    m = media(tmp_path, "a.mp3")
    (tmp_path / "a.lrc").write_text("[00:00.00]我爱你\n[00:05.00]再见\n", encoding="utf-8")
    [res] = Rig().run([m], no_translate=True)
    assert res.status == "ok" and res.lang == "zh"
    assert texts(tmp_path / "a.zh.srt")[0] == "我愛你"
    assert texts(tmp_path / "a.zh-pinyin.srt")[0] == "wǒ ài nǐ"


def test_chinese_detected_from_audio_is_processed(tmp_path):
    m = media(tmp_path)
    rig = Rig(transcriber=FakeTranscriber([], lang="zh"))
    [res] = rig.run([m], no_translate=True)
    assert res.status == "ok" and res.lang == "zh"
    assert (tmp_path / "song.zh.srt").exists() and (tmp_path / "song.zh-pinyin.srt").exists()


def test_no_translate_needs_no_ollama(tmp_path):
    m = media(tmp_path)
    rig = Rig(ollama=FakeOllama(forbid=True))
    [res] = rig.run([m], no_translate=True)
    assert res.status == "ok"
    assert not (tmp_path / "song.ja-en.srt").exists()
    assert (tmp_path / "song.ja-romaji.srt").exists()


def test_no_translate_with_check_still_runs_phased_for_big_check_model(tmp_path):
    events: list[str] = []
    ollama = FakeOllama(events, sizes={"qwen3.5:9b": int(6.6e9), "gpt-oss:20b": int(13e9)})
    rig = Rig(ollama=ollama, transcriber=FakeTranscriber(events))
    [res] = rig.run([media(tmp_path)], no_translate=True, check=True)
    assert res.status == "ok"
    assert "unload:qwen3.5:9b" in events  # only the phased runner unloads before the check pass


def test_no_romaji_skips_roman_track(tmp_path):
    [res] = Rig().run([media(tmp_path)], no_romaji=True)
    assert res.status == "ok" and TrackKind.ROMAN not in res.sources
    assert not (tmp_path / "song.ja-romaji.srt").exists()


def test_native_srt_written_even_if_translation_crashes(tmp_path):
    m = media(tmp_path)
    rig = Rig(ollama=FakeOllama(crash=RuntimeError("boom")))
    [res] = rig.run([m])
    assert res.status == "failed" and res.message.startswith("english:") and "boom" in res.message
    assert (tmp_path / "song.ja.srt").exists()
    assert (tmp_path / "song.ja-romaji.srt").exists()
    assert not (tmp_path / "song.ja-en.srt").exists()
    assert "boom" in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_temp_dirs_removed_on_success_and_failure(tmp_path):
    m1, m2 = media(tmp_path, "a.mp3"), media(tmp_path, "b.mp3")
    audio = FakeAudio()
    rig = Rig(audio=audio, ollama=FakeOllama(crash=RuntimeError("boom")))
    rig.run([m1], no_translate=False)
    rig2 = Rig(audio=audio)
    rig2.run([m2])
    assert audio.dsts
    assert all(not d.parent.exists() for d in audio.dsts)


def test_music_mode_separates_and_guards(tmp_path):
    m = media(tmp_path)
    audio = FakeAudio()
    rig = Rig(audio=audio)
    [res] = rig.run([m], music=True)
    assert res.status == "ok"
    names = [d.name for d in audio.dsts]
    assert names == ["audio16.wav", "audio44.wav", "vocals16.wav"]
    assert "separate" in rig.ui.stages


def test_music_job_transcribes_without_previous_text_conditioning(tmp_path):
    tr = FakeTranscriber([])
    Rig(transcriber=tr).run([media(tmp_path)], music=True)
    assert tr.condition_calls == [False]


def test_low_confidence_threshold_depends_on_the_mode(tmp_path):
    from audio_tool.config import LOW_CONF_LOGPROB, LOW_CONF_LOGPROB_MUSIC

    tr = FakeTranscriber([])
    Rig(transcriber=tr).run([media(tmp_path)], music=True)
    Rig(transcriber=tr).run([media(tmp_path, "talk.mp3")])
    assert tr.threshold_calls == [LOW_CONF_LOGPROB_MUSIC, LOW_CONF_LOGPROB]


def test_speech_job_keeps_previous_text_conditioning(tmp_path):
    tr = FakeTranscriber([])
    Rig(transcriber=tr).run([media(tmp_path)])
    assert tr.condition_calls == [True]


def test_guard_drops_silent_captions_in_music_mode(tmp_path):
    m = media(tmp_path)
    rig = Rig()
    eng = rig.engines()
    eng.energy_factory = lambda p: (lambda s, e: -80.0 if s == 2.0 else -20.0)
    [res] = run([m], make_opts(music=True), eng, rig.ui)
    assert res.captions == 2
    assert res.flags >= 1
    assert "dropped by hallucination guard" in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_check_skips_published_indices_by_caption_number(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(
        "[00:00.00]こんにちは\n[00:00.00]Hello\n[00:10.00]世界\n[00:20.00]愛\n", encoding="utf-8"
    )
    rig = Rig()
    [res] = rig.run([m], check=True)
    assert res.status == "ok"
    assert texts(tmp_path / "song.ja-en.srt")[0] == "Hello"
    sent = "\n".join(rig.ollama.check_calls)
    assert "こんにちは" not in sent  # caption 1 is published, so it is not checked
    assert "世界" in sent and "愛" in sent


def test_guessed_lines_are_clamped_to_music_max(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text("こんにちは\n世界\nさようなら\n", encoding="utf-8")
    aligned = [AlignedLine(0.0, 2.0, 0.9), None, AlignedLine(50.0, 52.0, 0.9)]
    rig = Rig(transcriber=FakeTranscriber([], aligned=aligned))
    [res] = rig.run([m], no_translate=True)
    assert res.status == "ok"
    blocks = timing_lines(tmp_path / "song.ja.srt")
    start, end = blocks[1].split(" --> ")

    def secs(t):
        h, mi, rest = t.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000

    assert secs(end) - secs(start) <= MAX_CAPTION_MUSIC_S + LEAD_S + LINGER_S + 0.001  # written times carry lead and linger
    assert "lyric line placed with low confidence" in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_ollama_500_after_model_switch_is_retried(tmp_path):
    m = media(tmp_path)
    rig = Rig(ollama=FakeOllama(fail_first=2))
    [res] = rig.run([m])
    assert res.status == "ok"
    assert texts(tmp_path / "song.ja-en.srt") == ["T1", "T2", "T3"]
    assert rig.sleeps == [2.0, 2.0]


def test_ollama_retry_gives_up_after_three_tries(tmp_path):
    m = media(tmp_path)
    rig = Rig(ollama=FakeOllama(fail_first=99))
    [res] = rig.run([m])
    assert res.status == "ok"
    assert texts(tmp_path / "song.ja-en.srt") == ["[translation failed]"] * 3
    assert rig.ollama.attempts == 3
    assert rig.sleeps == [2.0, 2.0]


def test_ollama_down_at_listing_does_not_stop_run(tmp_path):
    class Down(FakeOllama):
        def list_models(self):
            raise OllamaUnavailable("down")

    rig = Rig(ollama=Down())
    [res] = rig.run([media(tmp_path)])
    assert res.status == "ok"
    assert any("down" in w for w in rig.ui.warnings)


LRC3 = "[00:00.00]こんにちは\n[00:10.00]さよなら\n[00:20.00]こんにちは\n"


def test_lrc_with_bilingual_txt_uses_txt_translation(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n\nさよなら\nGoodbye\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.NATIVE] == "lrc"
    assert res.sources[TrackKind.EN] == "published"
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "Goodbye", "Hello"]
    assert rig.ollama.translate_calls == []
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "song.txt (native + Latin line pairs)" in report
    assert "3 of 3 lines matched" in report


def test_lrc_with_partial_txt_match_generates_rest(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    out = texts(tmp_path / "song.ja-en.srt")
    assert out[0] == "Hello" and out[2] == "Hello"
    assert out[1] not in ("Hello", "Goodbye") and out[1].startswith("T")
    assert "2 of 3 lines matched" in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_en_txt_beats_sibling_txt(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n\nさよなら\nGoodbye\n", encoding="utf-8")
    (tmp_path / "song.en.txt").write_text("One\nTwo\nThree\n", encoding="utf-8")
    Rig().run([m])
    assert texts(tmp_path / "song.ja-en.srt") == ["One", "Two", "Three"]


def test_lrc_with_trilingual_txt_uses_roman_and_en(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text(
        "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\n"
        "さよなら\nsayonara\nGoodbye for now my dear friend\n",
        encoding="utf-8",
    )
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.ROMAN] == "published"
    assert res.sources[TrackKind.EN] == "published"
    assert texts(tmp_path / "song.ja-romaji.srt") == ["konnichiwa", "sayonara", "konnichiwa"]
    assert texts(tmp_path / "song.ja-en.srt")[1] == "Goodbye for now my dear friend"
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "native + romanization + English triples" in report
    assert "3 of 3 lines matched" in report


def test_txt_lyrics_trilingual_without_lrc(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.txt").write_text(
        "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\n"
        "さよなら\nsayonara\nGoodbye for now my dear friend\n",
        encoding="utf-8",
    )
    rig = Rig()
    [res] = rig.run([m])
    assert rig.transcriber.align_calls == [["こんにちは", "さよなら"]]
    assert texts(tmp_path / "song.ja-romaji.srt") == ["konnichiwa", "sayonara"]
    assert texts(tmp_path / "song.ja-en.srt") == ["Good afternoon to you all friends", "Goodbye for now my dear friend"]
    assert rig.ollama.translate_calls == []


def test_plain_txt_beside_lrc_is_ignored_silently(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nさよなら\nこんにちは\n", encoding="utf-8")
    rig = Rig()
    [res] = rig.run([m])
    assert res.sources[TrackKind.EN] == "generated"
    assert rig.ui.warnings == []


def _sibling_run(tmp_path, lrc, txt):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(lrc, encoding="utf-8")
    (tmp_path / "song.txt").write_text(txt, encoding="utf-8")
    rig = Rig()
    rig.run([m])
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    return texts(tmp_path / "song.ja-en.srt"), report, rig


def test_lrc_fragments_get_the_whole_published_line(tmp_path):
    lrc = "[00:00.00]こんに\n[00:05.00]ちは\n[00:10.00]さよ\n[00:15.00]な\n[00:20.00]ら\n"
    txt = "こんにちは\nHello there\n\nさよなら\nGoodbye now\n"
    out, report, rig = _sibling_run(tmp_path, lrc, txt)
    assert out == ["Hello there"] * 2 + ["Goodbye now"] * 3
    assert "5 of 5 lines matched (0 exact, 5 fragments, 0 joined)" in report
    assert rig.ollama.translate_calls == []


def test_lrc_line_joining_published_lines(tmp_path):
    lrc = "[00:00.00]こんにちはさようなら\n[00:10.00]ありがとう\n"
    txt = "こんにちは\nHello\n\nさようなら\nGoodbye\n\nありがとう\nThanks\n"
    out, report, _ = _sibling_run(tmp_path, lrc, txt)
    assert out == ["Hello Goodbye", "Thanks"]
    assert "2 of 2 lines matched (1 exact, 0 fragments, 1 joined)" in report


def test_longest_span_preferred(tmp_path):
    # "あい" joined with "う" equals the published "あいう"; the 3-line span must win over a 2-line one
    lrc = "[00:00.00]あ\n[00:05.00]い\n[00:10.00]う\n"
    txt = "あい\nShort\n\nあいう\nLong\n\nう\nOne\n"
    out, _, _ = _sibling_run(tmp_path, lrc, txt)
    assert out == ["Long"] * 3


def test_chorus_repeated_with_fragments(tmp_path):
    lrc = "[00:00.00]こんに\n[00:05.00]ちは\n[00:10.00]さよなら\n[00:15.00]こんに\n[00:20.00]ちは\n"
    txt = "こんにちは\nHello\n\nさよなら\nBye\n"
    out, report, _ = _sibling_run(tmp_path, lrc, txt)
    assert out == ["Hello", "Hello", "Bye", "Hello", "Hello"]
    assert "5 of 5 lines matched (1 exact, 4 fragments, 0 joined)" in report


def test_partial_substring_does_not_match(tmp_path):
    lrc = "[00:00.00]こんに\n[00:10.00]ちはさ\n"
    txt = "こんにちは\nHello\n\nさようなら\nGoodbye\n"
    out, report, rig = _sibling_run(tmp_path, lrc, txt)
    assert out == ["T1", "T2"]
    assert "0 of 2 lines matched" in report


def test_trilingual_fragments_and_joins_carry_roman(tmp_path):
    lrc = "[00:00.00]こんに\n[00:05.00]ちは\n[00:10.00]さよならありがとう\n"
    txt = (
        "こんにちは\nkonnichiwa\nGood afternoon to you all friends\n\n"
        "さよなら\nsayonara\nGoodbye for now my dear friend\n\n"
        "ありがとう\narigatou\nThank you so very much indeed\n"
    )
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(lrc, encoding="utf-8")
    (tmp_path / "song.txt").write_text(txt, encoding="utf-8")
    Rig().run([m])
    assert texts(tmp_path / "song.ja-romaji.srt") == ["konnichiwa", "konnichiwa", "sayonara arigatou"]


def _first_times(path: Path):
    return [b[1].split(" --> ")[0] for b in srt_blocks(path)]


def test_default_timeline_offset_applies_to_every_srt_not_the_report(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    Rig().run([m], timeline_start_s=3600.0)
    for suffix in ("ja", "ja-romaji", "ja-en"):
        assert _first_times(tmp_path / f"song.{suffix}.srt")[:2] == ["01:00:00,000", "01:00:09,950"]
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "offset by 01:00:00 for the Resolve timeline" in report


def test_zero_timeline_start_gives_zero_based_srts_and_no_note(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    Rig().run([m], timeline_start_s=0.0)
    assert _first_times(tmp_path / "song.ja.srt")[:2] == ["00:00:00,000", "00:00:09,950"]
    assert "offset by" not in (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")


def test_lyric_marks_wrap_the_english_track_only_in_songs(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    Rig().run([m], lyric_marks="notes", timeline_start_s=0.0)
    assert all(t.startswith("\u266a ") and t.endswith(" \u266a") for t in texts(tmp_path / "song.ja-en.srt"))
    assert not any("\u266a" in t for t in texts(tmp_path / "song.ja.srt") + texts(tmp_path / "song.ja-romaji.srt"))
    Rig().run([m], lyric_marks="italic", overwrite=True, timeline_start_s=0.0)
    assert all(t.startswith("<i>") and t.endswith("</i>") for t in texts(tmp_path / "song.ja-en.srt"))


class _LongEnglishOllama(FakeOllama):
    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        if '"translations"' in system:
            ids = [int(m) for m in re.findall(r"^\[(\d+)\]", user, re.M)]
            return json.dumps({"translations": [{"n": n, "en": "the rain keeps falling on us all."} for n in ids]})
        return super().chat_json(model, system, user, temperature, schema)


def test_english_track_is_formatted_and_reading_speed_flagged(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text("[00:00.00]こんにちは\n[00:00.60]世界\n[00:20.00]さよなら\n", encoding="utf-8")
    rig = Rig(ollama=_LongEnglishOllama())
    [res] = rig.run([m], timeline_start_s=0.0)
    assert res.status == "ok"
    assert texts(tmp_path / "song.ja-en.srt") == ["The rain keeps falling on us all"] * 3
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert report.count("reading speed above 20 characters per second") == 1
    assert "00:00:00,000  [en]  reading speed" in report


def test_written_srts_get_timing_rules_and_match_across_tracks(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text("[00:10.00]こんにちは\n[00:12.00]\n", encoding="utf-8")
    [res] = Rig().run([m])
    assert res.status == "ok"
    for suffix in ("ja", "ja-romaji", "ja-en"):
        assert timing_lines(tmp_path / f"song.{suffix}.srt") == ["01:00:09,950 --> 01:00:12,500"]
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "09,950" not in report and "12,500" not in report


class OnsetEnergy:
    """Callable energy with an onsets() method, like VocalEnergy."""

    def __init__(self, found):
        self.found = found
        self.calls = []

    def __call__(self, start, end):
        return -20.0

    def onsets(self, threshold_db, quiet_s, window_s):
        self.calls.append((threshold_db, quiet_s, window_s))
        return list(self.found)


SIX_WORDS = [Word(10.0 + i, 11.0 + i, ch, 0.9) for i, ch in enumerate("あいうえおか")]


def _run_with_energy(tmp_path, energy, **opt_kw):
    rig = Rig(transcriber=FakeTranscriber([], words=SIX_WORDS))
    eng = rig.engines()
    eng.energy_factory = lambda p: energy
    [res] = run([media(tmp_path)], make_opts(**opt_kw), eng, rig.ui)
    return res


def test_song_mode_splits_captions_at_vocal_onsets(tmp_path):
    energy = OnsetEnergy([13.0])
    res = _run_with_energy(tmp_path, energy, music=True)
    assert res.captions == 2
    assert energy.calls == [(-35.0, 0.15, 0.05)]


def test_speech_mode_does_not_ask_for_onsets(tmp_path):
    energy = OnsetEnergy([13.0])
    res = _run_with_energy(tmp_path, energy)
    assert res.captions == 1
    assert energy.calls == []


def test_song_mode_without_onset_source_does_not_split(tmp_path):
    res = _run_with_energy(tmp_path, lambda s, e: -20.0, music=True)
    assert res.captions == 1


def test_song_mode_with_no_energy_does_not_crash(tmp_path):
    res = _run_with_energy(tmp_path, None, music=True)
    assert res.captions == 1


MIXED_WORDS = [
    Word(0.0, 0.3, "君が", 0.9),
    Word(0.3, 0.6, "好き", 0.9),
    Word(0.6, 0.8, " I", 0.9),
    Word(0.8, 1.0, " love", 0.9),
    Word(1.0, 1.2, " you", 0.9),
    Word(1.2, 1.4, " so", 0.9),
    Word(1.4, 1.6, " much", 0.9),
    Word(3.0, 3.3, " Hold", 0.9),
    Word(3.3, 3.6, " me", 0.9),
    Word(3.6, 3.9, " tight", 0.9),
]


def test_mixed_english_keeps_spaces_on_every_track(tmp_path):
    m = media(tmp_path)
    rig = Rig(transcriber=FakeTranscriber([], words=MIXED_WORDS))
    [res] = rig.run([m], lang="ja")
    assert res.status == "ok"
    assert texts(tmp_path / "song.ja.srt") == ["君が好きI love you\nso much", "Hold me tight"]
    roman = texts(tmp_path / "song.ja-romaji.srt")
    assert roman[0].replace("\n", " ").endswith("I love you so much")
    assert roman[1] == "Hold me tight"
    en = texts(tmp_path / "song.ja-en.srt")
    assert en[1] == "Hold me tight"  # all Latin: kept as sung, no LLM
    assert "I love you so much" in rig.ollama.translate_calls[0]


def test_lyrics_partial_published_sends_only_the_rest_and_flags_only_them(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n", encoding="utf-8")
    rig = Rig(ollama=FakeOllama(crash=OllamaUnavailable("down")))
    [res] = rig.run([m])
    assert texts(tmp_path / "song.ja-en.srt") == ["Hello", "[translation failed]", "Hello"]
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert report.count("[en]  translation failed") == 1


def test_lyrics_partial_published_does_not_send_published_lines(tmp_path):
    m = media(tmp_path)
    (tmp_path / "song.lrc").write_text(LRC3, encoding="utf-8")
    (tmp_path / "song.txt").write_text("こんにちは\nHello\n", encoding="utf-8")
    rig = Rig()
    rig.run([m])
    sent = "\n".join(rig.ollama.translate_calls)
    assert "さよなら" in sent and "こんにちは" not in sent


class _RetryingOllama(FakeOllama):
    """Drops the first item of every first translation request, so each stanza is retried."""

    def chat_json(self, model, system, user, temperature=0.2, schema=None):
        reply = super().chat_json(model, system, user, temperature, schema)
        if '"translations"' in system and temperature == 0.2:
            data = json.loads(reply)
            data["translations"] = data["translations"][1:]
            return json.dumps(data)
        return reply


def test_transcribed_song_draft_flags_only_on_captions_without_file_english(tmp_path):
    m = media(tmp_path)
    en = tmp_path / "mine.en.txt"
    en.write_text("Hello\nWorld\n", encoding="utf-8")
    rig = Rig(ollama=_RetryingOllama())
    rig.run([m], translation=en, music=True)
    assert texts(tmp_path / "song.ja-en.srt")[:2] == ["Hello", "World"]
    report = (tmp_path / "song.kanagul-report.txt").read_text(encoding="utf-8")
    assert "translation retried" not in report  # only caption 1 was retried, and it shows the file's English
