"""Тесты бесплатных провайдеров: MyMemory (перевод) и Vosk (STT)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from translator.stt.vosk_stt import (
    VoskSTTError,
    VoskTranscriber,
    read_wav_as_pcm16,
)
from translator.translate.base import Translator
from translator.translate.mymemory import MyMemoryError, MyMemoryTranslator


class _FakeResp:
    def __init__(self, status_code: int = 200, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, params=None):
        self.calls.append({"url": url, "params": params})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _mymemory_ok(text: str) -> _FakeResp:
    return _FakeResp(
        200,
        {
            "responseStatus": 200,
            "quotaFinished": False,
            "responseData": {"translatedText": text},
        },
    )


def test_mymemory_translates_without_api_key():
    client = _FakeClient([_mymemory_ok("Hello, how are you?")])
    tr = MyMemoryTranslator(client=client)

    res = tr.translate("Привет, как дела?", target_lang="en", source_lang="ru")

    assert isinstance(tr, Translator)
    assert res.text == "Hello, how are you?"
    assert res.source_lang == "ru"
    assert res.target_lang == "en"
    assert client.calls[0]["params"]["langpair"] == "ru|en"


def test_mymemory_autodetect_and_zh_mapping():
    client = _FakeClient([_mymemory_ok("你好")])
    tr = MyMemoryTranslator(client=client)

    res = tr.translate("Привет", target_lang="zh")

    assert res.text == "你好"
    assert client.calls[0]["params"]["langpair"] == "Autodetect|zh-CN"


def test_mymemory_unescapes_html_entities():
    client = _FakeClient([_mymemory_ok("It&#39;s fine &amp; good")])
    tr = MyMemoryTranslator(client=client)
    assert tr.translate("Все хорошо", target_lang="en").text == "It's fine & good"


def test_mymemory_splits_long_text():
    text = " ".join(["слово"] * 200)
    client = _FakeClient([_mymemory_ok(f"part{i}") for i in range(10)])
    tr = MyMemoryTranslator(client=client)

    res = tr.translate(text, target_lang="en", source_lang="ru")

    assert len(client.calls) > 1
    assert res.text.startswith("part0 part1")
    for call in client.calls:
        assert len(call["params"]["q"].encode("utf-8")) <= 450


@pytest.mark.parametrize(
    "response,expected",
    [
        (_FakeResp(500, text="server error"), MyMemoryError),
        (_FakeResp(200, {"responseStatus": 403, "responseDetails": "limit"}), MyMemoryError),
        (
            _FakeResp(
                200,
                {"responseStatus": 200, "quotaFinished": True, "responseData": {}},
            ),
            MyMemoryError,
        ),
        (
            _FakeResp(
                200,
                {
                    "responseStatus": 200,
                    "responseData": {"translatedText": "MYMEMORY WARNING: quota"},
                },
            ),
            MyMemoryError,
        ),
    ],
)
def test_mymemory_errors_raise(response, expected):
    tr = MyMemoryTranslator(client=_FakeClient([response]))
    with pytest.raises(expected):
        tr.translate("Привет", target_lang="en", source_lang="ru")


def _write_wav(path: Path, seconds: float = 0.5, rate: int = 16000) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * n)


def test_read_wav_as_pcm16_and_resample(tmp_path):
    path = tmp_path / "audio.wav"
    _write_wav(path, seconds=0.5, rate=44100)
    pcm, rate = read_wav_as_pcm16(path)
    assert rate == 16000
    assert len(pcm) == int(0.5 * 16000) * 2


def test_vosk_transcriber_result(tmp_path):
    path = tmp_path / "audio.wav"
    _write_wav(path, seconds=0.5)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    class _FakeModel:
        pass

    class _FakeRecognizer:
        def __init__(self, model, sample_rate):
            self.model = model
            self.sample_rate = sample_rate
            self.calls = 0

        def AcceptWaveform(self, chunk):
            self.calls += 1
            return self.calls == 2

        def Result(self):
            return json.dumps({"text": "привет мир"})

        def FinalResult(self):
            return json.dumps({"text": "как дела"})

    stt = VoskTranscriber(
        model_dir=model_dir,
        model_factory=lambda p: _FakeModel(),
        recognizer_factory=lambda m, r: _FakeRecognizer(m, r),
    )
    result = stt.transcribe(path, language="ru")

    assert result.text == "привет мир как дела"
    assert result.language == "ru"
    assert len(result.segments) == 2


def test_vosk_requires_wav(tmp_path):
    bad = tmp_path / "audio.webm"
    bad.write_bytes(b"\x00\x01\x02")
    with pytest.raises(VoskSTTError):
        read_wav_as_pcm16(bad)


def test_vosk_missing_model_without_download(tmp_path):
    path = tmp_path / "audio.wav"
    _write_wav(path, seconds=0.1)
    stt = VoskTranscriber(models_dir=tmp_path / "models", auto_download=False)
    with pytest.raises(VoskSTTError):
        stt.transcribe(path, language="ru")


def test_vosk_unknown_language(tmp_path):
    path = tmp_path / "audio.wav"
    _write_wav(path, seconds=0.1)
    stt = VoskTranscriber(models_dir=tmp_path / "models", auto_download=False)
    with pytest.raises(VoskSTTError):
        stt.transcribe(path, language="xx")
