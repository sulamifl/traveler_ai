"""Тесты потокового распознавания и перевода по WebSocket."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from translator.history.store import HistoryStore
from translator.net.server import create_app
from translator.stt.streaming import StreamEvent, VoskStreamingRecognizer
from translator.translate.base import TranslationResult


class _FakeTranslator:
    def translate(self, text, target_lang, source_lang=None):
        return TranslationResult(
            text=f"[{target_lang}] {text}",
            source_lang=source_lang,
            target_lang=target_lang,
        )


class _FakeStreaming:
    def __init__(self, language, sample_rate):
        self.language = language
        self.sample_rate = sample_rate
        self.calls = 0
        self.closed = False

    def accept(self, pcm):
        self.calls += 1
        if self.calls == 1:
            return [StreamEvent("partial", "Hel")]
        if self.calls == 2:
            return [StreamEvent("final", "Hello")]
        return []

    def finalize(self):
        return None

    def close(self):
        self.closed = True


def _make_client(tmp_path=None, **kwargs):
    params = dict(
        translator_factory=lambda: _FakeTranslator(),
        streaming_factory=lambda language, rate: _FakeStreaming(language, rate),
        partial_translate=False,
    )
    if tmp_path is not None:
        db_path = tmp_path / "history.db"
        params["history_factory"] = lambda: HistoryStore(db_path)
    params.update(kwargs)
    return TestClient(create_app(**params))


def _join(ws, pid, name, language, role="listener"):
    ws.send_json(
        {
            "type": "join",
            "participant_id": pid,
            "name": name,
            "language": language,
            "role": role,
        }
    )
    msg = ws.receive_json()
    assert msg["type"] == "joined"


def _audio_chunk():
    return base64.b64encode(b"\x00\x00" * 160).decode("ascii")


def test_streaming_translates_final_phrase_for_listener(tmp_path):
    client = _make_client(tmp_path)
    with client.websocket_connect("/ws/stream") as alice_ws:
        _join(alice_ws, "alice", "Alice", "ru", role="speaker")
        with client.websocket_connect("/ws/stream") as bob_ws:
            _join(bob_ws, "bob", "Bob", "en")

            alice_ws.send_json(
                {
                    "type": "audio_start",
                    "participant_id": "alice",
                    "source_lang": "ru",
                    "sample_rate": 16000,
                }
            )
            started = alice_ws.receive_json()
            assert started["type"] == "stt_started"
            assert started["language"] == "ru"

            alice_ws.send_json(
                {
                    "type": "audio_chunk",
                    "participant_id": "alice",
                    "audio": _audio_chunk(),
                }
            )
            partial = alice_ws.receive_json()
            assert partial["type"] == "stt_partial"
            assert partial["text"] == "Hel"

            alice_ws.send_json(
                {
                    "type": "audio_chunk",
                    "participant_id": "alice",
                    "audio": _audio_chunk(),
                }
            )
            final = alice_ws.receive_json()
            assert final["type"] == "stt_final"
            assert final["text"] == "Hello"

            translation = bob_ws.receive_json()
            assert translation["type"] == "translation"
            assert translation["to"] == "bob"
            assert translation["from"] == "alice"
            assert translation["author"] == "Alice"
            assert translation["target_lang"] == "en"
            assert translation["original"] == "Hello"
            assert translation["text"] == "[en] Hello"
            assert translation["stream"] is True
            assert translation["partial"] is False

            alice_ws.send_json({"type": "audio_stop", "participant_id": "alice"})
            done = alice_ws.receive_json()
            assert done["type"] == "stt_done"

    entries = client.get("/sessions/stream/history").json()["entries"]
    assert len(entries) == 1
    assert entries[0]["author"] == "Alice"
    assert entries[0]["original_text"] == "Hello"
    assert entries[0]["translated_text"] == "[en] Hello"


def test_streaming_partial_translation_reaches_listener():
    client = _make_client(
        partial_translate=True,
        partial_translate_interval=0.0,
    )
    with client.websocket_connect("/ws/live") as alice_ws:
        _join(alice_ws, "alice", "Alice", "ru", role="speaker")
        with client.websocket_connect("/ws/live") as bob_ws:
            _join(bob_ws, "bob", "Bob", "en")

            alice_ws.send_json(
                {
                    "type": "audio_start",
                    "participant_id": "alice",
                    "source_lang": "ru",
                    "sample_rate": 16000,
                }
            )
            assert alice_ws.receive_json()["type"] == "stt_started"

            alice_ws.send_json(
                {
                    "type": "audio_chunk",
                    "participant_id": "alice",
                    "audio": _audio_chunk(),
                }
            )
            assert alice_ws.receive_json()["type"] == "stt_partial"

            live = bob_ws.receive_json()
            assert live["type"] == "translation_partial"
            assert live["to"] == "bob"
            assert live["from"] == "alice"
            assert live["text"] == "[en] Hel"
            assert live["partial"] is True

            alice_ws.send_json(
                {
                    "type": "audio_chunk",
                    "participant_id": "alice",
                    "audio": _audio_chunk(),
                }
            )
            assert alice_ws.receive_json()["type"] == "stt_final"
            final = bob_ws.receive_json()
            assert final["type"] == "translation"
            assert final["text"] == "[en] Hello"


def test_streaming_translates_for_multiple_listeners_and_languages():
    calls = []

    class _RecordingTranslator:
        def translate(self, text, target_lang, source_lang=None):
            calls.append((text, target_lang, source_lang))
            return TranslationResult(
                text=f"[{target_lang}] {text}",
                source_lang=source_lang,
                target_lang=target_lang,
            )

    app = create_app(
        translator_factory=lambda: _RecordingTranslator(),
        streaming_factory=lambda language, rate: _FakeStreaming(language, rate),
        partial_translate=False,
    )
    client = TestClient(app)
    with client.websocket_connect("/ws/group") as alice_ws:
        _join(alice_ws, "alice", "Alice", "ru", role="speaker")
        with client.websocket_connect("/ws/group") as bob_ws:
            _join(bob_ws, "bob", "Bob", "en")
            with client.websocket_connect("/ws/group") as carol_ws:
                _join(carol_ws, "carol", "Carol", "en")
                with client.websocket_connect("/ws/group") as dave_ws:
                    _join(dave_ws, "dave", "Dave", "de")

                    alice_ws.send_json(
                        {
                            "type": "audio_start",
                            "participant_id": "alice",
                            "source_lang": "ru",
                            "sample_rate": 16000,
                        }
                    )
                    assert alice_ws.receive_json()["type"] == "stt_started"
                    for _ in range(2):
                        alice_ws.send_json(
                            {
                                "type": "audio_chunk",
                                "participant_id": "alice",
                                "audio": _audio_chunk(),
                            }
                        )
                    assert alice_ws.receive_json()["type"] == "stt_partial"
                    assert alice_ws.receive_json()["type"] == "stt_final"

                    for ws, lang in (
                        (bob_ws, "en"),
                        (carol_ws, "en"),
                        (dave_ws, "de"),
                    ):
                        msg = ws.receive_json()
                        assert msg["type"] == "translation"
                        assert msg["target_lang"] == lang
                        assert msg["text"] == f"[{lang}] Hello"

                    # Один перевод на язык, даже если слушателей двое.
                    assert sorted(lang for _, lang, _ in calls) == ["de", "en"]


def test_streaming_without_factory_returns_error():
    app = create_app(translator_factory=lambda: _FakeTranslator())
    client = TestClient(app)
    with client.websocket_connect("/ws/no-stream") as ws:
        _join(ws, "alice", "Alice", "ru", role="speaker")
        ws.send_json(
            {
                "type": "audio_start",
                "participant_id": "alice",
                "source_lang": "ru",
                "sample_rate": 16000,
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "не настроено" in msg["message"].lower()


def test_audio_chunk_before_start_does_not_close_socket():
    client = _make_client()
    with client.websocket_connect("/ws/err") as ws:
        _join(ws, "alice", "Alice", "ru", role="speaker")
        ws.send_json(
            {
                "type": "audio_chunk",
                "participant_id": "alice",
                "audio": _audio_chunk(),
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "Поток не запущен" in msg["message"]

        ws.send_json({"type": "bogus"})
        assert ws.receive_json()["type"] == "error"


def test_audio_start_rejects_foreign_participant_id():
    client = _make_client()
    with client.websocket_connect("/ws/foreign") as ws:
        _join(ws, "alice", "Alice", "ru", role="speaker")
        ws.send_json(
            {
                "type": "audio_start",
                "participant_id": "bob",
                "source_lang": "ru",
                "sample_rate": 16000,
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "не совпадает" in msg["message"]


def test_audio_start_rejects_non_16k_sample_rate():
    client = _make_client()
    with client.websocket_connect("/ws/rate") as ws:
        _join(ws, "alice", "Alice", "ru", role="speaker")
        ws.send_json(
            {
                "type": "audio_start",
                "participant_id": "alice",
                "source_lang": "ru",
                "sample_rate": 48000,
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "16000" in msg["message"]


def test_vosk_streaming_recognizer_parses_partial_and_final():
    class _FakeRecognizer:
        def __init__(self):
            self.calls = 0

        def AcceptWaveform(self, pcm):
            self.calls += 1
            return self.calls >= 2

        def PartialResult(self):
            return '{"partial": "hel"}'

        def Result(self):
            return '{"text": "hello"}'

        def FinalResult(self):
            return '{"text": "world"}'

    rec = VoskStreamingRecognizer(recognizer=_FakeRecognizer(), sample_rate=16000)
    assert rec.accept(b"\x00\x00") == [StreamEvent("partial", "hel")]
    assert rec.accept(b"\x00\x00") == [StreamEvent("final", "hello")]
    assert rec.finalize() == StreamEvent("final", "world")
    assert rec.finalize() is None
    assert rec.accept(b"\x00\x00") == []
    rec.close()


def test_vosk_streaming_recognizer_ignores_empty_and_odd_chunks():
    class _FakeRecognizer:
        def __init__(self):
            self.calls = 0

        def AcceptWaveform(self, pcm):
            self.calls += 1
            assert len(pcm) % 2 == 0
            return False

        def PartialResult(self):
            return '{"partial": ""}'

        def Result(self):
            return '{"text": ""}'

        def FinalResult(self):
            return '{"text": ""}'

    fake = _FakeRecognizer()
    rec = VoskStreamingRecognizer(recognizer=fake, sample_rate=16000)
    assert rec.accept(b"") == []
    assert rec.accept(b"\x00") == []
    assert fake.calls == 0
    assert rec.accept(b"\x00\x00\x00") == []
    assert fake.calls == 1
