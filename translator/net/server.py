"""WebSocket-сервер группового перевода на FastAPI.

Протокол сообщений (JSON):
    {"type": "join", "participant_id": "...", "name": "...", "language": "ru", "role": "speaker"}
    {"type": "leave", "participant_id": "..."}
    {"type": "set_speaker", "participant_id": "..."}
    {"type": "speak", "participant_id": "...", "text": "...", "source_lang": "ru"}
    {"type": "question", "participant_id": "...", "text": "...", "source_lang": "en"}

Потоковая речь (PCM16, 16 кГц, моно, куски по ~0.2 с):
    {"type": "audio_start", "participant_id": "...", "source_lang": "ru", "sample_rate": 16000}
    {"type": "audio_chunk", "participant_id": "...", "audio": "<base64 PCM16>"}
    {"type": "audio_stop", "participant_id": "..."}

Ответы:
    {"type": "translation", "to": "<participant_id>", "from": "<author_id>",
     "author": "...", "target_lang": "en", "original": "...", "text": "...",
     "stream": true, "partial": false}
    {"type": "translation_partial", ...}  — промежуточный перевод по мере речи
    {"type": "stt_partial", "text": "..."} — промежуточный текст говорящему
    {"type": "stt_final", "text": "..."}   — завершённая фраза говорящему
    {"type": "stt_started", "language": "ru", "sample_rate": 16000}
    {"type": "stt_done"}
    {"type": "error", "message": "..."}
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..history.store import HistoryStore
from ..translate.base import Translator
from .session import Session, SessionError

_STATIC_DIR = Path(__file__).parent / "static"

logger = logging.getLogger(__name__)

TranslatorFactory = Callable[[], Translator]
HistoryFactory = Callable[[], HistoryStore]
STTFactory = Callable[[], object]
StreamingFactory = Callable[[str, int], object]


class TranslateRequest(BaseModel):
    """Запрос быстрого текстового перевода (без комнаты)."""

    text: str
    target_lang: str
    source_lang: Optional[str] = None


@dataclass
class _AudioStreamState:
    """Состояние одного потока речи участника."""

    recognizer: object
    language: str
    sample_rate: int
    partial_text: str = ""
    last_partial_text: str = ""
    last_partial_at: float = 0.0
    generation: int = 0
    partial_task: Optional[asyncio.Task] = None
    closed: bool = False


class SessionRegistry:
    """Хранилище сессий и активных WebSocket-подключений."""

    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.connections: dict[str, dict[str, WebSocket]] = {}
        self.loops: dict[str, dict[str, asyncio.AbstractEventLoop]] = {}

    def get_or_create(self, session_id: str) -> Session:
        if session_id not in self.sessions:
            self.sessions[session_id] = Session(session_id=session_id)
            self.connections[session_id] = {}
            self.loops[session_id] = {}
        return self.sessions[session_id]

    def register(self, session_id: str, participant_id: str, ws: WebSocket) -> None:
        self.connections.setdefault(session_id, {})[participant_id] = ws
        self.loops.setdefault(session_id, {})[participant_id] = asyncio.get_running_loop()

    def unregister(self, session_id: str, participant_id: str) -> None:
        conns = self.connections.get(session_id)
        if conns:
            conns.pop(participant_id, None)
        loops = self.loops.get(session_id)
        if loops:
            loops.pop(participant_id, None)

    async def send_to(self, session_id: str, participant_id: str, payload: dict) -> None:
        ws = self.connections.get(session_id, {}).get(participant_id)
        if ws is None:
            return
        try:
            target_loop = self.loops.get(session_id, {}).get(participant_id)
            current_loop = asyncio.get_running_loop()
            if target_loop is not None and target_loop is not current_loop:
                # Разные event loop'ы бывают в тестовом клиенте (у каждого
                # WebSocket свой portal). Планируем отправку в нужный loop,
                # чтобы гарантированно разбудить его.
                future = asyncio.run_coroutine_threadsafe(
                    ws.send_json(payload), target_loop
                )
                await asyncio.wrap_future(future)
            else:
                await ws.send_json(payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Не удалось отправить %s: %s", participant_id, exc)


def create_app(
    translator_factory: Optional[TranslatorFactory] = None,
    history_factory: Optional[HistoryFactory] = None,
    describer_factory: Optional[Callable[[], object]] = None,
    stt_factory: Optional[STTFactory] = None,
    streaming_factory: Optional[StreamingFactory] = None,
    partial_translate: bool = True,
    partial_translate_interval: float = 2.0,
) -> FastAPI:
    """Создать FastAPI-приложение.

    `translator_factory` позволяет подменить переводчик в тестах.
    `history_factory` — фабрика `HistoryStore`; если задана, все реплики
    и вопросы сохраняются с автором и временем.
    `describer_factory` — фабрика `ObjectDescriber` для AR-эндпоинта.
    `stt_factory` — фабрика STT-движка для эндпоинта `/stt`.
    `streaming_factory` — фабрика потокового распознавателя для WebSocket:
    принимает язык и частоту дискретизации, возвращает объект с методами
    `accept`, `finalize`, `close`.
    `partial_translate` — переводить ли промежуточные результаты по мере речи.
    `partial_translate_interval` — минимальный интервал между такими переводами.
    """
    app = FastAPI(title="Translator AR — Group mode")
    registry = SessionRegistry()
    app.state.registry = registry
    app.state.history_factory = history_factory
    app.state.describer_factory = describer_factory
    app.state.stt_factory = stt_factory
    app.state.streaming_factory = streaming_factory

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        @app.get("/rooms", include_in_schema=False)
        @app.get("/chat", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(_STATIC_DIR / "index.html")

        @app.get("/ar", include_in_schema=False)
        def ar_page() -> FileResponse:
            return FileResponse(_STATIC_DIR / "ar.html")

    def _get_translator() -> Translator:
        if translator_factory is None:
            raise RuntimeError("translator_factory не задан")
        return translator_factory()

    def _record_history(
        author: str,
        original_text: str,
        translated_text: str,
        source_lang: Optional[str],
        target_lang: str,
        session_id: str,
    ) -> None:
        if history_factory is None:
            return
        try:
            with history_factory() as store:
                store.add(
                    author=author,
                    original_text=original_text,
                    translated_text=translated_text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    session_id=session_id,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Не удалось записать историю: %s", exc)

    def _group_routes(
        routes: list[tuple[str, str]],
    ) -> dict[str, list[str]]:
        """Сгруппировать маршруты по языку, чтобы переводить один раз."""
        grouped: dict[str, list[str]] = {}
        for target_id, target_lang in routes:
            grouped.setdefault(target_lang, []).append(target_id)
        return grouped

    def _room_snapshot(session: Session) -> dict:
        """Публичное состояние комнаты для UI (без WebSocket-деталей)."""
        return {
            "id": session.session_id,
            "speaker_id": session.speaker_id,
            "count": len(session.participants),
            "participants": [
                {
                    "id": p.id,
                    "name": p.name,
                    "language": p.language,
                    "role": p.role,
                }
                for p in session.participants.values()
            ],
        }


    async def _translate_for_routes(
        websocket: WebSocket,
        session_id: str,
        author_id: str,
        author_name: str,
        text: str,
        source_lang: str,
        routes: list[tuple[str, str]],
        *,
        partial: bool = False,
        guard: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Перевести текст на языки слушателей и разослать результат."""
        grouped = _group_routes(routes)
        if not grouped:
            return

        translator = _get_translator()
        languages = list(grouped)
        results = await asyncio.gather(
            *(
                asyncio.to_thread(
                    translator.translate,
                    text,
                    target_lang=lang,
                    source_lang=source_lang,
                )
                for lang in languages
            ),
            return_exceptions=True,
        )

        # Пока шёл перевод, фраза могла смениться (для промежуточных
        # результатов) — тогда устаревший перевод не отправляем.
        if guard is not None and not guard():
            return

        payload_type = "translation_partial" if partial else "translation"
        for lang, result in zip(languages, results):
            if isinstance(result, BaseException):
                logger.warning("Ошибка перевода для %s: %s", lang, result)
                if not partial:
                    try:
                        await websocket.send_json(
                            {"type": "error", "message": f"Ошибка перевода: {result}"}
                        )
                    except Exception:  # noqa: BLE001
                        pass
                continue

            if not partial:
                _record_history(
                    author=author_name,
                    original_text=text,
                    translated_text=result.text,
                    source_lang=source_lang,
                    target_lang=lang,
                    session_id=session_id,
                )

            for target_id in grouped[lang]:
                await registry.send_to(
                    session_id,
                    target_id,
                    {
                        "type": payload_type,
                        "to": target_id,
                        "from": author_id,
                        "author": author_name,
                        "target_lang": lang,
                        "original": text,
                        "text": result.text,
                        "stream": True,
                        "partial": partial,
                    },
                )

    async def _translate_partial(
        websocket: WebSocket,
        session_id: str,
        participant_id: str,
        author_name: str,
        text: str,
        source_lang: str,
        routes: list[tuple[str, str]],
        state: _AudioStreamState,
        generation: int,
    ) -> None:
        try:
            await _translate_for_routes(
                websocket,
                session_id,
                participant_id,
                author_name,
                text,
                source_lang,
                routes,
                partial=True,
                guard=lambda: state.generation == generation and not state.closed,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ошибка промежуточного перевода: %s", exc)
        finally:
            if (
                state.generation == generation
                and state.partial_task is asyncio.current_task()
            ):
                state.partial_task = None

    async def _handle_stream_event(
        websocket: WebSocket,
        session: Session,
        session_id: str,
        participant_id: str,
        state: _AudioStreamState,
        event: object,
    ) -> None:
        """Обработать partial/final событие потокового распознавания."""
        text = getattr(event, "text", "")
        kind = getattr(event, "kind", "")
        if not text or not text.strip():
            return

        participant = session.participants.get(participant_id)
        author_name = participant.name if participant else participant_id

        if kind == "partial":
            state.partial_text = text
            try:
                await websocket.send_json(
                    {"type": "stt_partial", "text": text, "language": state.language}
                )
            except Exception:  # noqa: BLE001
                return

            if not partial_translate or len(text) < 3:
                return
            now = time.monotonic()
            if text == state.last_partial_text:
                return
            if now - state.last_partial_at < partial_translate_interval:
                return
            if state.partial_task is not None and not state.partial_task.done():
                return

            state.last_partial_text = text
            state.last_partial_at = now
            state.generation += 1
            generation = state.generation
            routes = session.route(text, state.language, author_id=participant_id)
            state.partial_task = asyncio.create_task(
                _translate_partial(
                    websocket,
                    session_id,
                    participant_id,
                    author_name,
                    text,
                    state.language,
                    routes,
                    state,
                    generation,
                )
            )
            return

        # final: завершённая фраза — переводим и сохраняем в историю.
        state.generation += 1
        if state.partial_task is not None and not state.partial_task.done():
            state.partial_task.cancel()
        state.partial_task = None
        state.partial_text = ""
        state.last_partial_text = ""
        try:
            await websocket.send_json(
                {"type": "stt_final", "text": text, "language": state.language}
            )
        except Exception:  # noqa: BLE001
            pass

        routes = session.route(text, state.language, author_id=participant_id)
        await _translate_for_routes(
            websocket,
            session_id,
            participant_id,
            author_name,
            text,
            state.language,
            routes,
        )

    def _close_stream(state: Optional[_AudioStreamState]) -> None:
        if state is None:
            return
        state.closed = True
        state.generation += 1
        if state.partial_task is not None and not state.partial_task.done():
            state.partial_task.cancel()
        state.partial_task = None
        try:
            state.recognizer.close()
        except Exception:  # noqa: BLE001
            pass

    @app.websocket("/ws/{session_id}")
    async def ws_endpoint(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        session = registry.get_or_create(session_id)
        participant_id: Optional[str] = None
        stream: Optional[_AudioStreamState] = None

        try:
            while True:
                msg = await websocket.receive_json()
                mtype = msg.get("type")

                try:
                    if mtype == "join":
                        pid = msg["participant_id"]
                        _close_stream(stream)
                        stream = None
                        existing_ws = registry.connections.get(session_id, {}).get(pid)
                        if (
                            pid in session.participants
                            and existing_ws is not None
                            and existing_ws is not websocket
                        ):
                            # Переподключение тем же ID: заменяем старое соединение,
                            # чтобы закрытие старого сокета не блокировало вход.
                            registry.unregister(session_id, pid)
                            try:
                                session.remove_participant(pid)
                            except SessionError:
                                pass
                            try:
                                await existing_ws.close()
                            except Exception:  # noqa: BLE001
                                pass
                        session.add_participant(
                            pid,
                            msg.get("name", pid),
                            language=msg["language"],
                            role=msg.get("role", "listener"),
                        )
                        registry.register(session_id, pid, websocket)
                        participant_id = pid
                        await websocket.send_json(
                            {
                                "type": "joined",
                                "participant_id": pid,
                                "participants": _room_snapshot(session)["participants"],
                            }
                        )

                    elif mtype == "leave":
                        pid = msg["participant_id"]
                        _close_stream(stream)
                        stream = None
                        session.remove_participant(pid)
                        registry.unregister(session_id, pid)
                        await websocket.send_json({"type": "left", "participant_id": pid})

                    elif mtype == "set_speaker":
                        session.set_speaker(msg["participant_id"])
                        await websocket.send_json(
                            {"type": "speaker_set", "participant_id": msg["participant_id"]}
                        )

                    elif mtype in ("speak", "question"):
                        pid = msg["participant_id"]
                        text = msg["text"]
                        source_lang = msg["source_lang"]
                        if mtype == "speak":
                            routes = session.route(text, source_lang, author_id=pid)
                        else:
                            routes = session.route_question(
                                text, source_lang, author_id=pid
                            )
                        author_name = session.participants[pid].name
                        await _translate_for_routes(
                            websocket,
                            session_id,
                            pid,
                            author_name,
                            text,
                            source_lang,
                            routes,
                        )

                    elif mtype == "audio_start":
                        pid = msg["participant_id"]
                        if participant_id is None:
                            raise SessionError("Сначала войдите в сессию")
                        if pid != participant_id:
                            raise SessionError(
                                "participant_id не совпадает с текущим подключением"
                            )
                        if pid not in session.participants:
                            raise SessionError(f"Участник не найден: {pid}")
                        if streaming_factory is None:
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": "Потоковое распознавание не настроено",
                                }
                            )
                            continue

                        sample_rate = int(msg.get("sample_rate") or 16000)
                        if sample_rate != 16000:
                            raise ValueError(
                                "Поддерживается только PCM16 16000 Гц; "
                                "браузерный клиент приводит звук к 16 кГц"
                            )
                        language = (
                            msg.get("source_lang")
                            or msg.get("language")
                            or session.participants[pid].language
                        ).lower()

                        _close_stream(stream)
                        stream = None
                        try:
                            recognizer = await asyncio.to_thread(
                                streaming_factory, language, sample_rate
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Не удалось запустить потоковое распознавание: %s", exc
                            )
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": f"Не удалось запустить распознавание: {exc}",
                                }
                            )
                            continue

                        stream = _AudioStreamState(
                            recognizer=recognizer,
                            language=language,
                            sample_rate=sample_rate,
                        )
                        await websocket.send_json(
                            {
                                "type": "stt_started",
                                "language": language,
                                "sample_rate": sample_rate,
                            }
                        )

                    elif mtype == "audio_chunk":
                        if stream is None:
                            raise SessionError(
                                "Поток не запущен: сначала отправьте audio_start"
                            )
                        raw = msg.get("audio")
                        if not isinstance(raw, str) or not raw:
                            raise ValueError("Пустой аудиофрагмент")
                        try:
                            pcm = base64.b64decode(raw, validate=True)
                        except Exception as exc:  # noqa: BLE001
                            raise ValueError(f"Некорректный base64: {exc}") from exc

                        events = await asyncio.to_thread(
                            stream.recognizer.accept, pcm
                        )
                        for event in events:
                            await _handle_stream_event(
                                websocket,
                                session,
                                session_id,
                                participant_id or "",
                                stream,
                                event,
                            )

                    elif mtype == "audio_stop":
                        if stream is not None:
                            state = stream
                            event = await asyncio.to_thread(state.recognizer.finalize)
                            if event is not None:
                                await _handle_stream_event(
                                    websocket,
                                    session,
                                    session_id,
                                    participant_id or "",
                                    state,
                                    event,
                                )
                            _close_stream(state)
                            stream = None
                        await websocket.send_json({"type": "stt_done"})

                    else:
                        await websocket.send_json(
                            {"type": "error", "message": f"Неизвестный тип: {mtype}"}
                        )

                except (SessionError, KeyError, ValueError) as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Ошибка обработки сообщения %s", mtype)
                    await websocket.send_json(
                        {"type": "error", "message": f"Внутренняя ошибка: {exc}"}
                    )

        except WebSocketDisconnect:
            logger.info("WebSocket отключён: session=%s, participant=%s", session_id, participant_id)
            if participant_id:
                # Старое соединение могло быть заменено новым с тем же ID:
                # в этом случае не удаляем уже переподключившегося участника.
                conns = registry.connections.get(session_id, {})
                if conns.get(participant_id) is websocket:
                    registry.unregister(session_id, participant_id)
                    try:
                        session.remove_participant(participant_id)
                    except SessionError:
                        pass
        finally:
            if stream is not None:
                _close_stream(stream)
                stream = None

    @app.post("/stt")
    async def stt_endpoint(
        file: UploadFile = File(...),
        language: Optional[str] = Form(None),
    ) -> dict:
        """Принять аудио с браузера, распознать речь и вернуть текст."""
        if stt_factory is None:
            raise HTTPException(status_code=503, detail="STT не настроен")

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл")

        import tempfile
        from pathlib import Path as _Path

        suffix = ".webm"
        if file.filename:
            suffix = _Path(file.filename).suffix or suffix

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(raw)
            tmp.close()
            stt = stt_factory()
            result = stt.transcribe(tmp.name, language=language)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ошибка STT: %s", exc)
            msg = str(exc)
            if "GROQ_API_KEY" in msg or "api_key" in msg.lower():
                raise HTTPException(status_code=503, detail=msg)
            raise HTTPException(status_code=500, detail=msg)
        finally:
            try:
                _Path(tmp.name).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass

        return {
            "text": result.text,
            "language": result.language,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text}
                for s in result.segments
            ],
        }

    @app.post("/ar/frame")
    async def ar_frame(
        file: UploadFile = File(...),
        target_lang: str = Form(...),
        source_lang: Optional[str] = Form(None),
    ) -> dict:
        """Принять кадр, распознать текст и вернуть переводы с bbox."""
        if describer_factory is None:
            raise HTTPException(status_code=503, detail="AR-режим не настроен")
        if not target_lang:
            raise HTTPException(status_code=400, detail="Не указан target_lang")

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой кадр")

        try:
            import numpy as np
            from PIL import Image
            import io

            image = Image.open(io.BytesIO(raw)).convert("RGB")
            frame = np.array(image)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Не удалось прочитать кадр: {exc}")

        describer = describer_factory()
        try:
            result = describer.describe(
                frame, target_lang=target_lang, source_lang=source_lang
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ошибка AR-описания: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

        return {
            "target_lang": result.target_lang,
            "source_lang": result.source_lang,
            "blocks": [
                {
                    "original_text": b.original_text,
                    "translated_text": b.translated_text,
                    "bbox": list(b.bbox),
                    "confidence": b.confidence,
                }
                for b in result.blocks
            ],
        }

    @app.get("/api/translate/diagnostics")
    def translate_diagnostics() -> dict:
        """Проверить доступность каждого сервиса перевода (для отладки)."""
        if translator_factory is None:
            raise HTTPException(status_code=503, detail="Переводчик не настроен")
        translator = _get_translator()
        diagnostics = getattr(translator, "diagnostics", None)
        if diagnostics is None:
            return {"results": []}
        try:
            results = diagnostics()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ошибка диагностики перевода: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))
        return {"results": results}

    @app.post("/api/translate")
    async def translate_text(req: TranslateRequest) -> dict:
        """Быстрый текстовый перевод без подключения к комнате."""
        text = req.text.strip()
        target_lang = req.target_lang.strip().lower()
        source_lang = (req.source_lang or "").strip().lower() or None
        if not text:
            raise HTTPException(status_code=400, detail="Пустой текст для перевода")
        if not target_lang:
            raise HTTPException(status_code=400, detail="Не указан target_lang")
        if translator_factory is None:
            raise HTTPException(status_code=503, detail="Переводчик не настроен")
        try:
            translator = _get_translator()
            result = await asyncio.to_thread(
                translator.translate,
                text,
                target_lang=target_lang,
                source_lang=source_lang,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ошибка перевода текста: %s", exc)
            raise HTTPException(status_code=502, detail=f"Ошибка перевода: {exc}")
        return {
            "text": result.text,
            "original": text,
            "source_lang": result.source_lang,
            "target_lang": result.target_lang,
        }

    @app.get("/api/rooms")
    def list_rooms() -> dict:
        """Активные комнаты с участниками (для лобби)."""
        rooms = [
            _room_snapshot(session)
            for session in registry.sessions.values()
            if session.participants
        ]
        rooms.sort(key=lambda r: (-r["count"], r["id"]))
        return {"rooms": rooms}

    @app.get("/api/rooms/{session_id}")
    def get_room(session_id: str) -> dict:
        """Состояние одной активной комнаты (опрос участников)."""
        session = registry.sessions.get(session_id)
        if session is None or not session.participants:
            raise HTTPException(status_code=404, detail="Комната не найдена")
        return _room_snapshot(session)

    @app.get("/sessions/{session_id}/history")
    def get_history(session_id: str, limit: int = 50) -> dict:
        """Последние записи истории сессии (сначала новые)."""
        if history_factory is None:
            return {"session_id": session_id, "entries": []}
        with history_factory() as store:
            entries = store.list_recent(limit=limit, session_id=session_id)
        return {
            "session_id": session_id,
            "entries": [
                {
                    "id": e.id,
                    "author": e.author,
                    "original_text": e.original_text,
                    "translated_text": e.translated_text,
                    "source_lang": e.source_lang,
                    "target_lang": e.target_lang,
                    "created_at": e.created_at,
                    "session_id": e.session_id,
                }
                for e in entries
            ],
        }

    return app
