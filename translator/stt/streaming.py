"""Потоковое распознавание речи.

Модуль не привязан к транспорту: он принимает небольшие куски PCM16
(16 кГц, моно) и возвращает события `partial` / `final`. Сервер отправляет
`partial` говорящему для мгновенной обратной связи, а `final` — переводит и
рассылает слушателям.

Пример:
    rec = VoskStreamingRecognizer(model)
    for event in rec.accept(pcm_chunk):
        print(event.kind, event.text)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


class StreamingSTTError(RuntimeError):
    """Ошибка потокового распознавания речи."""


@dataclass(frozen=True)
class StreamEvent:
    """Событие потокового распознавания."""

    kind: Literal["partial", "final"]
    text: str


@runtime_checkable
class StreamingRecognizer(Protocol):
    """Протокол потокового распознавателя."""

    def accept(self, pcm: bytes) -> list[StreamEvent]:
        """Принять кусок PCM16 и вернуть появившиеся события."""
        ...

    def finalize(self) -> StreamEvent | None:
        """Завершить поток и вернуть последний распознанный фрагмент."""
        ...

    def close(self) -> None:
        """Освободить ресурсы."""
        ...


def _extract_text(payload: Any, key: str) -> str:
    """Достать текст из ответа Vosk (JSON-строка или dict)."""
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except (ValueError, TypeError):
            return ""
    elif isinstance(payload, dict):
        data = payload
    else:
        return ""
    value = data.get(key) or ""
    return str(value).strip()


class VoskStreamingRecognizer:
    """Потоковый распознаватель на базе Vosk/KaldiRecognizer."""

    def __init__(
        self,
        model: Any = None,
        sample_rate: int = 16000,
        recognizer: Any = None,
    ) -> None:
        if recognizer is None:
            try:
                from vosk import KaldiRecognizer
            except ImportError as exc:  # pragma: no cover
                raise StreamingSTTError(
                    "vosk не установлен. Установите: pip install vosk"
                ) from exc
            if model is None:
                raise StreamingSTTError("Не передана модель Vosk")
            recognizer = KaldiRecognizer(model, sample_rate)
        self._recognizer = recognizer
        self.sample_rate = sample_rate
        self._closed = False

    def accept(self, pcm: bytes) -> list[StreamEvent]:
        if self._closed or not pcm:
            return []
        # PCM16: нечётный хвост отбрасываем, иначе Kaldi падает.
        if len(pcm) % 2:
            pcm = pcm[:-1]
        if not pcm:
            return []

        events: list[StreamEvent] = []
        try:
            is_final = bool(self._recognizer.AcceptWaveform(pcm))
        except Exception as exc:  # noqa: BLE001
            raise StreamingSTTError(f"Ошибка распознавания Vosk: {exc}") from exc

        if is_final:
            text = _extract_text(self._recognizer.Result(), "text")
            if text:
                events.append(StreamEvent("final", text))
        else:
            text = _extract_text(self._recognizer.PartialResult(), "partial")
            if text:
                events.append(StreamEvent("partial", text))
        return events

    def finalize(self) -> StreamEvent | None:
        if self._closed:
            return None
        self._closed = True
        try:
            text = _extract_text(self._recognizer.FinalResult(), "text")
        except Exception as exc:  # noqa: BLE001
            raise StreamingSTTError(f"Ошибка завершения Vosk: {exc}") from exc
        return StreamEvent("final", text) if text else None

    def close(self) -> None:
        self._closed = True
