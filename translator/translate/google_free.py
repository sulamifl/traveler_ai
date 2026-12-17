"""Бесплатный перевод через публичный веб-эндпоинт Google Translate.

Не требует API-ключа. Используется как резервный провайдер, когда у
MyMemory заканчивается бесплатная квота. Эндпоинт неофициальный, поэтому
в приложении он работает в цепочке с другими бесплатными переводчиками.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from .base import TranslationResult
from .mymemory import _split_text

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://translate.googleapis.com/translate_a/single"
DEFAULT_TIMEOUT = 10.0
MAX_CHUNK_BYTES = 1500

_LANG_MAP = {
    "zh": "zh-CN",
    "chi_sim": "zh-CN",
    "eng": "en",
    "rus": "ru",
    "deu": "de",
    "fra": "fr",
    "spa": "es",
    "jpn": "ja",
}


class GoogleFreeError(RuntimeError):
    """Ошибка бесплатного перевода через Google Translate."""


def _normalize_lang(lang: Optional[str]) -> str:
    if not lang or not str(lang).strip():
        return "auto"
    code = str(lang).strip()
    if code.lower() in ("auto", "autodetect"):
        return "auto"
    return _LANG_MAP.get(code.lower(), code)


class GoogleFreeTranslator:
    """Переводчик через публичный эндпоинт `translate.googleapis.com`."""

    name = "google"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        client: Optional[Any] = None,
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=True)
        return self._client

    def _translate_chunk(
        self,
        chunk: str,
        target_lang: str,
        source_lang: Optional[str],
    ) -> tuple[str, Optional[str]]:
        params = {
            "client": "gtx",
            "sl": _normalize_lang(source_lang),
            "tl": _normalize_lang(target_lang),
            "dt": "t",
            "ie": "UTF-8",
            "oe": "UTF-8",
            "q": chunk,
        }
        try:
            response = self._get_client().get(self.base_url, params=params)
        except httpx.HTTPError as exc:
            raise GoogleFreeError(f"Сетевая ошибка Google: {exc}") from exc

        if response.status_code >= 400:
            raise GoogleFreeError(
                f"Google вернул {response.status_code}: {response.text[:160]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise GoogleFreeError(
                f"Неожиданный ответ Google: {response.text[:160]}"
            ) from exc

        segments = data[0] if isinstance(data, list) and data else None
        if not isinstance(segments, list):
            raise GoogleFreeError(f"Неожиданный формат ответа Google: {str(data)[:160]}")

        parts: list[str] = []
        for segment in segments:
            if (
                isinstance(segment, (list, tuple))
                and segment
                and isinstance(segment[0], str)
            ):
                parts.append(segment[0])

        translated = "".join(parts).strip()
        if not translated:
            raise GoogleFreeError("Google вернул пустой перевод")

        detected = None
        if len(data) > 2 and isinstance(data[2], str):
            detected = data[2]
        return translated, detected

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: Optional[str] = None,
    ) -> TranslationResult:
        if not text or not text.strip():
            raise ValueError("Пустой текст для перевода")
        if not target_lang:
            raise ValueError("Не указан целевой язык")

        chunks = _split_text(text, MAX_CHUNK_BYTES)
        parts: list[str] = []
        detected: Optional[str] = None
        for chunk in chunks:
            translated, chunk_detected = self._translate_chunk(
                chunk, target_lang, source_lang
            )
            parts.append(translated)
            if detected is None and chunk_detected:
                detected = chunk_detected

        result_text = " ".join(part for part in parts if part).strip()
        logger.info(
            "Перевод Google выполнен: %s -> %s (%s символов)",
            source_lang or detected or "auto",
            target_lang,
            len(result_text),
        )
        return TranslationResult(
            text=result_text,
            source_lang=source_lang or detected,
            target_lang=target_lang,
        )
