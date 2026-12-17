"""Бесплатный перевод через публичный веб-эндпоинт Google Translate.

Не требует API-ключа. Используется как резервный провайдер, когда у
MyMemory заканчивается бесплатная квота. Эндпоинт неофициальный, поэтому
в приложении он работает в цепочке с другими бесплатными переводчиками.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

import httpx

from .base import TranslationResult
from .mymemory import _split_text

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://translate.googleapis.com/translate_a/single"
DEFAULT_HTML_URL = "https://translate-pa.googleapis.com/v1/translateHtml"
# Публичный ключ, который использует веб-интерфейс translate.goog.
# Пользователю ничего настраивать не нужно; при сбое работает следующий провайдер.
DEFAULT_HTML_API_KEY = "AIzaSyATBXajvzQLTDHEQbcpq0Ihe0vWDHmO520"
DEFAULT_TIMEOUT = 10.0
MAX_CHUNK_BYTES = 1500

_DEFAULT_HEADERS = {
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}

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
            response = self._get_client().get(
                self.base_url, params=params, headers=_DEFAULT_HEADERS
            )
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


class GoogleHtmlTranslator:
    """Второй бесплатный эндпоинт Google (`translate-pa.googleapis.com`).

    Иногда `translate.googleapis.com/translate_a/single` недоступен с серверных
    IP, тогда этот веб-эндпоинт продолжает работать. Ключ публичный, от
    пользователя никаких настроек не требуется.
    """

    name = "google_html"

    def __init__(
        self,
        base_url: str = DEFAULT_HTML_URL,
        api_key: str = DEFAULT_HTML_API_KEY,
        timeout: float = DEFAULT_TIMEOUT,
        client: Optional[Any] = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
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
        source = _normalize_lang(source_lang)
        target = _normalize_lang(target_lang)
        # Формат запроса веб-интерфейса Google Translate.
        payload = [[[chunk], source, target], "wt_lib"]
        headers = {
            "X-Goog-API-Key": self.api_key,
            "Content-Type": "application/json+protobuf",
            "Accept": "application/json",
            "User-Agent": _DEFAULT_HEADERS["User-Agent"],
        }
        try:
            response = self._get_client().post(
                self.base_url,
                headers=headers,
                content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            )
        except httpx.HTTPError as exc:
            raise GoogleFreeError(f"Сетевая ошибка Google (web): {exc}") from exc

        if response.status_code >= 400:
            raise GoogleFreeError(
                f"Google (web) вернул {response.status_code}: {response.text[:160]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise GoogleFreeError(
                f"Неожиданный ответ Google (web): {response.text[:160]}"
            ) from exc

        if not isinstance(data, list) or not data:
            raise GoogleFreeError(
                f"Неожиданный формат ответа Google (web): {str(data)[:160]}"
            )

        segments = data[0]
        if isinstance(segments, str):
            translated = segments.strip()
        elif isinstance(segments, list):
            translated = "".join(
                part for part in segments if isinstance(part, str)
            ).strip()
        else:
            raise GoogleFreeError(
                f"Неожиданный формат перевода Google (web): {str(data)[:160]}"
            )
        if not translated:
            raise GoogleFreeError("Google (web) вернул пустой перевод")

        detected = None
        if len(data) > 1 and isinstance(data[1], list) and data[1]:
            if isinstance(data[1][0], str):
                detected = data[1][0]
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
            "Перевод Google (web) выполнен: %s -> %s (%s символов)",
            source_lang or detected or "auto",
            target_lang,
            len(result_text),
        )
        return TranslationResult(
            text=result_text,
            source_lang=source_lang or detected,
            target_lang=target_lang,
        )

