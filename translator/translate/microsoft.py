"""Бесплатный перевод через публичный веб-эндпоинт Microsoft Translator (Edge).

Не требует API-ключа: браузерный эндпоинт `edge.microsoft.com/translate/translatetext`
принимает JSON-массив строк и сам определяет исходный язык (если `from` не задан).
Используется как резервный провайдер, если MyMemory и Google недоступны.

Старый эндпоинт `edge.microsoft.com/translate/auth` с получением токена
Microsoft отключила (возвращает 404), поэтому используется новый прямой
эндпоинт без авторизации.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from .base import TranslationResult
from .mymemory import _split_text

logger = logging.getLogger(__name__)

DEFAULT_TRANSLATE_URL = "https://edge.microsoft.com/translate/translatetext"
DEFAULT_TIMEOUT = 10.0
MAX_CHUNK_BYTES = 3500

_LANG_MAP = {
    "zh": "zh-Hans",
    "zh-cn": "zh-Hans",
    "zh-hans": "zh-Hans",
    "zh-tw": "zh-Hant",
    "zh-hant": "zh-Hant",
    "chi_sim": "zh-Hans",
    "chi_tra": "zh-Hant",
    "eng": "en",
    "rus": "ru",
    "deu": "de",
    "fra": "fr",
    "spa": "es",
    "jpn": "ja",
}

_DEFAULT_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
    ),
}


class MicrosoftFreeError(RuntimeError):
    """Ошибка бесплатного перевода через Microsoft Translator."""


def _normalize_lang(lang: Optional[str]) -> str:
    code = str(lang).strip()
    mapped = _LANG_MAP.get(code.lower(), code)
    if mapped.lower() in ("zh-hans", "zh-hant"):
        return mapped
    return mapped.lower()


def _is_auto(lang: Optional[str]) -> bool:
    return not lang or not str(lang).strip() or str(lang).strip().lower() in (
        "auto",
        "autodetect",
    )


class MicrosoftFreeTranslator:
    """Переводчик через браузерный эндпоинт Microsoft Edge."""

    name = "microsoft"

    def __init__(
        self,
        translate_url: str = DEFAULT_TRANSLATE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        client: Optional[Any] = None,
    ) -> None:
        self.translate_url = translate_url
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
        params: dict[str, str] = {
            "to": _normalize_lang(target_lang),
            "isEnterpriseClient": "false",
        }
        if not _is_auto(source_lang):
            params["from"] = _normalize_lang(source_lang)

        try:
            response = self._get_client().post(
                self.translate_url,
                params=params,
                headers=_DEFAULT_HEADERS,
                json=[chunk],
            )
        except httpx.HTTPError as exc:
            raise MicrosoftFreeError(f"Сетевая ошибка Microsoft: {exc}") from exc

        if response.status_code >= 400:
            raise MicrosoftFreeError(
                f"Microsoft вернул {response.status_code}: {response.text[:160]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise MicrosoftFreeError(
                f"Неожиданный ответ Microsoft: {response.text[:160]}"
            ) from exc

        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise MicrosoftFreeError(
                f"Неожиданный формат ответа Microsoft: {str(data)[:160]}"
            )

        item = data[0]
        translations = item.get("translations") or []
        texts = [
            t.get("text", "")
            for t in translations
            if isinstance(t, dict) and isinstance(t.get("text"), str)
        ]
        translated = "".join(texts).strip()
        if not translated:
            raise MicrosoftFreeError("Microsoft вернул пустой перевод")

        detected = None
        detected_info = item.get("detectedLanguage")
        if isinstance(detected_info, dict) and isinstance(
            detected_info.get("language"), str
        ):
            detected = detected_info["language"]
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
            "Перевод Microsoft выполнен: %s -> %s (%s символов)",
            source_lang or detected or "auto",
            target_lang,
            len(result_text),
        )
        return TranslationResult(
            text=result_text,
            source_lang=source_lang or detected,
            target_lang=target_lang,
        )
