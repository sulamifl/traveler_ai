"""Бесплатный перевод через MyMemory API (без API-ключа).

MyMemory — публичный сервис машинного перевода. Анонимный доступ не требует
регистрации и ключа, но имеет суточный лимит на объём символов. Для больших
текстов текст автоматически режется на части, которые отправляются отдельно.

Пример:
    tr = MyMemoryTranslator()
    res = tr.translate("Привет", target_lang="en", source_lang="ru")
    print(res.text)  # "Hi"
"""

from __future__ import annotations

import html
import logging
from typing import Any, Optional

import httpx

from .base import TranslationResult

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.mymemory.translated.net/get"
DEFAULT_TIMEOUT = 20.0
MAX_CHUNK_BYTES = 450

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


class MyMemoryError(RuntimeError):
    """Ошибка бесплатного перевода через MyMemory."""


def _normalize_lang(lang: str) -> str:
    code = lang.strip()
    return _LANG_MAP.get(code.lower(), code)


def _split_text(text: str, max_bytes: int = MAX_CHUNK_BYTES) -> list[str]:
    """Разбить текст на части не длиннее `max_bytes` байт (UTF-8)."""
    text = text.strip()
    if not text:
        return []
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]

    parts: list[str] = []
    for line in text.splitlines() or [text]:
        line = line.strip()
        if not line:
            continue
        if len(line.encode("utf-8")) <= max_bytes:
            parts.append(line)
            continue
        current = ""
        for word in line.split():
            candidate = f"{current} {word}".strip()
            if len(candidate.encode("utf-8")) <= max_bytes:
                current = candidate
                continue
            if current:
                parts.append(current)
            # Очень длинное слово без пробелов режем по символам.
            while len(word.encode("utf-8")) > max_bytes:
                cut = len(word)
                while cut > 1 and len(word[:cut].encode("utf-8")) > max_bytes:
                    cut -= 1
                parts.append(word[:cut])
                word = word[cut:]
            current = word
        if current:
            parts.append(current)
    return parts


class MyMemoryTranslator:
    """Переводчик на базе бесплатного MyMemory API.

    Реализует протокол `Translator`. Ключ не нужен.
    """

    name = "mymemory"
    # MyMemory не поддерживает автоопределение исходного языка.
    supports_autodetect = False

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        email: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self.email = email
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
    ) -> str:
        src = _normalize_lang(source_lang) if source_lang else "Autodetect"
        tgt = _normalize_lang(target_lang)
        params: dict[str, str] = {"q": chunk, "langpair": f"{src}|{tgt}"}
        if self.email:
            params["de"] = self.email

        client = self._get_client()
        try:
            response = client.get(self.base_url, params=params)
        except httpx.HTTPError as exc:
            raise MyMemoryError(f"Сетевая ошибка при переводе: {exc}") from exc

        if response.status_code >= 400:
            if (
                response.status_code == 429
                or "MYMEMORY WARNING" in response.text.upper()
            ):
                raise MyMemoryError(
                    "Суточный лимит бесплатного перевода MyMemory исчерпан"
                )
            raise MyMemoryError(
                f"MyMemory вернул {response.status_code}: {response.text[:200]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise MyMemoryError(
                f"Неожиданный ответ MyMemory: {response.text[:200]}"
            ) from exc

        status = data.get("responseStatus")
        if status not in (None, 200, "200"):
            details = data.get("responseDetails") or data.get("responseData") or ""
            raise MyMemoryError(f"MyMemory отклонил запрос: {details}")

        if data.get("quotaFinished"):
            raise MyMemoryError("Суточный лимит бесплатного перевода MyMemory исчерпан")

        payload = data.get("responseData") or {}
        translated = (payload.get("translatedText") or "").strip()
        if not translated:
            raise MyMemoryError(f"Пустой ответ MyMemory: {response.text[:200]}")
        if "MYMEMORY WARNING" in translated.upper():
            raise MyMemoryError("Суточный лимит бесплатного перевода MyMemory исчерпан")
        translated = html.unescape(translated)
        # Иногда MyMemory возвращает испорченный текст из «????».
        question_marks = translated.count("?")
        if (
            question_marks >= 3
            and question_marks - chunk.count("?") >= 3
            and question_marks / max(1, len(translated)) >= 0.4
        ):
            raise MyMemoryError("MyMemory вернул повреждённый перевод")
        return translated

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

        chunks = _split_text(text)
        translated_parts = [
            self._translate_chunk(chunk, target_lang, source_lang)
            for chunk in chunks
        ]
        translated = " ".join(part for part in translated_parts if part).strip()

        logger.info(
            "Перевод MyMemory выполнен: %s -> %s (%s символов, частей: %s)",
            source_lang or "auto",
            target_lang,
            len(translated),
            len(chunks),
        )
        return TranslationResult(
            text=translated,
            source_lang=source_lang,
            target_lang=target_lang,
        )
