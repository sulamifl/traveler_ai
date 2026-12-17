"""Бесплатный перевод через публичный эндпоинт Microsoft Translator (Edge).

Не требует API-ключа: браузерный эндпоинт Microsoft сам выдаёт временный
токен по запросу на `edge.microsoft.com/translate/auth`. Используется как
резервный провайдер, если MyMemory и Google недоступны.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from typing import Any, Optional

import httpx

from .base import TranslationResult
from .mymemory import _split_text

logger = logging.getLogger(__name__)

DEFAULT_AUTH_URL = "https://edge.microsoft.com/translate/auth"
DEFAULT_TRANSLATE_URL = "https://api-edge.cognitive.microsofttranslator.com/translate"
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


def _token_expiry(token: str) -> Optional[float]:
    """Достать exp из JWT, не проверяя подпись."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
        exp = data.get("exp")
        return float(exp) if exp is not None else None
    except Exception:  # noqa: BLE001
        return None


class MicrosoftFreeTranslator:
    """Переводчик через браузерный эндпоинт Microsoft Edge."""

    name = "microsoft"

    def __init__(
        self,
        auth_url: str = DEFAULT_AUTH_URL,
        translate_url: str = DEFAULT_TRANSLATE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        client: Optional[Any] = None,
    ) -> None:
        self.auth_url = auth_url
        self.translate_url = translate_url
        self.timeout = timeout
        self._client = client
        self._token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._token_lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=True)
        return self._client

    def _get_token(self, client: Any, *, force: bool = False) -> str:
        with self._token_lock:
            now = time.time()
            if (
                not force
                and self._token
                and self._token_expires_at - 60 > now
            ):
                return self._token

            try:
                response = client.get(self.auth_url)
            except httpx.HTTPError as exc:
                raise MicrosoftFreeError(
                    f"Сетевая ошибка при получении токена Microsoft: {exc}"
                ) from exc
            if response.status_code >= 400:
                raise MicrosoftFreeError(
                    f"Microsoft auth вернул {response.status_code}: {response.text[:160]}"
                )
            token = (response.text or "").strip()
            if not token:
                raise MicrosoftFreeError("Microsoft не выдал токен перевода")

            self._token = token
            expiry = _token_expiry(token)
            self._token_expires_at = expiry if expiry is not None else now + 8 * 60
            return token

    def _translate_chunk(
        self,
        chunk: str,
        target_lang: str,
        source_lang: Optional[str],
    ) -> tuple[str, Optional[str]]:
        client = self._get_client()
        params: dict[str, str] = {
            "api-version": "3.0",
            "to": _normalize_lang(target_lang),
        }
        if not _is_auto(source_lang):
            params["from"] = _normalize_lang(source_lang)

        response = None
        for attempt in range(2):
            token = self._get_token(client, force=attempt > 0)
            try:
                response = client.post(
                    self.translate_url,
                    params=params,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    json=[{"Text": chunk}],
                )
            except httpx.HTTPError as exc:
                raise MicrosoftFreeError(f"Сетевая ошибка Microsoft: {exc}") from exc

            if response.status_code == 401 and attempt == 0:
                continue
            break

        assert response is not None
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
        if isinstance(detected_info, dict) and isinstance(detected_info.get("language"), str):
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
