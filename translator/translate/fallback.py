"""Цепочка переводчиков с автоматическим переходом на резервный сервис.

Основной сценарий — полностью бесплатный перевод без API-ключей:
если один сервис вернул ошибку (например, закончилась суточная квота
MyMemory), запрос автоматически уходит следующему провайдеру.

Успешные переводы кэшируются в памяти, чтобы повторные запросы не
расходовали лимиты бесплатных сервисов.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Sequence

from .base import TranslationResult

logger = logging.getLogger(__name__)


class TranslationUnavailableError(RuntimeError):
    """Ни один из переводчиков не смог перевести текст."""


class FallbackTranslator:
    """Последовательно пробует несколько переводчиков.

    Реализует протокол `Translator`. В `errors` последнего исключения
    сохраняются подробности по каждому провайдеру (для логов и отладки).
    """

    name = "fallback"

    def __init__(
        self,
        translators: Sequence[Any],
        *,
        cache_size: int = 256,
        cache_ttl: float = 3600.0,
    ) -> None:
        self._translators = [t for t in translators if t is not None]
        if not self._translators:
            raise ValueError("Нужен хотя бы один переводчик")
        self._cache_size = max(0, cache_size)
        self._cache_ttl = cache_ttl
        self._cache: OrderedDict[tuple[str, str, str], tuple[float, TranslationResult]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _cache_key(text: str, target_lang: str, source_lang: Optional[str]):
        return (
            text,
            (target_lang or "").strip().lower(),
            (source_lang or "").strip().lower(),
        )

    def _cache_get(self, key) -> Optional[TranslationResult]:
        if self._cache_size == 0:
            return None
        with self._lock:
            item = self._cache.get(key)
            if item is None:
                return None
            created, result = item
            if self._cache_ttl > 0 and time.monotonic() - created > self._cache_ttl:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return result

    def _cache_set(self, key, result: TranslationResult) -> None:
        if self._cache_size == 0:
            return
        with self._lock:
            self._cache[key] = (time.monotonic(), result)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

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

        key = self._cache_key(text, target_lang, source_lang)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        auto_source = not source_lang or str(source_lang).strip().lower() in (
            "auto",
            "autodetect",
        )
        errors: list[str] = []
        for index, translator in enumerate(self._translators):
            provider = getattr(translator, "name", translator.__class__.__name__)
            if auto_source and getattr(translator, "supports_autodetect", True) is False:
                errors.append(f"{provider}: не поддерживает автоопределение языка")
                continue
            try:
                result = translator.translate(
                    text,
                    target_lang=target_lang,
                    source_lang=source_lang,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{provider}: {exc}")
                logger.warning("Переводчик %s не справился: %s", provider, exc)
                continue

            translated = (result.text or "").strip() if result is not None else ""
            if not translated:
                errors.append(f"{provider}: пустой ответ")
                logger.warning("Переводчик %s вернул пустой перевод", provider)
                continue

            if index > 0:
                logger.info(
                    "Перевод выполнен резервным сервисом %s (после ошибок: %s)",
                    provider,
                    "; ".join(errors),
                )
            self._cache_set(key, result)
            return result

        error = TranslationUnavailableError(
            "Сервисы перевода временно недоступны. Попробуйте ещё раз через минуту."
        )
        error.errors = errors  # type: ignore[attr-defined]
        raise error

    def diagnostics(
        self,
        text: str = "Привет, как дела?",
        target_lang: str = "en",
        source_lang: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Проверить каждый провайдер цепочки по отдельности (для отладки)."""
        auto_source = not source_lang or str(source_lang).strip().lower() in (
            "auto",
            "autodetect",
        )
        results: list[dict[str, Any]] = []
        for translator in self._translators:
            provider = getattr(translator, "name", translator.__class__.__name__)
            entry: dict[str, Any] = {"provider": provider}
            if auto_source and getattr(translator, "supports_autodetect", True) is False:
                entry.update(
                    ok=False,
                    skipped=True,
                    error="не поддерживает автоопределение языка",
                )
                results.append(entry)
                continue
            try:
                result = translator.translate(
                    text,
                    target_lang=target_lang,
                    source_lang=source_lang,
                )
                translated = (getattr(result, "text", "") or "").strip()
                entry.update(
                    ok=bool(translated),
                    text=translated,
                    source_lang=getattr(result, "source_lang", None),
                )
                if not translated:
                    entry["error"] = "пустой ответ"
            except Exception as exc:  # noqa: BLE001
                entry.update(ok=False, error=str(exc))
            results.append(entry)
        return results
