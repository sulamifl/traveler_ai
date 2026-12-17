"""Точка входа сервера: `python -m translator.net`.

Собирает приложение из `Config`: бесплатный переводчик (MyMemory с
резервными Google и Microsoft, либо DeepSeek при явном выборе), локальный
Vosk (или Groq), OCR, ObjectDescriber, HistoryStore. Запускает uvicorn.
"""

from __future__ import annotations

import logging
import sys
import threading

from ..ar.describe import ObjectDescriber
from ..ar.ocr import OCR
from ..config import Config
from ..history.store import HistoryStore
from ..logging_setup import setup_logging
from ..stt.groq_stt import GroqTranscriber
from ..stt.vosk_stt import VoskTranscriber
from ..translate.deepseek import DeepSeekTranslator
from ..translate.fallback import FallbackTranslator
from ..translate.google_free import GoogleFreeTranslator, GoogleHtmlTranslator
from ..translate.microsoft import MicrosoftFreeTranslator
from ..translate.mymemory import MyMemoryTranslator
from .server import create_app

logger = logging.getLogger(__name__)


def build_app(cfg: Config | None = None):
    """Собрать FastAPI-приложение из конфига."""
    cfg = cfg or Config.from_env()

    _translator_singleton: dict[str, object] = {}
    _translator_lock = threading.Lock()

    def _build_translator():
        # DeepSeek используется только если провайдер выбран явно или задан
        # режим auto и есть ключ.
        provider = cfg.translate_provider
        if provider == "deepseek" or (provider == "auto" and cfg.deepseek_api_key):
            return DeepSeekTranslator(
                api_key=cfg.deepseek_api_key,
                base_url=cfg.deepseek_base_url,
                model=cfg.deepseek_model,
                timeout=cfg.deepseek_timeout,
            )

        # По умолчанию — бесплатная цепочка без ключей. Если у MyMemory
        # закончилась квота или сервис недоступен, перевод автоматически
        # уходит следующему провайдеру.
        mymemory = MyMemoryTranslator(
            base_url=cfg.mymemory_base_url,
            timeout=cfg.mymemory_timeout,
            email=cfg.mymemory_email,
        )
        google = GoogleFreeTranslator()
        google_html = GoogleHtmlTranslator()
        microsoft = MicrosoftFreeTranslator()
        if provider in ("google", "google_free", "googlefree"):
            providers = [google, google_html, microsoft, mymemory]
        elif provider in ("microsoft", "bing", "edge"):
            providers = [microsoft, google, google_html, mymemory]
        else:
            providers = [mymemory, microsoft, google_html, google]
        return FallbackTranslator(providers)

    def translator_factory():
        # Один экземпляр на приложение: переиспользует HTTP-соединения и кэш.
        if "translator" not in _translator_singleton:
            with _translator_lock:
                if "translator" not in _translator_singleton:
                    _translator_singleton["translator"] = _build_translator()
        return _translator_singleton["translator"]

    def history_factory() -> HistoryStore:
        return HistoryStore(cfg.history_db_path)

    def describer_factory() -> ObjectDescriber:
        def ocr_factory(source_lang: str) -> OCR:
            # source_lang приходит из формы как код Tesseract (eng/rus/...).
            # Если пусто — используем английский по умолчанию.
            return OCR(
                lang=source_lang or "eng",
                tesseract_cmd=cfg.tesseract_cmd,
                tessdata_dir=cfg.tesseract_tessdata_dir,
            )

        return ObjectDescriber(
            ocr_factory=ocr_factory,
            translator=translator_factory(),
        )

    _stt_singleton: dict[str, object] = {}

    def _get_vosk() -> VoskTranscriber:
        if "vosk" not in _stt_singleton:
            _stt_singleton["vosk"] = VoskTranscriber(
                models_dir=cfg.vosk_models_dir,
                model_dir=cfg.vosk_model_dir,
                auto_download=cfg.vosk_auto_download,
            )
        return _stt_singleton["vosk"]  # type: ignore[return-value]

    def _use_groq() -> bool:
        return cfg.stt_provider == "groq" or (
            cfg.stt_provider == "auto" and bool(cfg.groq_api_key)
        )

    def stt_factory():
        # По умолчанию — локальный Vosk: бесплатно, без ключа и без сети
        # (после однократной загрузки модели языка).
        if _use_groq():
            if "stt" not in _stt_singleton:
                _stt_singleton["stt"] = GroqTranscriber(
                    api_key=cfg.groq_api_key,
                    model=cfg.groq_model,
                    base_url=cfg.groq_base_url,
                    timeout=cfg.groq_timeout,
                )
            return _stt_singleton["stt"]
        return _get_vosk()

    def streaming_factory(language: str, sample_rate: int):
        # Потоковый режим работает на локальном Vosk: он умеет отдавать
        # промежуточные результаты по мере поступления аудио.
        if _use_groq():
            raise RuntimeError(
                "Потоковое распознавание доступно только с STT_PROVIDER=vosk"
            )
        return _get_vosk().stream(language, sample_rate)

    return create_app(
        translator_factory=translator_factory,
        history_factory=history_factory,
        describer_factory=describer_factory,
        stt_factory=stt_factory,
        streaming_factory=streaming_factory,
        partial_translate=cfg.stream_partial_translate,
        partial_translate_interval=cfg.stream_partial_interval,
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="translator.net", description="WebSocket-сервер переводчика")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    cfg = Config.from_env()
    setup_logging("DEBUG" if args.verbose else cfg.log_level)

    if args.reload:
        # reload требует строку импорта, а не объект
        import uvicorn

        uvicorn.run(
            "translator.net.__main__:build_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
        )
        return 0

    import uvicorn

    uvicorn.run(build_app(cfg), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
