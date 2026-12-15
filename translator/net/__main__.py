"""Точка входа сервера: `python -m translator.net`.

Собирает приложение из `Config`: бесплатный переводчик MyMemory (или
DeepSeek при явном выборе), локальный Vosk (или Groq), OCR, ObjectDescriber,
HistoryStore. Запускает uvicorn.
"""

from __future__ import annotations

import logging
import sys

from ..ar.describe import ObjectDescriber
from ..ar.ocr import OCR
from ..config import Config
from ..history.store import HistoryStore
from ..logging_setup import setup_logging
from ..stt.groq_stt import GroqTranscriber
from ..stt.vosk_stt import VoskTranscriber
from ..translate.deepseek import DeepSeekTranslator
from ..translate.mymemory import MyMemoryTranslator
from .server import create_app

logger = logging.getLogger(__name__)


def build_app(cfg: Config | None = None):
    """Собрать FastAPI-приложение из конфига."""
    cfg = cfg or Config.from_env()

    def translator_factory():
        # По умолчанию — бесплатный MyMemory (без ключа).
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
        return MyMemoryTranslator(
            base_url=cfg.mymemory_base_url,
            timeout=cfg.mymemory_timeout,
            email=cfg.mymemory_email,
        )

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

    def stt_factory():
        # По умолчанию — локальный Vosk: бесплатно, без ключа и без сети
        # (после однократной загрузки модели языка).
        provider = cfg.stt_provider
        if provider == "groq" or (provider == "auto" and cfg.groq_api_key):
            if "stt" not in _stt_singleton:
                _stt_singleton["stt"] = GroqTranscriber(
                    api_key=cfg.groq_api_key,
                    model=cfg.groq_model,
                    base_url=cfg.groq_base_url,
                    timeout=cfg.groq_timeout,
                )
            return _stt_singleton["stt"]
        if "vosk" not in _stt_singleton:
            _stt_singleton["vosk"] = VoskTranscriber(
                models_dir=cfg.vosk_models_dir,
                model_dir=cfg.vosk_model_dir,
                auto_download=cfg.vosk_auto_download,
            )
        return _stt_singleton["vosk"]

    return create_app(
        translator_factory=translator_factory,
        history_factory=history_factory,
        describer_factory=describer_factory,
        stt_factory=stt_factory,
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
