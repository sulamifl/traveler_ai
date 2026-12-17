"""Конфигурация приложения через переменные окружения.

Все настройки читаются из env с разумными дефолтами. Значения можно
переопределить аргументами CLI — они имеют приоритет над env.

Пример:
    cfg = Config.from_env()
    print(cfg.deepseek_api_key, cfg.whisper_model)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def _env_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} должен быть целым числом, получено: {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} должен быть числом, получено: {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    """Настройки приложения.

    Все поля имеют дефолты, чтобы приложение запускалось «из коробки»:
    перевод и распознавание речи работают бесплатно и без API-ключей.
    """

    # STT: по умолчанию локальный Vosk (бесплатно, без ключа)
    stt_provider: str = "vosk"
    vosk_models_dir: str = "models/vosk"
    vosk_model_dir: Optional[str] = None
    vosk_auto_download: bool = True

    # STT (опционально Groq Whisper API, если задан ключ)
    groq_api_key: Optional[str] = None
    groq_model: str = "whisper-large-v3-turbo"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_timeout: float = 60.0

    # Перевод: по умолчанию бесплатная цепочка MyMemory → Google → Microsoft
    translate_provider: str = "mymemory"
    mymemory_base_url: str = "https://api.mymemory.translated.net/get"
    mymemory_timeout: float = 20.0
    mymemory_email: Optional[str] = None

    # Перевод (опционально DeepSeek, если задан ключ)
    deepseek_api_key: Optional[str] = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    deepseek_timeout: float = 30.0

    # OCR (Tesseract)
    tesseract_cmd: Optional[str] = None
    tesseract_tessdata_dir: Optional[str] = None

    # TTS
    tts_rate: str = "+0%"
    tts_volume: str = "+0%"

    # Аудио
    audio_sample_rate: int = 16_000
    audio_channels: int = 1
    audio_dtype: str = "int16"

    # Потоковый перевод: промежуточный перевод по мере речи
    stream_partial_translate: bool = True
    stream_partial_interval: float = 2.0

    # История
    history_db_path: str = "history.db"

    # Логирование
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Config":
        """Собрать конфиг из переменных окружения."""
        return cls(
            stt_provider=(_env_str("STT_PROVIDER", cls.stt_provider) or cls.stt_provider).lower(),
            vosk_models_dir=_env_str("VOSK_MODELS_DIR", cls.vosk_models_dir)
            or cls.vosk_models_dir,
            vosk_model_dir=_env_str("VOSK_MODEL_DIR"),
            vosk_auto_download=_env_bool("VOSK_AUTO_DOWNLOAD", cls.vosk_auto_download),
            groq_api_key=_env_str("GROQ_API_KEY"),
            groq_model=_env_str("GROQ_MODEL", cls.groq_model) or cls.groq_model,
            groq_base_url=_env_str("GROQ_BASE_URL", cls.groq_base_url) or cls.groq_base_url,
            groq_timeout=_env_float("GROQ_TIMEOUT", cls.groq_timeout),
            translate_provider=(
                _env_str("TRANSLATE_PROVIDER", cls.translate_provider)
                or cls.translate_provider
            ).lower(),
            mymemory_base_url=(
                _env_str("MYMEMORY_BASE_URL", cls.mymemory_base_url)
                or cls.mymemory_base_url
            ),
            mymemory_timeout=_env_float("MYMEMORY_TIMEOUT", cls.mymemory_timeout),
            mymemory_email=_env_str("MYMEMORY_EMAIL"),
            deepseek_api_key=_env_str("DEEPSEEK_API_KEY"),
            deepseek_base_url=_env_str("DEEPSEEK_BASE_URL", cls.deepseek_base_url)
            or cls.deepseek_base_url,
            deepseek_model=_env_str("DEEPSEEK_MODEL", cls.deepseek_model) or cls.deepseek_model,
            deepseek_timeout=_env_float("DEEPSEEK_TIMEOUT", cls.deepseek_timeout),
            tesseract_cmd=_env_str("TESSERACT_CMD"),
            tesseract_tessdata_dir=_env_str("TESSDATA_PREFIX"),
            tts_rate=_env_str("TTS_RATE", cls.tts_rate) or cls.tts_rate,
            tts_volume=_env_str("TTS_VOLUME", cls.tts_volume) or cls.tts_volume,
            audio_sample_rate=_env_int("AUDIO_SAMPLE_RATE", cls.audio_sample_rate),
            audio_channels=_env_int("AUDIO_CHANNELS", cls.audio_channels),
            audio_dtype=_env_str("AUDIO_DTYPE", cls.audio_dtype) or cls.audio_dtype,
            stream_partial_translate=_env_bool(
                "STREAM_PARTIAL_TRANSLATE", cls.stream_partial_translate
            ),
            stream_partial_interval=_env_float(
                "STREAM_PARTIAL_INTERVAL", cls.stream_partial_interval
            ),
            history_db_path=_env_str("HISTORY_DB_PATH", cls.history_db_path)
            or cls.history_db_path,
            log_level=(_env_str("LOG_LEVEL", cls.log_level) or cls.log_level).upper(),
        )
