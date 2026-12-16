"""Тесты конфигурации и логирования."""

from __future__ import annotations

import logging

import pytest

from translator.config import Config
from translator.logging_setup import setup_logging


def test_defaults(monkeypatch):
    for name in (
        "STT_PROVIDER",
        "TRANSLATE_PROVIDER",
        "VOSK_MODELS_DIR",
        "VOSK_MODEL_DIR",
        "VOSK_AUTO_DOWNLOAD",
        "MYMEMORY_BASE_URL",
        "MYMEMORY_TIMEOUT",
        "MYMEMORY_EMAIL",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_TIMEOUT",
        "GROQ_API_KEY",
        "TESSERACT_CMD",
        "TESSDATA_PREFIX",
        "TTS_RATE",
        "TTS_VOLUME",
        "AUDIO_SAMPLE_RATE",
        "AUDIO_CHANNELS",
        "AUDIO_DTYPE",
        "STREAM_PARTIAL_TRANSLATE",
        "STREAM_PARTIAL_INTERVAL",
        "HISTORY_DB_PATH",
        "LOG_LEVEL",
    ):
        monkeypatch.delenv(name, raising=False)

    cfg = Config.from_env()
    assert cfg.stt_provider == "vosk"
    assert cfg.translate_provider == "mymemory"
    assert cfg.vosk_models_dir == "models/vosk"
    assert cfg.vosk_auto_download is True
    assert cfg.deepseek_api_key is None
    assert cfg.groq_api_key is None
    assert cfg.audio_sample_rate == 16_000
    assert cfg.audio_channels == 1
    assert cfg.stream_partial_translate is True
    assert cfg.stream_partial_interval == 2.0
    assert cfg.history_db_path == "history.db"
    assert cfg.log_level == "INFO"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "GROQ")
    monkeypatch.setenv("TRANSLATE_PROVIDER", "DeepSeek")
    monkeypatch.setenv("VOSK_MODELS_DIR", "custom/models")
    monkeypatch.setenv("VOSK_AUTO_DOWNLOAD", "false")
    monkeypatch.setenv("MYMEMORY_EMAIL", "user@example.com")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("AUDIO_SAMPLE_RATE", "8000")
    monkeypatch.setenv("DEEPSEEK_TIMEOUT", "5.5")
    monkeypatch.setenv("TESSERACT_CMD", "C:/tess/tesseract.exe")
    monkeypatch.setenv("TESSDATA_PREFIX", "C:/tess/tessdata")
    monkeypatch.setenv("STREAM_PARTIAL_TRANSLATE", "false")
    monkeypatch.setenv("STREAM_PARTIAL_INTERVAL", "0.5")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    cfg = Config.from_env()
    assert cfg.stt_provider == "groq"
    assert cfg.translate_provider == "deepseek"
    assert cfg.vosk_models_dir == "custom/models"
    assert cfg.vosk_auto_download is False
    assert cfg.mymemory_email == "user@example.com"
    assert cfg.deepseek_api_key == "sk-test"
    assert cfg.audio_sample_rate == 8000
    assert cfg.deepseek_timeout == 5.5
    assert cfg.tesseract_cmd == "C:/tess/tesseract.exe"
    assert cfg.tesseract_tessdata_dir == "C:/tess/tessdata"
    assert cfg.stream_partial_translate is False
    assert cfg.stream_partial_interval == 0.5
    assert cfg.log_level == "DEBUG"


def test_invalid_int_raises(monkeypatch):
    monkeypatch.setenv("AUDIO_SAMPLE_RATE", "not-a-number")
    with pytest.raises(ValueError):
        Config.from_env()


def test_invalid_float_raises(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_TIMEOUT", "abc")
    with pytest.raises(ValueError):
        Config.from_env()


def test_setup_logging_sets_level():
    setup_logging("WARNING")
    assert logging.getLogger().level == logging.WARNING
    setup_logging("INFO")
    assert logging.getLogger().level == logging.INFO


def test_setup_logging_idempotent():
    setup_logging("INFO")
    setup_logging("INFO")
    handlers = [
        h for h in logging.getLogger().handlers
        if getattr(h, "_translator_handler", False)
    ]
    assert len(handlers) == 1


def test_setup_logging_invalid_level():
    with pytest.raises(ValueError):
        setup_logging("NOPE")
