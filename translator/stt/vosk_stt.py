"""Локальное распознавание речи через Vosk (без API-ключа и без сети).

Vosk — офлайн-движок распознавания речи. Для каждого языка используется
небольшая модель (~40–50 МБ), которая один раз скачивается в папку моделей
(`VOSK_MODELS_DIR`, по умолчанию `models/vosk`) и дальше работает без интернета.

Поддерживаемый формат аудио — WAV 16 кГц, моно, 16 бит (именно такой файл
записывает браузерный интерфейс). Другие WAV автоматически приводятся к
16 кГц моно.

Пример:
    stt = VoskTranscriber()
    result = stt.transcribe("speech.wav", language="ru")
    print(result.text)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import logging
import os
import shutil
import threading
import time
import wave
import zipfile
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

from .base import TranscriptionResult, TranscriptionSegment
from .streaming import VoskStreamingRecognizer

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = "models/vosk"
DEFAULT_LANGUAGE = "en"
MODEL_DOWNLOAD_TIMEOUT = 300.0

# Язык интерфейса -> имя архива модели Vosk на alphacephei.com
MODEL_URLS: dict[str, str] = {
    "en": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
    "ru": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
    "de": "https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip",
    "fr": "https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip",
    "es": "https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip",
    "zh": "https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip",
    "ja": "https://alphacephei.com/vosk/models/vosk-model-small-ja-0.22.zip",
}


class VoskSTTError(RuntimeError):
    """Ошибка локального распознавания речи."""


def _model_name(url: str) -> str:
    return Path(url).name.removesuffix(".zip")


def _resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Линейно пересэмплировать моно-сигнал float32 в 16 кГц."""
    if sample_rate == 16000 or samples.size == 0:
        return samples
    duration = samples.size / float(sample_rate)
    new_size = max(1, int(round(duration * 16000)))
    x_old = np.linspace(0.0, duration, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, duration, num=new_size, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def read_wav_as_pcm16(path: str | Path) -> tuple[bytes, int]:
    """Прочитать WAV и вернуть (PCM16 моно 16 кГц, sample_rate)."""
    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.getnframes()
            raw = wf.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise VoskSTTError(
            f"Не удалось прочитать WAV-файл {path}: {exc}. "
            "Нужен WAV (PCM 16 бит); браузер записывает его автоматически."
        ) from exc

    if width != 2:
        raise VoskSTTError(
            f"Поддерживается только 16-битный WAV, получено {width * 8} бит"
        )
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if channels > 1:
        usable = (audio.size // channels) * channels
        audio = audio[:usable].reshape(-1, channels).mean(axis=1)
    audio /= 32768.0
    audio = _resample_to_16k(audio, rate)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
    return pcm.tobytes(), 16000


class VoskTranscriber:
    """Офлайн-распознавание речи через Vosk."""

    def __init__(
        self,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        model_dir: Optional[str | Path] = None,
        language: str = DEFAULT_LANGUAGE,
        auto_download: bool = True,
        timeout: float = MODEL_DOWNLOAD_TIMEOUT,
        client: Optional[Any] = None,
        model_factory: Optional[Any] = None,
        recognizer_factory: Optional[Any] = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.model_dir = Path(model_dir) if model_dir else None
        self.language = language
        self.auto_download = auto_download
        self.timeout = timeout
        self._client = client
        self._model_factory = model_factory
        self._recognizer_factory = recognizer_factory
        self._models: dict[str, Any] = {}
        self._model_lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=True)
        return self._client

    def _download_archive(self, url: str, dest: Path) -> None:
        """Скачать файл, по возможности параллельными range-запросами."""
        client = self._get_client()
        try:
            head = client.head(url)
            final_url = str(getattr(head, "url", url))
            size = int(head.headers.get("content-length") or 0)
        except httpx.HTTPError:
            head = None
            final_url = url
            size = 0

        if size <= 0:
            response = client.get(url)
            if response.status_code >= 400:
                raise VoskSTTError(
                    f"Не удалось скачать модель Vosk: HTTP {response.status_code}"
                )
            dest.write_bytes(response.content)
            return

        chunk_size = 256 * 1024
        ranges = [
            (start, min(start + chunk_size - 1, size - 1))
            for start in range(0, size, chunk_size)
        ]

        def fetch(start: int, end: int) -> bytes:
            last_exc: Optional[Exception] = None
            for attempt in range(5):
                try:
                    with httpx.Client(
                        timeout=max(self.timeout, 30.0), follow_redirects=True
                    ) as c:
                        r = c.get(
                            final_url,
                            headers={"Range": f"bytes={start}-{end}"},
                        )
                        if r.status_code in (200, 206) and r.content:
                            if r.status_code == 200 and start != 0:
                                raise VoskSTTError("Сервер не поддерживает Range")
                            return r.content
                        last_exc = VoskSTTError(f"HTTP {r.status_code}")
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                time.sleep(1 + attempt)
            raise VoskSTTError(
                f"Не удалось скачать часть модели ({start}-{end}): {last_exc}"
            )

        buf = bytearray(size)
        workers = min(32, len(ranges))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(fetch, s, e): (s, e) for s, e in ranges
                }
                for fut in concurrent.futures.as_completed(futs):
                    s, e = futs[fut]
                    data = fut.result()
                    if len(data) != e - s + 1:
                        raise VoskSTTError(
                            f"Неполный ответ при скачивании модели ({s}-{e})"
                        )
                    buf[s : e + 1] = data
        except VoskSTTError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoskSTTError(f"Ошибка загрузки модели Vosk: {exc}") from exc
        dest.write_bytes(bytes(buf))

    def _download_model(self, lang: str) -> Path:
        url = MODEL_URLS.get(lang)
        if not url:
            raise VoskSTTError(
                f"Нет бесплатной модели Vosk для языка '{lang}'. "
                f"Доступны: {', '.join(sorted(MODEL_URLS))}"
            )
        name = _model_name(url)
        target = self.models_dir / name
        if (target / "am" / "final.mdl").exists() or (target / "conf").is_dir():
            return target

        self.models_dir.mkdir(parents=True, exist_ok=True)
        archive = self.models_dir / f"{name}.zip"
        logger.info("Скачивание модели Vosk %s из %s", name, url)
        try:
            self._download_archive(url, archive)
            with zipfile.ZipFile(archive) as zf:
                tmp = self.models_dir / f".{name}.extracting"
                if tmp.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
                zf.extractall(tmp)
                extracted = tmp / name
                root = extracted if extracted.is_dir() else tmp
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.move(str(root), str(target))
                shutil.rmtree(tmp, ignore_errors=True)
        except VoskSTTError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoskSTTError(f"Ошибка загрузки модели Vosk: {exc}") from exc
        finally:
            try:
                archive.unlink(missing_ok=True)
            except OSError:
                pass
        return target

    def _resolve_model_dir(self, lang: str) -> Path:
        if self.model_dir is not None:
            if not self.model_dir.is_dir():
                raise VoskSTTError(f"Папка модели Vosk не найдена: {self.model_dir}")
            return self.model_dir

        url = MODEL_URLS.get(lang)
        if not url:
            raise VoskSTTError(
                f"Нет бесплатной модели Vosk для языка '{lang}'. "
                f"Доступны: {', '.join(sorted(MODEL_URLS))}"
            )
        target = self.models_dir / _model_name(url)
        if target.is_dir():
            return target
        if not self.auto_download:
            raise VoskSTTError(
                f"Модель Vosk для '{lang}' не найдена в {target}. "
                "Включите VOSK_AUTO_DOWNLOAD или положите модель вручную."
            )
        return self._download_model(lang)

    def _get_model(self, lang: str) -> Any:
        if lang in self._models:
            return self._models[lang]
        with self._model_lock:
            if lang in self._models:
                return self._models[lang]
            if self._model_factory is not None:
                model = self._model_factory(str(self._resolve_model_dir(lang)))
            else:
                try:
                    from vosk import Model
                except ImportError as exc:  # pragma: no cover
                    raise VoskSTTError(
                        "vosk не установлен. Установите: pip install vosk"
                    ) from exc
                model = Model(str(self._resolve_model_dir(lang)))
            self._models[lang] = model
            return model

    def stream(
        self,
        language: Optional[str] = None,
        sample_rate: int = 16000,
    ) -> VoskStreamingRecognizer:
        """Создать потоковый распознаватель для языка (модель кэшируется)."""
        lang = (language or self.language or DEFAULT_LANGUAGE).lower()
        model = self._get_model(lang)
        return VoskStreamingRecognizer(model=model, sample_rate=sample_rate)

    def _make_recognizer(self, model: Any, sample_rate: int) -> Any:
        if self._recognizer_factory is not None:
            return self._recognizer_factory(model, sample_rate)
        from vosk import KaldiRecognizer

        return KaldiRecognizer(model, sample_rate)

    def transcribe(
        self,
        audio_path: str | Path,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        path = Path(audio_path)
        if not path.exists():
            raise VoskSTTError(f"Файл не найден: {path}")

        lang = (language or self.language or DEFAULT_LANGUAGE).lower()
        pcm, sample_rate = read_wav_as_pcm16(path)
        model = self._get_model(lang)
        recognizer = self._make_recognizer(model, sample_rate)

        segments: list[TranscriptionSegment] = []
        texts: list[str] = []
        chunk_size = 4000
        for offset in range(0, len(pcm), chunk_size):
            chunk = pcm[offset : offset + chunk_size]
            if recognizer.AcceptWaveform(chunk):
                try:
                    data = json.loads(recognizer.Result())
                except (ValueError, TypeError):
                    continue
                text = (data.get("text") or "").strip()
                if text:
                    texts.append(text)
                    segments.append(
                        TranscriptionSegment(start=0.0, end=0.0, text=text)
                    )
        try:
            final = json.loads(recognizer.FinalResult())
        except (ValueError, TypeError):
            final = {}
        final_text = (final.get("text") or "").strip()
        if final_text:
            texts.append(final_text)
            segments.append(
                TranscriptionSegment(start=0.0, end=0.0, text=final_text)
            )

        text = " ".join(texts).strip()
        logger.info("Vosk STT: lang=%s, len=%s", lang, len(text))
        return TranscriptionResult(text=text, language=lang, segments=segments)


def _main(argv: Optional[list[str]] = None) -> int:
    """Скачать модели Vosk: `python -m translator.stt.vosk_stt en ru`."""
    import sys

    langs = argv if argv is not None else sys.argv[1:]
    if not langs:
        print(f"Укажите языки из списка: {', '.join(sorted(MODEL_URLS))}")
        return 1
    stt = VoskTranscriber(
        models_dir=os.environ.get("VOSK_MODELS_DIR", DEFAULT_MODELS_DIR)
    )
    for lang in langs:
        try:
            path = stt._resolve_model_dir(lang.lower())
            print(f"{lang}: модель готова — {path}")
        except VoskSTTError as exc:
            print(f"{lang}: ошибка — {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
