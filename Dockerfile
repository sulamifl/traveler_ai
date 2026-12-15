FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VOSK_MODELS_DIR=/app/models/vosk

# Системные зависимости:
# - tesseract-ocr + языковые пакеты — для pytesseract (русский, английский и языки UI)
# - libglib2.0-0 — для opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-rus \
        tesseract-ocr-deu \
        tesseract-ocr-fra \
        tesseract-ocr-spa \
        tesseract-ocr-chi-sim \
        tesseract-ocr-jpn \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY translator ./translator
RUN pip install --upgrade pip && \
    pip install -e ".[stt,translate,tts,net,ar]"

COPY . .

# Бесплатные офлайн-модели Vosk для русского и английского.
# Остальные языки докачиваются автоматически при первом использовании.
RUN python -m translator.stt.vosk_stt en ru

EXPOSE 8000

CMD ["uvicorn", "translator.net.__main__:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
