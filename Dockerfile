FROM python:3.10-slim

ENV OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    ORT_NUM_THREADS=1 \
    CT2_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PIPER_NUM_THREADS=1 \
    VOICE_CACHE_SIZE=1 \
    ENABLE_ASR=false \
    ASR_IDLE_UNLOAD_SECONDS=60 \
    PIPER_IDLE_UNLOAD_SECONDS=0 \
    TTS_MODEL=tiny \
    WHISPER_MODEL=tiny \
    WHISPER_COMPUTE_TYPE=int8 \
    OPENAI_PCM_SAMPLE_RATE=24000

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --limit-concurrency 16 --timeout-keep-alive 65"]
