# Music Store Support - multi-agent chat app (Python 3.12, as the brief requires)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    DATA_DIR=/app/data \
    MEMORY_DB_PATH=/app/data/memory.sqlite \
    CHROMA_DIR=/app/data/chroma \
    LOG_DIR=/app/logs

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py .
COPY src ./src

# Run as a non-root user. /app/data holds the Chinook cache and saved preferences.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /app/logs \
    && chown -R appuser:appuser /app/data /app/logs
USER appuser

# Bake the local embedding model (~80 MB) into the image, so the container needs no download at start-up.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm-up'])"

VOLUME ["/app/data"]
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)"

# The API key comes from the environment at run time (docker run --env-file .env), never from the image.
CMD ["python", "app.py"]
