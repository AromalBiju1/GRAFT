FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root user, data directories, and HuggingFace cache directory
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data/uploads /app/data/chroma /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser/.cache

# Root-level modules
COPY --chown=appuser:appuser config.py embeddings.py logging_config.py version.py ./

# Packages
COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser db/ ./db/
COPY --chown=appuser:appuser generation/ ./generation/
COPY --chown=appuser:appuser indexing/ ./indexing/
COPY --chown=appuser:appuser modules/ ./modules/
COPY --chown=appuser:appuser retrieval/ ./retrieval/
COPY --chown=appuser:appuser router/ ./router/
COPY --chown=appuser:appuser tree_store/ ./tree_store/
COPY --chown=appuser:appuser vector_store/ ./vector_store/

USER appuser
EXPOSE 8000

# python:3.11-slim has no curl/wget, so use urllib.
# urlopen raises on connection errors and non-2xx responses, which makes the check fail.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]