# syntax=docker/dockerfile:1
#
# Document Intelligence Service: a CPU-only image with Tesseract and every
# model baked in, so the running container never downloads anything.

FROM python:3.12-slim

# uv, pinned to the version that wrote uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /bin/

# Tesseract is a system program, not a Python package.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
       tesseract-ocr-spa tesseract-ocr-deu tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. Dependencies only. This layer is rebuilt only when the lock file changes,
#    not on every code change. The spaCy model is a locked dependency, and
#    torch comes from PyTorch's CPU-only index (see pyproject.toml).
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# 2. The embedding model, downloaded once at build time.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV DOCINT_EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# 3. The application itself.
COPY app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# At runtime the Hugging Face libraries must not contact the Hub: the model is
# already in the image, and nothing should leave the container.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Run as an unprivileged user; it owns only the data directory (Chroma).
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown appuser /app/data
USER appuser

EXPOSE 8000

# Loading the NER model takes a while, hence the start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One process: the models are loaded once and shared by its thread pool.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
