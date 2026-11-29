# Two-stage build: stage 1 compiles the React app; stage 2 is the small Python image that
# serves BOTH the API and the compiled UI. Only stage 2 ships - Node never reaches production.
# Analogy: a restaurant kitchen. The messy prep (Node, npm) stays in the kitchen; only the finished dish goes out.

# ---------- Stage 1: build the React UI ----------
FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci                         # exact versions from the lock file
COPY frontend/ ./
RUN npm run build                  # -> /ui/dist

# ---------- Stage 2: the Python app ----------
FROM python:3.13-slim
# uv is copied from its official image (pinned version -> reproducible builds)
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# Install dependencies FIRST. Docker caches each step: as long as pyproject.toml and uv.lock
# are unchanged, rebuilding after a code edit skips this slow step.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY rag ./rag
COPY main.py ./
COPY samples ./samples
COPY --from=ui /ui/dist ./static   # main.py serves this folder at "/"

# Never run as root inside a container: a bug in the app should not own the machine.
RUN useradd --create-home app && mkdir -p /app/data && chown -R app:app /app/data
USER app

ENV PATH="/app/.venv/bin:$PATH" RAG_DATA_DIR=/app/data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/documents')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
