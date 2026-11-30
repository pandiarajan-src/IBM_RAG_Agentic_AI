# Lab 05 container: runs the test-suite (fast, no Ollama needed) by default.
# Build:  docker build -t lab05-similarity .
# Tests:  docker run --rm lab05-similarity
# Step 1: docker run --rm lab05-similarity uv run python step1_toy_vectors.py
FROM python:3.13-slim

# uv = fast Python package manager (we use it instead of pip throughout this course)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md ./
# Only numpy + test tools: Ollama is NOT inside this container. To use the real steps from
# Docker, point at the Ollama on your machine:
#   docker run --rm -e OLLAMA_HOST=http://host.docker.internal:11434 lab05-similarity \
#       uv run python step3_embed_documents.py
RUN uv sync --no-install-project

COPY . .
CMD ["uv", "run", "pytest", "-v"]
