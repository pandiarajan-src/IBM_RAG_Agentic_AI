# Optional: run the web app in a container. Ollama stays on your Mac, because
# containers on macOS cannot use the Apple GPU.
FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# System libraries Docling's image handling needs (this is Linux INSIDE the
# container, so apt is correct here).
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
# --torch-backend=cpu avoids downloading gigabytes of GPU libraries.
RUN uv pip install --system --torch-backend=cpu -r pyproject.toml

COPY . .
ENV APP_HOST=0.0.0.0
EXPOSE 7860
CMD ["python", "app.py"]
