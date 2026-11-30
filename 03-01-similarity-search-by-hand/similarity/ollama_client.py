"""
ollama_client.py - a tiny HTTP client for your LOCAL Ollama server.

Ollama is a program on your computer that runs AI models and exposes them over a
web API at http://localhost:11434. We talk to it with plain HTTP using only Python's
standard library, so there is nothing extra to install and you can SEE what is
sent over the wire.

ANALOGY: Ollama is a restaurant kitchen; this file is the waiter. We hand over an
order (JSON), the kitchen cooks (runs the model), the waiter brings back the dish
(JSON). We don't need to know how the oven works.

Two things we ask the kitchen for:
    /api/embed  -> turn text into a vector      (model: nomic-embed-text)
    /api/chat   -> have a chat model write text (model: gemma3:4b)
"""

import json
import os
import urllib.error
import urllib.request

# Settings can be changed with environment variables, e.g.  OLLAMA_HOST=http://other-pc:11434
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gemma3:4b")


class OllamaError(RuntimeError):
    """Raised with a beginner-friendly message when Ollama can't do what we asked."""


def _post(path, payload, timeout=120):
    """Send a JSON POST request to Ollama and return the decoded JSON answer."""
    request = urllib.request.Request(
        OLLAMA_HOST + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        # The server answered, but with an error (e.g. 404 = model not downloaded).
        detail = err.read().decode("utf-8", errors="replace")
        if err.code == 404:
            raise OllamaError(
                f"Ollama says the model is missing: {detail}\n"
                f"  Fix: run  ollama pull {payload.get('model')}   then try again."
            ) from err
        raise OllamaError(f"Ollama returned HTTP {err.code}: {detail}") from err
    except urllib.error.URLError as err:
        # We could not reach the server at all.
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_HOST} ({err.reason}).\n"
            "  Fix: start it (open the Ollama app, or run `ollama serve`), "
            "or run this step with --offline."
        ) from err


def embed_texts(texts, model=None):
    """
    Turn a list of texts into a list of vectors (a list of lists of floats).

    Ollama's /api/embed accepts MANY texts in one request - faster than one by one.
    """
    answer = _post("/api/embed", {"model": model or EMBED_MODEL, "input": list(texts)})
    vectors = answer.get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise OllamaError(f"Unexpected reply from /api/embed: {str(answer)[:200]}")
    return vectors


def chat(prompt, model=None, system=None):
    """
    Ask a chat model (default gemma3:4b) a question and return its answer as a string.

    stream=False -> wait for the whole answer instead of getting it word by word.
    temperature 0 -> least random, so the same prompt gives (nearly) the same answer.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    answer = _post(
        "/api/chat",
        {
            "model": model or CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=300,  # a 4B model on a laptop CPU can be slow
    )
    try:
        return answer["message"]["content"].strip()
    except (KeyError, TypeError) as err:
        raise OllamaError(f"Unexpected reply from /api/chat: {str(answer)[:200]}") from err
