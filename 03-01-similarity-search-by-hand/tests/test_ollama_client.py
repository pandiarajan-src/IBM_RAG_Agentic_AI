"""
Tests for the Ollama client WITHOUT a real Ollama: we start a tiny fake server on a free
local port that speaks the same JSON as Ollama. Fast, offline, deterministic.
(Real Ollama behaviour is checked by YOU when you run Steps 3-5.)
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from similarity import embedder, ollama_client


class FakeOllama(BaseHTTPRequestHandler):
    """Pretends to be Ollama. `seen` records every request body so tests can inspect it."""

    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.seen.append((self.path, body))
        if body.get("model") == "missing-model":
            return self._reply(404, {"error": 'model "missing-model" not found, try pulling it first'})
        if self.path == "/api/embed":
            # one 768-number vector per input text: [len(text), 0, 0, ...]
            vectors = [[float(len(t))] + [0.0] * 767 for t in body["input"]]
            return self._reply(200, {"embeddings": vectors})
        if self.path == "/api/chat":
            return self._reply(200, {"message": {"role": "assistant", "content": "  fake answer \n"}})
        self._reply(404, {"error": "unknown path"})

    def _reply(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep test output quiet
        pass


@pytest.fixture
def fake_ollama(monkeypatch):
    FakeOllama.seen = []
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)  # port 0 = pick any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(ollama_client, "OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    yield FakeOllama
    server.shutdown()


def test_embed_texts_returns_one_vector_per_text(fake_ollama):
    vectors = ollama_client.embed_texts(["hi", "hello"])
    assert len(vectors) == 2 and len(vectors[0]) == 768


def test_embed_texts_sends_model_name_and_all_texts_in_one_request(fake_ollama):
    ollama_client.embed_texts(["a", "b", "c"])
    path, body = fake_ollama.seen[0]
    assert path == "/api/embed" and body["input"] == ["a", "b", "c"]
    assert body["model"] == ollama_client.EMBED_MODEL == "nomic-embed-text"


def test_embedder_adds_document_and_query_prefixes(fake_ollama):
    embedder.embed_real(["cat"], kind="document")
    embedder.embed_real(["cat"], kind="query")
    assert fake_ollama.seen[0][1]["input"] == ["search_document: cat"]
    assert fake_ollama.seen[1][1]["input"] == ["search_query: cat"]


def test_embedder_returns_float32_matrix(fake_ollama):
    result = embedder.embed(["one", "three"])
    assert result.shape == (2, 768) and result.dtype == np.float32


def test_chat_returns_trimmed_answer_and_uses_gemma_by_default(fake_ollama):
    assert ollama_client.chat("hello") == "fake answer"
    body = fake_ollama.seen[0][1]
    assert body["model"] == "gemma3:4b" and body["stream"] is False
    assert body["messages"][-1] == {"role": "user", "content": "hello"}


def test_missing_model_gives_pull_hint(fake_ollama):
    with pytest.raises(ollama_client.OllamaError, match="ollama pull missing-model"):
        ollama_client.embed_texts(["x"], model="missing-model")


def test_unreachable_server_gives_friendly_error(monkeypatch):
    monkeypatch.setattr(ollama_client, "OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens here
    with pytest.raises(ollama_client.OllamaError, match="Cannot reach Ollama"):
        ollama_client.embed_texts(["x"])


def test_embed_exits_cleanly_when_ollama_is_down(monkeypatch):
    monkeypatch.setattr(ollama_client, "OLLAMA_HOST", "http://127.0.0.1:9")
    with pytest.raises(SystemExit):
        embedder.embed(["x"])


def test_offline_embedding_is_deterministic_and_never_calls_ollama(monkeypatch):
    monkeypatch.setattr(ollama_client, "OLLAMA_HOST", "http://127.0.0.1:9")  # would fail if used
    a, b = embedder.embed(["bugs by the intern"], offline=True), embedder.embed(["bugs by the intern"], offline=True)
    assert np.array_equal(a, b) and a.shape == (1, 768)
