"""Two tiny stand-ins so tests need no GPU, no model and no API key.

Analogy: flight simulators. Same cockpit (HTTP API), no real plane.
- Fake Ollama: /api/embed returns a "bag of words" vector, so similar wording lands close together.
- Fake Ollama chat: /api/chat answers with 3 numbered openers built from the first passages it sees,
  and records every request so tests can check what we actually sent.
"""
import json
import math
import re
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 256
STOPWORDS = set("a an and are at be by can do does for from get how i if in is it my of on or the to what when with".split())


def words(text: str) -> list[str]:
    return [w[:5] for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    for w in words(text):
        vec[zlib.crc32(w.encode()) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Handler(BaseHTTPRequestHandler):
    requests_seen: list[dict] = []

    def log_message(self, *args):
        pass

    def _send(self, status: int, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests_seen.append({"path": self.path, "headers": dict(self.headers), **body})
        if self.path == "/api/embed":                                   # Ollama
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self._send(200, {"model": body.get("model"), "embeddings": [embed(t) for t in texts]})
        if self.path == "/api/show":                                     # Ollama model info
            return self._send(200, {"model_info": {}, "capabilities": ["completion"]})
        if self.path == "/api/chat":                                     # Ollama chat
            prompt = body["messages"][-1]["content"]
            lines = re.findall(r"^\[(\d+)\] \(.*?\)\n(.+)$", prompt, flags=re.MULTILINE)[:3]
            reply = "\n".join(f"{i}. Ask about this: {text.split(':', 1)[-1].strip()[:60]} [{n}]" for i, (n, text) in enumerate(lines, 1))
            return self._send(200, {
                "model": body.get("model"), "created_at": "2026-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": reply or "The profile is too thin for a good opener."},
                "done": True, "done_reason": "stop",
                "prompt_eval_count": 10, "eval_count": 10,
            })
        self._send(404, {})


def start(port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
