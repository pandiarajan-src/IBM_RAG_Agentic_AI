"""A tiny stand-in for the Ollama server so tests need no model, no GPU and no download.

Analogy: a flight simulator. Same cockpit (the HTTP API our code talks to), no real plane.
Also runnable by hand if you cannot download a model yet:

    uv run python tests/fake_ollama.py          # listens on http://127.0.0.1:11435
    export OLLAMA_HOST=http://127.0.0.1:11435   # then run any step script

How the simulator "thinks" (crudely - it is NOT a real model):
  * /api/embed  -> a bag-of-words vector. Texts that share words land close together.
  * /api/chat   -> looks at the system prompt to guess which job it is being given:
        "standalone question"      -> returns the previous question + the follow-up (resolves "it")
        "summarise one excerpt"    -> returns the first sentence of the excerpt as a bullet
        "combine partial summaries"-> returns "Overview." + the first bullet of each partial
        otherwise (a question)     -> returns the context sentence that best matches the question.
          GROUNDED prompt (contains "Use ONLY") and nothing matches -> "I don't know ..."
          NAIVE prompt and nothing matches -> a confident invention (that is the lesson of Step 4!)
Good enough to exercise every code path; nowhere near as smart as a real LLM.
"""
import json
import math
import re
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 256
MODELS = ["gemma3:4b", "qwen2.5:7b", "nomic-embed-text:latest"]
STOPWORDS = set("a an and are at be by can do does for from get how i if in is it my of on or the to what when with where".split())


def words(text: str) -> list[str]:
    """Lower-case, drop filler words, keep the first 4 letters (so smoke ~ smoking ~ smokes)."""
    return [w[:4] for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    for w in words(text):
        vec[zlib.crc32(w.encode()) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def first_sentence(text: str) -> str:
    text = " ".join(text.split())
    return re.split(r"(?<!\d\.)(?<=[.!?])\s+", text)[0] if text else ""  # do not cut after "3."


def answer_from_context(prompt: str, grounded: bool) -> str:
    context, _, question = prompt.rpartition("Question:")
    wanted = set(words(question))
    passages = re.split(r"^\[\d+\] \(.*\)$", context, flags=re.MULTILINE)  # drop "[1] (file, chunk 3)" headers
    sentences = [s for p in passages for s in re.split(r"(?<=[.!?])\s+", p.replace("\n", " ").strip())]
    matched, sentence = max(((len(wanted & set(words(s))), s.strip()) for s in sentences), default=(0, ""))
    # Answer only when the best sentence covers at least 3/4 of the question's content words -
    # otherwise a grounded model should admit it does not know (and a naive one bluffs).
    if wanted and matched / len(wanted) >= 0.75:
        return sentence
    return "I don't know - the loaded documents do not say." if grounded else "Yes, that is generally fine."


def condense(prompt: str) -> str:
    history, _, rest = prompt.partition("Follow-up question:")
    follow_up = rest.split("Standalone question:")[0].strip()
    human_lines = [l[len("Human: "):] for l in history.splitlines() if l.startswith("Human: ")]
    return f"{human_lines[-1]} {follow_up}" if human_lines else follow_up


def reply_for(messages: list[dict]) -> str:
    system, human = messages[0]["content"], messages[-1]["content"]
    if "standalone question" in system:
        return condense(human)
    if "summarise one excerpt" in system:
        return "- " + first_sentence(human.split("Excerpt:", 1)[-1])
    if "combine partial summaries" in system:
        blocks = [b.strip() for b in human.split("Partial summaries:", 1)[-1].split("\n\n") if b.strip()]
        return "Overview.\n" + "\n".join(b.splitlines()[0] for b in blocks)
    return answer_from_context(human, grounded="Use ONLY" in system)


class Handler(BaseHTTPRequestHandler):
    requests_seen: list[dict] = []  # tests inspect this to see exactly what the app sent

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, status: int, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, {"models": [{"model": m, "name": m} for m in MODELS]})
        else:
            self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests_seen.append({"path": self.path, **body})
        model = body.get("model", "")
        if model == "missing-model":
            return self._send(404, {"error": "model 'missing-model' not found"})
        if self.path == "/api/embed":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self._send(200, {"model": model, "embeddings": [embed(t) for t in texts]})
        if self.path == "/api/chat":
            pieces = re.findall(r"\S+\s*", reply_for(body["messages"]))
            lines = [{"model": model, "message": {"role": "assistant", "content": p}, "done": False} for p in pieces]
            lines.append({"model": model, "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"})
            return self._send(200, "".join(json.dumps(l) + "\n" for l in lines).encode(), "application/x-ndjson")
        self._send(404, {})


def start(port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    start(11435)
    print("Fake Ollama on http://127.0.0.1:11435  (Ctrl+C to stop)")
    threading.Event().wait()
