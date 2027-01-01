"""Shared test helpers: FAKE models.

Real models are slow and never answer exactly the same way, so unit tests replace
them with fakes. We are testing OUR code (chunking, search, routing), not the AI.
"""
import json

import pytest

from docchat import config
from docchat.retriever import tokenize

GOOD_REPORT = json.dumps({"supported": True, "unsupported_claims": [], "contradictions": [], "relevant": True})
BAD_REPORT = json.dumps({"supported": False, "unsupported_claims": ["PUE was 1.02"],
                         "contradictions": [], "relevant": True})


class FakeLLM:
    """Returns the replies you give it, in order, and remembers every prompt."""
    name = "fake model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, prompt, schema=None):
        self.prompts.append(prompt)
        return self.replies.pop(0)


class FakeEmbedder:
    """A toy embedding: count words into 64 buckets. Deterministic and offline."""
    model = "fake-embed"

    def _vector(self, text):
        vector = [0.001] * 64
        for word in tokenize(text):
            vector[sum(word.encode()) % 64] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(autouse=True)
def temp_folders(tmp_path, monkeypatch):
    """Every test gets its own empty cache and database."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
