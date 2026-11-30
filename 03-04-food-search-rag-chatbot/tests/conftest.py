"""Shared test setup.

Two kinds of tests live in this lab:

* PLUMBING tests (fast, offline): use a tiny FAKE embedding function and a FAKE LLM,
  so we can check ids, counts, filters, CRUD and prompt building without Ollama.
  Analogy: testing a postal sorting machine with dummy parcels.

* MEANING tests (marked `model`): use the REAL nomic-embed-text model in your local
  Ollama, to check that "something sweet" really finds desserts. They are skipped
  automatically when Ollama or the model is not available.
  Analogy: testing the same machine with real parcels.

Run:   uv run pytest
"""

import zlib

import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

import food_core as core


class FakeEmbedding(EmbeddingFunction):
    """Deterministic fake: each WORD hashes to one of 64 slots (a "bag of words").

    Same words -> similar vectors. It does not understand meaning, but it is
    predictable, which is exactly what a plumbing test needs.
    """

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * 64
            cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
            for word in cleaned.split():
                vec[zlib.crc32(word.encode()) % 64] += 1.0
            vectors.append(vec)
        return vectors

    # Chroma 1.x asks every embedding function to describe itself, so it can save and
    # rebuild it. Without these methods it silently falls back to its default model.
    @staticmethod
    def name() -> str:
        return "fake-bag-of-words"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FakeEmbedding()

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]


@pytest.fixture
def foods():
    """The 20 sample foods shipped with the lab."""
    return core.load_foods(core.SAMPLE_DATA_FILE)


@pytest.fixture
def collection(foods):
    """A fresh in-memory collection per test, using the fake embedder."""
    client = chromadb.EphemeralClient()
    # EphemeralClient shares state inside one process, so start from a clean slate.
    try:
        client.delete_collection(core.COLLECTION_NAME)
    except Exception:
        pass
    return core.build_collection(foods, client=client, ef=FakeEmbedding())


@pytest.fixture
def real_collection(foods):
    """Collection with the REAL embedding model; skips the test if Ollama is not ready."""
    if not core.model_available(core.EMBED_MODEL):
        pytest.skip("Ollama or nomic-embed-text not available")
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection(core.COLLECTION_NAME)
    except Exception:
        pass
    return core.build_collection(foods, client=client)
