"""Shared test setup.

Two kinds of tests live in this lab:

* PLUMBING tests (fast, offline): use a tiny FAKE embedding function, so we can
  check ids, counts, filters and result shapes without downloading any model.
  Analogy: testing a postal sorting machine with dummy parcels.

* MEANING tests (marked `ollama`): use the REAL nomic-embed-text model through your
  local Ollama, so we can check that "Kubernetes and Docker" really lands on the
  DevOps engineer. They are skipped automatically if Ollama is not running or the
  model is not installed.
  Analogy: testing the same machine with real parcels.

Test the solution (default) or your own work:
    uv run pytest                      # tests solution.py
    LAB_MODULE=starter uv run pytest   # tests YOUR starter.py
"""

import importlib
import os
import zlib

import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings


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
            cleaned = text.lower().replace(".", " ").replace(",", " ").replace(":", " ")
            for word in cleaned.split():
                vec[zlib.crc32(word.encode()) % 64] += 1.0
            vectors.append(vec)
        return vectors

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


@pytest.fixture(scope="session")
def lab():
    """The module under test (solution by default, or starter via LAB_MODULE)."""
    return importlib.import_module(os.environ.get("LAB_MODULE", "solution"))


def _fresh_collection(lab, **kwargs):
    client = chromadb.EphemeralClient()
    try:  # the in-memory client can be shared between tests, so start clean
        client.delete_collection(lab.COLLECTION_NAME)
    except Exception:
        pass
    return lab.build_collection(client=client, **kwargs)


@pytest.fixture()
def fake_collection(lab):
    """A fresh collection built with the fake embedder (fast, offline)."""
    return _fresh_collection(lab, ef=FakeEmbedding())


@pytest.fixture(scope="session")
def real_collection(lab):
    """A collection built with the REAL nomic-embed-text; skips if Ollama is not ready."""
    try:
        return _fresh_collection(lab)
    except Exception as error:  # Ollama stopped / model not pulled
        pytest.skip(f"Ollama embedding model unavailable: {error}")
