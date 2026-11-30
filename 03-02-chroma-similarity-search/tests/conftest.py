"""Shared test setup.

Two kinds of tests live in this lab:

* PLUMBING tests (fast, offline): use a tiny FAKE embedding function, so we can
  check ids, counts and result shapes without downloading any model.
  Analogy: testing a postal sorting machine with dummy parcels.

* MEANING tests (marked `model`): use the REAL embedding model, so we can check
  that 'apple' really lands near apples. They are skipped automatically if the
  model cannot be loaded (e.g. Ollama not running or `nomic-embed-text` not pulled).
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
    """Deterministic fake: each word hashes to one of 32 slots (bag of words).

    Same words -> similar vectors. Not smart, but predictable - ideal for tests.
    """

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * 32
            for word in text.lower().replace("-", " ").split():
                vec[zlib.crc32(word.encode()) % 32] += 1.0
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


@pytest.fixture()
def fake_collection(lab):
    """A fresh collection built with the fake embedder (fast, offline)."""
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection(lab.COLLECTION_NAME)
    except Exception:
        pass
    return lab.build_collection(client=client, ef=FakeEmbedding())


@pytest.fixture(scope="session")
def real_collection(lab):
    """A collection built with the REAL model; skips if it cannot load."""
    try:
        client = chromadb.EphemeralClient()
        try:
            client.delete_collection(lab.COLLECTION_NAME)
        except Exception:
            pass
        return lab.build_collection(client=client)
    except Exception as error:  # model download blocked / offline
        pytest.skip(f"real embedding model unavailable (is Ollama running? did you `ollama pull nomic-embed-text`?): {error}")
