"""
embedder.py - turn text into vectors ("embeddings").

Two options:

  1. REAL model (default): `nomic-embed-text`, running in your local Ollama.
     It was trained so texts with a SIMILAR MEANING land close together.
     Output: 768 numbers per text.
     One-time setup:  ollama pull nomic-embed-text

  2. OFFLINE stand-in (--offline): counts words into 768 buckets. It knows NOTHING
     about meaning - only shared words. Use it to run the code without Ollama,
     and to SEE why real embeddings are better.

ANALOGY: an embedding model is a translator from "words" to "map coordinates".
Similar meanings get nearby coordinates; similarity search is then just measuring
distances on that map.

NOTE ON PREFIXES: nomic-embed-text was trained with a short label in front of each
text: "search_document: ..." for things you store and "search_query: ..." for the
question you ask. It tells the model which role the text plays. We add them for you.
"""

import hashlib
import re

import numpy as np

from similarity import ollama_client

DIMENSIONS = 768  # the size of nomic-embed-text vectors (used by the offline stand-in too)

# What to write in front of the text, depending on its role (see NOTE above).
PREFIXES = {"document": "search_document: ", "query": "search_query: "}


def embed_real(texts, kind="document"):
    """Embed with nomic-embed-text through Ollama. kind = 'document' or 'query'."""
    prefix = PREFIXES[kind]
    vectors = ollama_client.embed_texts([prefix + text for text in texts])
    return np.array(vectors, dtype=np.float32)  # shape: (number_of_texts, 768)


def embed_offline(texts):
    """
    Cheap 'bag of words' stand-in: each word is hashed to one of 768 buckets and
    that bucket's counter goes up. Texts that share words get similar vectors.
    """
    vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z']+", text.lower()):
            # hashlib (not Python's hash()) gives the SAME bucket on every run
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vectors[row, bucket] += 1.0
    return vectors


def embed(texts, offline=False, kind="document"):
    """
    Main entry point used by the steps. Returns an array (len(texts), 768).

    kind: 'document' for text you store/search IN, 'query' for the question.
    """
    if offline:
        print("[OFFLINE mode: word-count vectors, NOT real semantic embeddings]")
        return embed_offline(texts)
    try:
        return embed_real(texts, kind)
    except ollama_client.OllamaError as err:
        raise SystemExit(f"\nERROR: {err}") from err
