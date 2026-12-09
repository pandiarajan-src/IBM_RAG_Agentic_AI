"""Shared test setup - FAKES so the tests run in seconds with NO Ollama and NO model download.

Analogy: crash-test dummies. We test that the car's mechanics work (the pipeline, the maths,
the web page) using stand-ins. Whether the REAL models are smart is checked separately by
the few tests marked `model`, which skip themselves if Ollama is not ready.

Run:   uv run pytest
"""

import io
import json
import zlib
from types import SimpleNamespace

import pytest
from PIL import Image

import nutrition_coach as coach

STOP_WORDS = {"search_document", "search_query"}  # the labels are not "meaning", ignore them


def fake_embed(texts):
    """Fake embedding: each WORD hashes to one of 128 slots (a 'bag of words').
    Same words -> similar vectors. It cannot understand synonyms, but it is predictable."""
    vectors = []
    for text in texts:
        vec = [0.0] * 128
        cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
        for word in cleaned.split():
            if word not in STOP_WORDS:
                vec[zlib.crc32(word.encode()) % 128] += 1.0
        vectors.append(vec)
    return vectors


class FakeOllama:
    """Pretends to be ollama.Client. You decide what 'the model' answers.

    `detection` = what the vision call returns (a dict that becomes JSON)
    `advice`    = what the text call returns
    `calls`     = a log of every chat() call, so tests can inspect what we SENT
    """

    def __init__(self, detection=None, advice="Eat more veg.", raw_detection=None):
        self.detection = detection if detection is not None else {"foods": []}
        self.raw_detection = raw_detection  # set to a string to simulate garbage output
        self.advice = advice
        self.calls = []

    def chat(self, model, messages, format=None, options=None):
        self.calls.append({"model": model, "messages": messages, "format": format, "options": options})
        if format is not None:  # a vision/JSON call
            content = self.raw_detection if self.raw_detection is not None else json.dumps(self.detection)
        else:  # a plain text advice call
            content = self.advice
        return SimpleNamespace(message=SimpleNamespace(content=content))


@pytest.fixture
def collection():
    """The real nutrition table, embedded with the fake embedder, in a fresh in-memory Chroma."""
    return coach.build_nutrition_collection(fake_embed)


@pytest.fixture
def png_bytes():
    """A tiny valid image (a green square) as PNG bytes - stands in for 'a photo'."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (30, 160, 80)).save(buffer, format="PNG")
    return buffer.getvalue()
