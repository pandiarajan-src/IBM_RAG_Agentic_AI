"""
Shared test helpers. The big idea: we test the PLUMBING without any real AI.

  KeywordEmbeddings : a fake "librarian". Texts sharing words get similar vectors, so
                      FAISS search still returns sensible chunks - instantly, offline.
  fake_llm          : a fake "writer". It answers "FAKE ANSWER" and records every
                      prompt it was given, so tests can check what the LLM would SEE.

Analogy: crash-test dummies. We check the car's structure without a real passenger.
"""
import re
import zlib

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import ytbot


class KeywordEmbeddings(Embeddings):
    """Hash every word (4+ letters) into one of 256 slots; count; normalize."""

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(256, dtype="float32")
        for word in re.findall(r"[a-z]+", text.lower()):
            if len(word) > 3:
                vec[zlib.crc32(word.encode()) % 256] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def embeddings():
    return KeywordEmbeddings()


@pytest.fixture
def llm_prompts():
    """List that collects every prompt text sent to the fake LLM."""
    return []


@pytest.fixture
def fake_llm(llm_prompts):
    def respond(prompt_value):
        llm_prompts.append(prompt_value.to_string())
        return AIMessage(content="FAKE ANSWER")

    return RunnableLambda(respond)


@pytest.fixture
def sample():
    return ytbot.load_sample_transcript()


@pytest.fixture
def bot(fake_llm, embeddings):
    return ytbot.YouTubeBot(llm=fake_llm, embeddings=embeddings)


def pytest_collection_modifyitems(config, items):
    """Tests marked @pytest.mark.model need real Ollama; skip them when it is not ready."""
    problems = ytbot.check_ollama()
    if problems:
        skip = pytest.mark.skip(reason="needs Ollama: " + problems[0])
        for item in items:
            if "model" in item.keywords:
                item.add_marker(skip)
