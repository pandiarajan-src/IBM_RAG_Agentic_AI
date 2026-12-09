"""
Shared test helpers. KEY IDEA: test AI code WITHOUT the AI.

Real Whisper and gemma3:4b are slow and give slightly different answers each
time - bad for tests. So we build stunt doubles:
  * fake_llm          - a "parrot" that answers based on which prompt it received
  * fake_transcriber  - returns a fixed sentence instead of listening
Analogy: crash-test dummies - same shape as a person, but predictable.
"""
import socket

import pytest
from langchain_core.runnables import RunnableLambda


class Recorder:
    """Remembers every prompt the fake LLM received."""

    def __init__(self):
        self.prompts: list[str] = []


@pytest.fixture
def fake_llm():
    rec = Recorder()

    def respond(prompt_value):
        text = prompt_value.to_string()
        rec.prompts.append(text)
        # Decide the answer from the job description inside the prompt.
        if "Translate the text" in text:
            return "TRADUCIDO"
        if "specializing in financial products" in text:
            return "ADJUSTED TRANSCRIPT:\nCLEANED.\nCHANGED WORDS:\nfour zero one k -> 401(k)"
        return "MINUTES"                    # the minutes chain

    llm = RunnableLambda(respond)
    llm.calls = rec                         # tests read  fake_llm.calls.prompts
    return llm


@pytest.fixture
def fake_transcriber():
    return lambda path: "good morning everyone sam will finish the migration by wednesday"


def ollama_running() -> bool:
    """True if something listens on Ollama's port (used to auto-skip real-model tests)."""
    try:
        with socket.create_connection(("localhost", 11434), timeout=0.5):
            return True
    except OSError:
        return False


needs_ollama = pytest.mark.skipif(not ollama_running(), reason="Ollama is not running")
