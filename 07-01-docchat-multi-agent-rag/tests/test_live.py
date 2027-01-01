"""Optional end-to-end test with your REAL models. Skipped if Ollama is not running.

    uv run pytest tests/test_live.py -v -s
"""
import ollama
import pytest

from docchat import config
from docchat.document_processor import process_files
from docchat.llm import OllamaEmbedder, get_llm
from docchat.retriever import HybridRetriever
from docchat.workflow import AgentWorkflow


def ollama_running() -> bool:
    try:
        ollama.Client(host=config.OLLAMA_HOST, timeout=2).list()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not ollama_running(), reason="Ollama is not running")
def test_real_question_about_the_sample_report():
    chunks = process_files([config.SAMPLES_DIR / "greenfield_environment_report.md"])
    result = AgentWorkflow(get_llm()).run(
        "What was the PUE of the Singapore 2nd facility in 2022?",
        HybridRetriever(chunks, OllamaEmbedder()),
    )
    print("\n" + " -> ".join(result["trace"]) + "\n" + result["draft"])
    assert "1.17" in result["draft"]
