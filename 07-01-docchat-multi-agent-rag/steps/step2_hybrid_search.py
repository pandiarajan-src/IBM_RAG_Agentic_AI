"""STEP 2: Keyword search vs. vector search vs. hybrid.

    uv run python steps/step2_hybrid_search.py
    uv run python steps/step2_hybrid_search.py "how thirsty are the server halls?"

Needs Ollama running with nomic-embed-text. Try a question that uses none of the
document's words and watch which search still finds the right passage.
"""
import sys

import _bootstrap  # noqa: F401

from docchat import config
from docchat.document_processor import process_files
from docchat.llm import OllamaEmbedder
from docchat.retriever import HybridRetriever

question = sys.argv[1] if len(sys.argv) > 1 else "PUE of the Singapore second facility"
chunks = process_files([config.SAMPLES_DIR / "greenfield_environment_report.md"])
retriever = HybridRetriever(chunks, OllamaEmbedder())


def show(title, positions):
    print(f"\n=== {title} ===")
    if not positions:
        print("  (no matches)")
    for rank, i in enumerate(positions, start=1):
        heading = chunks[i].text.splitlines()[0]
        print(f"  {rank}. {heading}")


print(f"Question: {question}  ({len(chunks)} chunks indexed)")
show("Keyword search (BM25)", retriever.keyword_search(question, 3))
show("Vector search (meaning)", retriever.vector_search(question, 3))
show("Hybrid (merged)", [chunks.index(c) for c in retriever.retrieve(question, 3)])
