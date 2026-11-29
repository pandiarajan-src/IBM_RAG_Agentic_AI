"""STEP 6 - Summarise a whole document with map-reduce.      (Needs Ollama)

Notebook section covered: "Can you summarize the document for me?" - the question that
the first model could not answer. Step 3 showed WHY plain RAG fails; this fixes it.

Run:   uv run python step6_summarize.py
       uv run python step6_summarize.py --model qwen2.5:7b      (compare models, Exercise 3)

Analogy: nine interns each summarise one chapter (MAP); a manager merges the nine notes
into one briefing (REDUCE). Slower than one call, but nothing is skipped.
"""
import argparse
import sys
import time

from rag import chains, config, db, ingest, llm

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=None, help="chat model to use (default: OLLAMA_MODEL)")
args = parser.parse_args()

TOPICS = ["conduct", "recruit", "internet", "mobile", "smoking", "drug", "safety", "discriminat", "terminat"]


def coverage(text: str) -> str:
    """Crude check: how many of the nine policies does the text mention? (keyword match only)"""
    hit = [t for t in TOPICS if t in text.lower()]
    return f"{len(hit)}/{len(TOPICS)} policies mentioned"


def main() -> None:
    ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")
    document = db.list_documents()[0]
    print(f"Document: {document['filename']} ({document['chunks']} chunks), model: {args.model or config.chat_model()}\n")

    # Plain RAG (top-k only) for comparison
    plain = chains.answer_question("Summarize the whole document.", model=args.model)["answer"]
    print(f"PLAIN RAG ({coverage(plain)}):\n{plain}\n")

    # Map-reduce
    started = time.perf_counter()
    result = chains.summarize_document(document["id"], model=args.model)
    seconds = time.perf_counter() - started
    print(f"MAP-REDUCE ({coverage(result['summary'])}, {result['chunks_used']} chunks read, {seconds:.0f}s):")
    print(result["summary"])
    print("\nTrade-off: map-reduce makes one LLM call per chunk plus the merge calls - it costs more time and tokens.")
    print("Read summarize_document() in rag/chains.py to see the loop that keeps merging until the notes fit.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
