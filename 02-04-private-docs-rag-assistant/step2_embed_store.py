"""STEP 2 - Turn chunks into embeddings and store them in ChromaDB.      (Needs Ollama)

Notebook section covered: "Embedding and storing".

Run:   uv run python step2_embed_store.py
Needs: `ollama serve` running and `ollama pull nomic-embed-text` done.

What you will see
  1. One sentence becomes a list of numbers (an embedding).
  2. Similar meanings score close to 1.0 even with different words.
  3. The sample document is ingested into ChromaDB, saved in ./data/chroma.
  4. Running it again does NOT duplicate anything.
"""
import math
import sys

from rag import db, ingest, llm, store
from rag.config import BASE_DIR


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """1.0 = same direction (same meaning), 0 = unrelated. The maths behind "closeness"."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main() -> None:
    embeddings = store.get_embeddings()

    # ---- 1 + 2. What is an embedding? ----------------------------------------------------
    question = "Can I smoke in the car?"
    close = "Smoking is not permitted in company vehicles."   # same MEANING, few shared words
    far = "Employees receive a free eye test."                # different meaning
    q, c, f = embeddings.embed_documents([question, close, far])
    print(f"One sentence is now a list of {len(q)} numbers, starting {[round(x, 3) for x in q[:4]]} ...")
    print(f"similarity(question, same-meaning sentence) = {cosine_similarity(q, c):.3f}")
    print(f"similarity(question, different sentence)    = {cosine_similarity(q, f):.3f}")
    print("-> a search for the highest score finds meaning, not just matching words.\n")

    # ---- 3. Ingest the sample document ---------------------------------------------------
    # ingest_file = load -> split -> embed -> store (all of Step 1 and 2 in one call)
    sample = BASE_DIR / "samples" / "innovatech_company_policies.txt"
    result = ingest.ingest_file(sample)
    print(f"{result['filename']}: {result['status']} ({result['chunks']} chunks)")

    # ---- 4. Idempotency: the same file again -------------------------------------------------
    again = ingest.ingest_file(sample)
    print(f"{again['filename']}: {again['status']}  <- the file fingerprint matched, nothing was re-embedded")

    count = store.get_vectorstore()._collection.count()
    print(f"\nChromaDB now holds {count} chunk vectors. Registry (SQLite): {[d['filename'] for d in db.list_documents()]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
