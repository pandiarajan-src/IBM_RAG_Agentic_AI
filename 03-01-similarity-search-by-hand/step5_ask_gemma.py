"""
STEP 5 - Retrieve, then let a local chat model (gemma3:4b) answer. This is "RAG".

Run:                 uv run python step5_ask_gemma.py
Your own question:   uv run python step5_ask_gemma.py --query "Which sentence is about spiders?"
See prompt only:     uv run python step5_ask_gemma.py --prompt-only      (no chat model call)

RAG = Retrieval-Augmented Generation. Analogy: an OPEN-BOOK EXAM.
    * Similarity search (Steps 1-4) = finding the right page of the textbook.
    * The chat model (gemma3:4b)    = the student who reads that page and writes the answer.
A student who gets the wrong page writes a confident wrong answer - so the quality of
your SIMILARITY SEARCH (the topic of this lab) caps the quality of the final answer.

Needs Ollama running with:  ollama pull nomic-embed-text   and   ollama pull gemma3:4b
"""

import argparse

from similarity import metrics, ollama_client
from similarity.data import DOCUMENTS, QUERY
from similarity.embedder import embed

parser = argparse.ArgumentParser()
parser.add_argument("--query", default=QUERY, help="the question to ask")
parser.add_argument("--top-k", type=int, default=2, help="how many documents to hand to the model")
parser.add_argument("--prompt-only", action="store_true", help="print the prompt, don't call gemma")
parser.add_argument("--offline", action="store_true", help="use word-count vectors for retrieval")
args = parser.parse_args()

# ---- 1. RETRIEVE: same search as Step 4 --------------------------------------------
doc_vectors = embed(DOCUMENTS, offline=args.offline, kind="document")
query_vector = embed([args.query], offline=args.offline, kind="query")
hits = metrics.search(query_vector, doc_vectors, metric="cosine", k=args.top_k)

print(f"\nQUESTION: {args.query}\n")
print("RETRIEVED (cosine similarity):")
for doc_index, score in hits:
    print(f"  score={score:6.3f}  doc {doc_index}: {DOCUMENTS[doc_index]}")

# ---- 2. AUGMENT: paste the retrieved text into the prompt ---------------------------
context = "\n".join(f"- {DOCUMENTS[i]}" for i, _ in hits)
prompt = (
    "Answer the question using ONLY the context below.\n"
    "If the context does not contain the answer, reply exactly: I don't know.\n\n"
    f"Context:\n{context}\n\n"
    f"Question: {args.query}\n"
    "Answer in one or two sentences."
)
print("\n--- PROMPT SENT TO THE MODEL " + "-" * 40)
print(prompt)
print("-" * 70)

if args.prompt_only:
    raise SystemExit(0)

# ---- 3. GENERATE: gemma3:4b writes the answer ----------------------------------------
print(f"\nAsking {ollama_client.CHAT_MODEL} (a small model on CPU can take a while)...")
try:
    answer = ollama_client.chat(prompt)
except ollama_client.OllamaError as err:
    raise SystemExit(f"\nERROR: {err}") from err
print(f"\nANSWER: {answer}")

print("""
THINGS TO TRY
 1. Ask something NOT in the documents ("What is the capital of France?"). A well-behaved
    answer is "I don't know" - the instruction in the prompt is what makes that happen.
 2. Set --top-k 4: the model now also sees the irrelevant insect sentences. Does the answer change?
 3. Run with --offline for retrieval: the wrong sentences get retrieved, so the answer is wrong
    or "I don't know". Good generation cannot rescue bad retrieval.
""")
