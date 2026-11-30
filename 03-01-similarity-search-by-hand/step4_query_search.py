"""
STEP 4 - Real similarity SEARCH: ask a question, get the best-matching document.

Run (real model):   uv run python step4_query_search.py     (needs Ollama + nomic-embed-text)
Custom question:    uv run python step4_query_search.py --query "Which creatures live in webs?"
Run (no Ollama):     uv run python step4_query_search.py --offline

How a vector search engine works, in 4 steps:
    1. EMBED  every document once (done ahead of time, stored in a "vector database").
    2. EMBED  the user's query with the SAME model.
    3. SCORE  the query vector against every document vector.
    4. SORT   and return the best few.
Same model for both sides is essential: vectors from different models live on
different "maps" and cannot be compared.
"""

import argparse

from similarity import metrics
from similarity.data import DOCUMENTS, QUERY
from similarity.embedder import embed

parser = argparse.ArgumentParser()
parser.add_argument("--query", default=QUERY, help="the question to search with")
parser.add_argument("--offline", action="store_true", help="skip Ollama (word-count stand-in)")
args = parser.parse_args()

# 1. Embed documents. (In production you'd do this once and store the result.)
doc_vectors = embed(DOCUMENTS, offline=args.offline)

# 2. Embed the query. The model wants a LIST of texts, so wrap it in [ ].
query_vector = embed([args.query], offline=args.offline, kind="query")

print(f"\nQUERY: {args.query}\n")

# 3 + 4. Score and sort with each metric, to compare their rankings.
for metric in ("cosine", "dot", "l2"):
    print(f"--- ranked by {metric} ---")
    for rank, (doc_index, score) in enumerate(
        metrics.search(query_vector, doc_vectors, metric=metric, k=len(DOCUMENTS)), start=1
    ):
        print(f"  #{rank}  score={score:8.3f}  doc {doc_index}: {DOCUMENTS[doc_index]}")
    print()

best_index, best_score = metrics.search(query_vector, doc_vectors, "cosine", k=1)[0]
print(f"BEST MATCH (cosine {best_score:.3f}): {DOCUMENTS[best_index]}")

if args.offline:
    print("\nOFFLINE NOTE: the query shares NO words with any document, so every score is")
    print("(near) zero and the 'winner' is just a tie-break. Word counting cannot connect")
    print("'coding project' with 'developer'. A real embedding model can - run without --offline.")
elif args.query == QUERY:
    print("\nWe EXPECT doc 0 (the lead-developer sentence): the MEANING matches even though almost")
    print("no words are shared. Does your run agree? Try other queries and see where it breaks.")
