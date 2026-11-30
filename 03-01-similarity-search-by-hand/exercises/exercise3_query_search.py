"""
EXERCISE 3 - Build a mini search engine.

Run (tiny self-check, no model):  uv run python exercises/exercise3_query_search.py
Run on the real sentences:        uv run python exercises/exercise3_query_search.py --real
                         (add --offline to --real to skip Ollama)
Solution: solutions/exercise3_query_search.py

YOUR TASK: given a query vector and a table of document vectors, return the
INDEX of the most similar document using COSINE similarity.

Recipe (the same 5 steps as a real vector database):
   1. normalise the query vector
   2. normalise the document vectors
   3. dot product of query with every document  -> one cosine score per document
   4. find the position of the highest score
   5. return that position
"""

import pathlib
import sys

# Lets `from similarity...` work when you run this file from the exercises/ (or solutions/) folder:
# we add the lab's top folder to Python's import search path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse

import numpy as np

from similarity.metrics import normalize


def best_document(query_vector, doc_matrix):
    # TODO: follow the recipe above and return an int.
    # HINT: normalize(...) accepts a matrix; a (1 x d) query works too.
    # HINT: scores = normalize(doc_matrix) @ normalize(query_vector).T   -> shape (n_docs, 1)
    # HINT: np.argmax(scores) gives the position of the biggest number.
    raise NotImplementedError("replace this line with your answer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="also test on the 4 real sentences")
    parser.add_argument("--offline", action="store_true", help="with --real: skip Ollama")
    args = parser.parse_args()

    # ---- Tiny self-check with hand-made 2-D vectors (answer known in advance) ----
    docs = np.array([[1.0, 0.1],    # doc 0: points right
                     [0.1, 1.0],    # doc 1: points up
                     [-1.0, 0.0]])  # doc 2: points left
    # The query points almost straight up, so doc 1 (also pointing up) must win.
    query = np.array([[0.2, 50.0]])
    answer = best_document(query, docs)
    print("tiny test -> best doc index:", answer)
    assert answer == 1, "the query points up, so doc 1 (also pointing up) must win"
    print("PASSED tiny test")

    # ---- Optional: the real thing ----
    if args.real:
        from similarity.data import DOCUMENTS, QUERY
        from similarity.embedder import embed

        doc_vectors = embed(DOCUMENTS, offline=args.offline)
        query_vector = embed([QUERY], offline=args.offline, kind="query")
        idx = best_document(query_vector, doc_vectors)
        print(f"\nQUERY: {QUERY}\nBEST : {DOCUMENTS[idx]}")
