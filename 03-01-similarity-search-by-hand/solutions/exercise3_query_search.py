"""SOLUTION to Exercise 3 - run with: uv run python solutions/exercise3_query_search.py --real"""

import pathlib
import sys

# Lets `from similarity...` work when you run this file from the exercises/ (or solutions/) folder:
# we add the lab's top folder to Python's import search path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse

import numpy as np

from similarity.metrics import normalize


def best_document(query_vector, doc_matrix):
    unit_query = normalize(query_vector)   # 1. length-1 query            shape (1, d)
    unit_docs = normalize(doc_matrix)      # 2. length-1 documents        shape (n, d)
    scores = unit_docs @ unit_query.T      # 3. cosine per doc            shape (n, 1)
    return int(np.argmax(scores))          # 4+5. position of the biggest score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    docs = np.array([[1.0, 0.1], [0.1, 1.0], [-1.0, 0.0]])
    print("tiny test -> best doc index:", best_document(np.array([[0.2, 50.0]]), docs))

    if args.real:
        from similarity.data import DOCUMENTS, QUERY
        from similarity.embedder import embed

        idx = best_document(embed([QUERY], offline=args.offline, kind="query"), embed(DOCUMENTS, offline=args.offline))
        print(f"\nQUERY: {QUERY}\nBEST : {DOCUMENTS[idx]}")
