"""
STEP 3 - Compare our 4 sentences using real embeddings and all three metrics.

Run (real model):   uv run python step3_embed_documents.py     (needs Ollama + nomic-embed-text)
Run (no Ollama):     uv run python step3_embed_documents.py --offline

Question we are answering: do the metrics group the two SOFTWARE-bug sentences
together, and the two INSECT-bug sentences together - even though all four
sentences start with the same word "Bugs"?
"""

import argparse

import numpy as np

from similarity import metrics
from similarity.data import DOCUMENTS
from similarity.embedder import embed

parser = argparse.ArgumentParser()
parser.add_argument("--offline", action="store_true", help="skip Ollama (word-count stand-in)")
args = parser.parse_args()

np.set_printoptions(precision=3, suppress=True, linewidth=120)

# ---------------------------------------------------------------- 1. Embed
embeddings = embed(DOCUMENTS, offline=args.offline)
print(f"Embeddings shape: {embeddings.shape}  -> {embeddings.shape[0]} documents, "
      f"{embeddings.shape[1]} numbers each\n")
for i, text in enumerate(DOCUMENTS):
    print(f"  doc {i}: {text}")
print()

# ------------------------------------------------------- 2. Three score tables
# Each table[i][j] compares document i with document j.
tables = {
    "L2 distance      (SMALLER = more similar)": metrics.l2_matrix(embeddings, embeddings),
    "Dot product      (BIGGER  = more similar)": metrics.dot_matrix(embeddings, embeddings),
    "Cosine similarity(BIGGER  = more similar)": metrics.cosine_matrix(embeddings, embeddings),
}
for title, table in tables.items():
    print(title)
    print(table, "\n")

# ----------------------------------------------- 3. Who is each document's twin?
print("NEAREST NEIGHBOUR of each document (ignoring itself)")
print("Expected if the metric works: 0<->1 (software) and 2<->3 (insects)\n")
for name, (score_fn, bigger_is_better) in metrics.METRICS.items():
    table = score_fn(embeddings, embeddings).astype(float)
    # A document is always its own best match. Disqualify it by giving it the
    # WORST possible score so argmax/argmin cannot pick it.
    np.fill_diagonal(table, -np.inf if bigger_is_better else np.inf)
    pick = np.argmax if bigger_is_better else np.argmin
    twins = [int(pick(row)) for row in table]
    # The metric "works" if doc 0's twin is doc 1 AND doc 2's twin is doc 3.
    verdict = "PASS" if (twins[0] == 1 and twins[2] == 3) else "FAIL"
    print(f"  {name:7s} -> twins {twins}   doc0->{twins[0]}, doc2->{twins[2]}   [{verdict}]")

# --------------------------------------------------------- 4. Magnitude check
print("\nLENGTH OF EACH EMBEDDING (does 'size' vary between sentences?)")
print(" ", metrics.norms(embeddings))
print("  If these differ, dot product and L2 are influenced by length; cosine is not.")
if args.offline:
    print("\nNOTE: --offline only counts shared words, so FAIL results above are EXPECTED.")
    print("That is exactly why we need real embeddings: they capture meaning, not just words.")
