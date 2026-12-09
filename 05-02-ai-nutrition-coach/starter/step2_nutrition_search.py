"""STARTER for step 2 - fill in the two TODO blanks, then run:
        uv run python starter/step2_nutrition_search.py
Stuck? Peek at ../step2_nutrition_search.py (the finished version).

Reminder of the idea:  text -> embedding (768 numbers) -> ChromaDB finds the closest stored row.
"""

import csv
from pathlib import Path

import chromadb
import ollama

CSV_PATH = Path(__file__).parent.parent / "data" / "nutrition_db.csv"
EMBED_MODEL = "nomic-embed-text"


def embed(texts):
    """texts (list of str) -> vectors (list of list of float). One vector per text."""
    return ollama.embed(model=EMBED_MODEL, input=texts).embeddings


with open(CSV_PATH, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
print(f"Loaded {len(rows)} foods")

documents = [f"{row['name']}: {row['description']}" for row in rows]

client = chromadb.EphemeralClient()
collection = client.create_collection(name="nutrition", configuration={"hnsw": {"space": "cosine"}})

# ---- TODO 1 ---------------------------------------------------------------
# Store the foods. Call collection.add(...) with FOUR named arguments:
#   ids        = ["0", "1", "2", ...]  (one text id per row; hint: str(i) for i in range(len(rows)))
#   embeddings = embed(["search_document: " + doc for doc in documents])
#   documents  = documents
#   metadatas  = rows
# ---------------------------------------------------------------------------
raise NotImplementedError("TODO 1: add the foods to the collection")

print(f"Stored {collection.count()} vectors\n")

for query in ["fries", "grilled salmon fillet", "chocolate gateau", "spaghetti", "a bowl of rocks"]:
    # ---- TODO 2 -----------------------------------------------------------
    # 1) turn the query into a vector:  query_vector = embed(["search_query: " + query])
    # 2) ask Chroma for the closest row:
    #       result = collection.query(query_embeddings=query_vector, n_results=1)
    # 3) the best row is result["metadatas"][0][0]; its distance is result["distances"][0][0]
    # ------------------------------------------------------------------------
    best, distance = None, None  # <- replace this line with your code from steps 1-3
    print(f"'{query}' -> {best['name']}  (distance {distance:.3f})")
