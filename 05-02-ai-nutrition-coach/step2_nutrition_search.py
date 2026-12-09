"""step2_nutrition_search.py - STEP 2 (SOLUTION): find a food in the nutrition table BY MEANING.

Problem: the vision model might say "fries", but our table says "french fries".
A normal search (`if "fries" == "french fries"`) fails. We need a search that understands
that both mean the same thing. That is what EMBEDDINGS + a VECTOR DATABASE give us.

    text --(nomic-embed-text)--> 768 numbers --(ChromaDB)--> "which stored vector is closest?"

Analogy: a library where books are shelved by TOPIC instead of by spelling. Ask for
"fries" and the librarian walks straight to the "french fries" shelf.

The starter version of this file (starter/step2_nutrition_search.py) has two blanks for YOU.
Run:   uv run python step2_nutrition_search.py
"""

import csv
from pathlib import Path

import chromadb
import ollama

CSV_PATH = Path(__file__).parent / "data" / "nutrition_db.csv"
EMBED_MODEL = "nomic-embed-text"


def embed(texts):
    """texts (list of str) -> vectors (list of list of float). One vector per text."""
    return ollama.embed(model=EMBED_MODEL, input=texts).embeddings


# --- 1. Load the table ------------------------------------------------------
with open(CSV_PATH, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))  # each row becomes a dictionary: {"name": "...", ...}
print(f"Loaded {len(rows)} foods from {CSV_PATH.name}")

# --- 2. Turn every row into a vector and store it ---------------------------
# We describe each food with its name + description: richer text = better matching.
documents = [f"{row['name']}: {row['description']}" for row in rows]

client = chromadb.EphemeralClient()  # a database that lives in memory (gone when the script ends)
collection = client.create_collection(
    name="nutrition",
    configuration={"hnsw": {"space": "cosine"}},  # measure closeness as the ANGLE between vectors
)

collection.add(
    ids=[str(i) for i in range(len(rows))],
    # "search_document: " is the label nomic-embed-text expects on things you STORE.
    embeddings=embed(["search_document: " + doc for doc in documents]),
    documents=documents,
    metadatas=rows,  # keep the whole row (calories etc.) next to its vector
)
print(f"Stored {collection.count()} vectors\n")

# --- 3. Search by meaning ---------------------------------------------------
queries = ["fries", "grilled salmon fillet", "chocolate gateau", "spaghetti", "a bowl of rocks"]

for query in queries:
    # "search_query: " is the label nomic-embed-text expects on things you SEARCH FOR.
    query_vector = embed(["search_query: " + query])

    result = collection.query(query_embeddings=query_vector, n_results=2)  # the 2 closest rows

    best = result["metadatas"][0][0]  # result["metadatas"][query_number][hit_number]
    distance = result["distances"][0][0]  # 0.0 = same meaning; bigger = less similar

    print(f"'{query}'")
    print(f"   best match: {best['name']:<22} distance={distance:.3f}  ({best['kcal_per_100g']} kcal per 100 g)")

# --- Things to try ----------------------------------------------------------
# * Look at the distance for "a bowl of rocks". Compare with "spaghetti". This gap is why
#   nutrition_coach.py has a MAX_DISTANCE limit: a far match means "not in the table".
# * Remove the "search_document: " / "search_query: " labels. Do the distances change?
# * Add your own foods to data/nutrition_db.csv and search for them.
