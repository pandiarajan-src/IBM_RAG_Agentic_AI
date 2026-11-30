"""
Lab 05 - STARTER (your turn!)
=============================
Fill in every `TODO`. Each one maps to a Task in README.md.
Stuck? Peek at solution.py - but try first.

Check your work:
    uv run python starter.py
    LAB_MODULE=starter uv run pytest
"""

import chromadb
from chromadb.utils import embedding_functions

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"   # run once: ollama pull nomic-embed-text
COLLECTION_NAME = "my_grocery_collection"

TEXTS = [
    "fresh red apples", "organic bananas", "ripe mangoes", "whole wheat bread",
    "farm-fresh eggs", "natural yogurt", "frozen vegetables", "grass-fed beef",
    "free-range chicken", "fresh salmon fillet", "aromatic coffee beans",
    "pure honey", "golden apple", "red fruit",
]


def build_collection(client=None, ef=None):
    """Task 2 + 3: create the collection and store TEXTS in it."""
    if client is None:
        client = chromadb.Client()  # in-memory database
    if ef is None:
        ef = embedding_functions.OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)

    # TODO 1 (Task 2.4): create a collection with client.create_collection(...)
    #   name=COLLECTION_NAME
    #   metadata={"description": "A collection for storing grocery data"}
    #   configuration={"hnsw": {"space": "cosine"}, "embedding_function": ef}
    collection = None

    # TODO 2 (Task 2.6): build ids -> ['food_1', 'food_2', ...] from TEXTS
    ids = []

    # TODO 3 (Task 3.1): collection.add(documents=..., metadatas=..., ids=...)
    #   metadata for every text: {"source": "grocery_store", "category": "food"}

    return collection


def similarity_search(collection, query_term, n_results=3):
    """Task 4 + 5: return [{"id":..., "text":..., "distance":...}, ...] closest first."""
    # TODO 4 (Task 4.3): results = collection.query(query_texts=[query_term], n_results=n_results)

    # TODO 5 (Task 5.1): if there are no ids in results, return []

    # TODO 6 (Task 5.2): loop over results["ids"][0], results["documents"][0],
    #   results["distances"][0] and build the list of dicts.
    return []


def print_hits(query_term, hits):
    """Task 5.2: print the hits nicely (id, text, distance)."""
    # TODO 7: if no hits print 'No documents found similar to "<query>"', else print each hit
    pass


def main():
    try:
        collection = build_collection()
        all_items = collection.get()  # Task 3.2
        print(f"Number of documents: {len(all_items['documents'])}")
        print_hits("apple", similarity_search(collection, "apple"))
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
