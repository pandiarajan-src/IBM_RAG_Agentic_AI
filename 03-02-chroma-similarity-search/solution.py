"""
Lab 05 - Similarity search on text with ChromaDB          (COMPLETE SOLUTION)
==========================================================================

Run it:   uv run python solution.py

THE BIG IDEA (read this first)
------------------------------
Imagine a huge library where books are NOT shelved by title or alphabet, but
by MEANING. "golden apple" sits next to "fresh red apples", and "coffee beans"
sits far away from both. To find books about "apple", you walk to the spot
where "apple" WOULD be shelved and grab the 3 nearest books.

That is exactly what this script does, in 4 steps:

    1. EMBED   text  --(embedding model)-->  a list of numbers (a "vector"),
                                              i.e. the text's address in the library
    2. STORE   save texts + vectors in a vector database (ChromaDB)
    3. QUERY   embed the question the same way, ask Chroma for the nearest vectors
    4. SHOW    print the nearest texts with their distance (smaller = closer)

Nothing here matches words. "apple" finds "golden apple" because the MEANING
vectors are close - not because of spelling. Step 3 of the lab proves this.
"""

import chromadb
from chromadb.utils import embedding_functions

# --------------------------------------------------------------------------
# SETTINGS - change these to experiment
# --------------------------------------------------------------------------

# The embedding model: turns text into a vector of 768 numbers.
# "nomic-embed-text" runs inside your local Ollama (free, open source, offline).
# One-time setup:  ollama pull nomic-embed-text
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

COLLECTION_NAME = "my_grocery_collection"

# Our tiny "library": 14 short grocery descriptions.
# Look closely at the last two - they are the interesting ones:
#   'golden apple'  -> contains the word "apple" but is not red
#   'red fruit'     -> does NOT contain the word "apple" but means almost the same
TEXTS = [
    "fresh red apples",
    "organic bananas",
    "ripe mangoes",
    "whole wheat bread",
    "farm-fresh eggs",
    "natural yogurt",
    "frozen vegetables",
    "grass-fed beef",
    "free-range chicken",
    "fresh salmon fillet",
    "aromatic coffee beans",
    "pure honey",
    "golden apple",
    "red fruit",
]


# --------------------------------------------------------------------------
# STEP 1 + 2: create a collection and store the texts (embedding happens inside)
# --------------------------------------------------------------------------
def build_collection(client=None, ef=None):
    """Create a Chroma collection, add TEXTS to it, and return the collection.

    A *collection* is like a table in a normal database: a named bucket that
    holds documents, their IDs, their metadata and their vectors.

    `client` and `ef` are optional so the TESTS can swap in a tiny fake
    embedding function and run without downloading the real model.
    """
    # The client is our connection to Chroma. chromadb.Client() keeps everything
    # IN MEMORY - when the script ends, the data is gone. Perfect for learning.
    # (For saving to disk you would use chromadb.PersistentClient(path="./db").)
    if client is None:
        client = chromadb.Client()

    # The embedding function is the "translator": text in, vector out.
    # We hand it to the collection so Chroma calls it for us automatically
    # on every add() and every query().
    if ef is None:
        # Chroma sends each text to Ollama's embedding endpoint and gets a vector back.
        ef = embedding_functions.OllamaEmbeddingFunction(
            url=OLLAMA_URL, model_name=EMBED_MODEL
        )

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "A collection for storing grocery data"},
        configuration={
            # "cosine" = measure closeness by the ANGLE between two vectors.
            # It compares direction (meaning), not length (how many words).
            # Alternatives: "l2" (straight-line distance), "ip" (inner product).
            "hnsw": {"space": "cosine"},
            "embedding_function": ef,
        },
    )
    print(f"Collection created: {collection.name}")

    # Every document needs a UNIQUE id so we can find / update / delete it later.
    # Result: ['food_1', 'food_2', ..., 'food_14']
    ids = [f"food_{index + 1}" for index, _ in enumerate(TEXTS)]

    # add() does three things at once:
    #   a) calls the embedding function on every text   -> 14 vectors
    #   b) stores text + vector + metadata + id         -> into the collection
    #   c) builds an HNSW index so nearest-neighbour search stays fast at scale
    # Metadata is extra labels you can later filter on (e.g. only category="food").
    collection.add(
        documents=TEXTS,
        metadatas=[{"source": "grocery_store", "category": "food"} for _ in TEXTS],
        ids=ids,
    )
    return collection


# --------------------------------------------------------------------------
# STEP 3: the similarity search
# --------------------------------------------------------------------------
def similarity_search(collection, query_term, n_results=3):
    """Return the n_results documents closest in MEANING to query_term.

    Returns a list of dicts: [{"id": ..., "text": ..., "distance": ...}, ...]
    sorted from closest to farthest.
    """
    # query() embeds the query text with the SAME model as the documents
    # (it must - vectors from different models cannot be compared), then asks
    # the index for the nearest neighbours.
    results = collection.query(query_texts=[query_term], n_results=n_results)

    # Chroma supports many queries at once, so every field is a list of lists:
    #   results["ids"][0]       -> ids for our FIRST (and only) query
    #   results["documents"][0] -> their texts
    #   results["distances"][0] -> their distances
    # That "[0]" means "the answer to query number 0".
    if not results or not results["ids"] or len(results["ids"][0]) == 0:
        return []

    hits = []
    for doc_id, text, distance in zip(
        results["ids"][0], results["documents"][0], results["distances"][0]
    ):
        hits.append({"id": doc_id, "text": text, "distance": distance})
    return hits


# --------------------------------------------------------------------------
# STEP 4: show the results
# --------------------------------------------------------------------------
def print_hits(query_term, hits):
    if not hits:
        print(f'No documents found similar to "{query_term}"')
        return
    print(f'Top {len(hits)} similar documents to "{query_term}":')
    for hit in hits:
        # Cosine DISTANCE = 1 - cosine SIMILARITY.
        #   distance 0.0 -> identical meaning     (closest)
        #   distance 1.0 -> unrelated
        #   bigger       -> further apart         (so SMALLER IS BETTER)
        similarity = 1 - hit["distance"]
        print(
            f' - ID: {hit["id"]:<8} Text: "{hit["text"]}"'
            f'  distance: {hit["distance"]:.4f}  (similarity {similarity:.2f})'
        )


def main():
    try:
        collection = build_collection()

        # get() with no filter returns EVERYTHING stored - handy for checking
        # that our 14 documents really went in.
        all_items = collection.get()
        print("Collection contents:")
        print(f"Number of documents: {len(all_items['documents'])}")

        # Try the main query, then two more that show off "meaning, not spelling".
        for query_term in ["apple", "morning drink", "something to put on toast"]:
            print()
            print_hits(query_term, similarity_search(collection, query_term))
    except Exception as error:  # a friendly message instead of a scary traceback
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
