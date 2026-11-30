"""
Lab 07 - food_core.py : the SHARED ENGINE used by the CLI and the chatbot
==========================================================================

Both programs in this lab (cli_search.py and rag_chatbot.py) need the same things:

    1. LOAD      read the food data from a JSON file
    2. PREPARE   turn each food (a dictionary) into one piece of text + some metadata
    3. STORE     put them in a ChromaDB collection (the vector database)
    4. SEARCH    find the foods whose MEANING is closest to a question, with filters
    5. CRUD      Create / Read / Update / Delete foods, and search still works afterwards

We write all of that ONCE, here, and import it twice. Think of this file as the
kitchen, and the two programs as two different restaurants that share it.

Read the file top to bottom - every function has a "WHY" note.
"""

import json
import re
from pathlib import Path

import chromadb
import numpy as np
from chromadb.utils import embedding_functions

# --------------------------------------------------------------------------
# SETTINGS - change these to experiment
# --------------------------------------------------------------------------

# Where the data lives. If you did not download the real file, we use the sample.
DATA_DIR = Path(__file__).parent / "data"
REAL_DATA_FILE = DATA_DIR / "FoodDataSet.json"
SAMPLE_DATA_FILE = DATA_DIR / "sample_food_data.json"

# The embedding model: text -> list of 768 numbers. It runs INSIDE your local Ollama
# (the same program that runs gemma3:4b), so there is nothing extra to download here.
# One-time setup if you have not pulled it yet:   ollama pull nomic-embed-text
EMBED_MODEL = "nomic-embed-text"

# Where your Ollama server listens (this is its default address).
OLLAMA_URL = "http://localhost:11434"

# The name of our "table" inside Chroma.
COLLECTION_NAME = "food_collection"


# ==========================================================================
# STEP 0: is Ollama ready?  (friendly error instead of a scary traceback)
# ==========================================================================
def model_available(model):
    """True if Ollama is running AND `model` has been pulled (e.g. "nomic-embed-text").

    `ollama list` shows names like "nomic-embed-text:latest" or "gemma3:4b", so we accept
    an exact match or a match on the part before the ":" when no tag was requested.
    """
    try:
        import ollama

        installed = [m.model for m in ollama.list().models]
    except Exception:
        return False  # server not running, or the python client cannot reach it
    wanted_base = model.split(":")[0]
    return any(name == model or (":" not in model and name.split(":")[0] == wanted_base)
               for name in installed)


def require_embedding_model():
    """Stop with a clear, helpful message if the embedding model is not ready."""
    if not model_available(EMBED_MODEL):
        raise SystemExit(
            f"Ollama is not running, or '{EMBED_MODEL}' is missing.\n"
            f"  1) Start Ollama (open the app, or run: ollama serve)\n"
            f"  2) Run: ollama pull {EMBED_MODEL}"
        )


# ==========================================================================
# STEP 1: LOAD
# ==========================================================================
def load_foods(path=None):
    """Read the food list (a list of dictionaries) from a JSON file.

    If `path` is not given we prefer the real dataset and fall back to the sample.
    """
    if path is None:
        path = REAL_DATA_FILE if REAL_DATA_FILE.exists() else SAMPLE_DATA_FILE
    path = Path(path)
    with open(path, encoding="utf-8") as file:
        foods = json.load(file)
    # The real dataset reuses some food_ids (e.g. "pizza_1", "biryani_1" appear twice
    # with different details). Chroma requires unique ids, so rename repeats
    # ("pizza_1" -> "pizza_1_2") instead of crashing or silently dropping a food.
    seen = {}
    for food in foods:
        key = str(food["food_id"])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            food["food_id"] = f"{key}_{seen[key]}"
    print(f"Loaded {len(foods)} foods from {path.name}")
    return foods


# ==========================================================================
# STEP 2: PREPARE  (dictionary -> text + metadata)
# ==========================================================================
def _to_text(value):
    """Turn ANY JSON value (text, number, list, nested dict) into readable text.

    WHY: the dataset mixes types. `food_ingredients` is a list, `food_features` is a
    dictionary, `food_calories_per_serving` is a number. An embedding model only reads
    TEXT, so we need one tiny helper that flattens everything to a string.
    """
    if isinstance(value, dict):
        # {"taste": "Sweet", "texture": "Soft"} -> "taste: Sweet, texture: Soft"
        return ", ".join(f"{key}: {_to_text(val)}" for key, val in value.items())
    if isinstance(value, list):
        # ["Flour", "Sugar"] -> "Flour, Sugar"
        return ", ".join(_to_text(item) for item in value)
    return str(value)


def _first_number(value, default=0):
    """Pull the first number out of a value: 45 -> 45, "45g" -> 45, "n/a" -> default.

    WHY: calories may arrive as 300 or as "300 kcal". Filters like "under 300 calories"
    need a real number to compare against, not text.
    """
    if isinstance(value, (int, float)):
        return value
    match = re.search(r"\d+(\.\d+)?", str(value))
    return float(match.group()) if match else default


def food_to_text(food):
    """Combine the useful key-value pairs of ONE food into one text (the "document").

    Example result:
      "Apple Pie. Flaky pastry ... Cuisine: American. Cooking method: Baking.
       Ingredients: Apples, Flour, ... Health benefits: ... Features: taste: Sweet, ..."

    WHICH fields do we embed? Everything that describes what the food IS and TASTES
    like. We leave out food_id (just a number) and the calories (numbers are weak
    signals for a text model - we keep calories as METADATA and use an exact filter).
    """
    parts = [
        f"{food.get('food_name', '')}.",
        food.get("food_description", ""),
        f"Cuisine: {food.get('cuisine_type', '')}.",
        f"Cooking method: {food.get('cooking_method', '')}.",
        f"Ingredients: {_to_text(food.get('food_ingredients', []))}.",
        f"Health benefits: {food.get('food_health_benefits', '')}",
        f"Features: {_to_text(food.get('food_features', {}))}.",
    ]
    return " ".join(part for part in parts if part)


def food_to_metadata(food):
    """Build the METADATA stored next to the vector.

    Metadata = small labels we can FILTER on exactly (cuisine, calories ...).
    Analogy: the embedding is the book's "feel"; metadata is the sticky tag on the
    spine ("Italian", "300 kcal") that lets the librarian skip shelves quickly.

    Chroma only accepts simple values (text, int, float, bool) - no lists or dicts.
    That is why ingredients become one lowercase string, and why we keep the whole
    original food as a JSON string in `raw_json` (so UPDATE can rebuild it later).
    """
    nutrition = food.get("food_nutritional_factors", {}) or {}
    return {
        "food_name": food.get("food_name", "Unknown"),
        "cuisine_type": food.get("cuisine_type", "Unknown"),
        "cooking_method": food.get("cooking_method", "Unknown"),
        "calories": int(_first_number(food.get("food_calories_per_serving"))),
        "carbs_g": _first_number(nutrition.get("carbohydrates")),
        "protein_g": _first_number(nutrition.get("protein")),
        "fat_g": _first_number(nutrition.get("fat")),
        # Lowercase so "Chicken" and "chicken" match; joined with "|" so that we match
        # whole ingredients later (see search_foods).
        "ingredients": "|".join(
            _to_text(item).lower() for item in food.get("food_ingredients", [])
        ),
        "raw_json": json.dumps(food),
    }


# ==========================================================================
# STEP 3: STORE  (create the collection and add every food)
# ==========================================================================
def build_collection(foods, client=None, ef=None):
    """Create a Chroma collection, add all foods, return the collection.

    `client` and `ef` are optional so the TESTS can swap in a tiny fake embedding
    function (no model download). When you run the lab normally, pass nothing.
    """
    # The client is our connection to Chroma. chromadb.Client() keeps everything IN
    # MEMORY: when the program ends the data is gone. Perfect for learning, and a
    # restart always gives a clean database. (Persistence: see README, "Production".)
    if client is None:
        client = chromadb.Client()

    # The embedding function is the "translator": text in, vector out. Chroma calls it
    # for us on every add() and every query().
    if ef is None:
        # Chroma ships a ready-made wrapper that sends each text to Ollama's embedding
        # endpoint and returns the vector. Same model for documents AND queries.
        ef = embedding_functions.OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            # "cosine": closeness = ANGLE between two vectors (meaning, not length).
            "hnsw": {"space": "cosine"},
            "embedding_function": ef,
        },
    )

    # Chroma wants parallel lists: ids[i], documents[i], metadatas[i] describe food i.
    collection.add(
        ids=[str(food["food_id"]) for food in foods],  # ids must be strings
        documents=[food_to_text(food) for food in foods],  # text -> vectors (automatic)
        metadatas=[food_to_metadata(food) for food in foods],
    )
    print(f"Stored {collection.count()} foods in collection '{collection.name}'")
    return collection


# ==========================================================================
# STEP 4: SEARCH  (similarity + filters)
# ==========================================================================
def known_cuisines(collection):
    """Return the sorted list of cuisines that exist in the collection.

    Used to turn what a user types ("italian") into the exact stored spelling
    ("Italian"), because Chroma's filters are CASE-SENSITIVE.
    """
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({meta["cuisine_type"] for meta in metadatas})


def search_foods(collection, query, n_results=5, cuisine=None, max_calories=None,
                 ingredient=None):
    """Find the foods closest in MEANING to `query`, optionally filtered.

    Filters (all optional, can be combined):
      cuisine       "Italian"   -> only that cuisine
      max_calories  300         -> only foods with <= 300 kcal per serving
      ingredient    "chicken"   -> only foods that list that ingredient

    Returns a list of dictionaries, best match first, each with:
      id, name, cuisine, cooking_method, calories, distance, similarity, document,
      metadata
    `similarity` = 1 - distance, so 1.0 is a perfect match: easier to read than distance.
    """
    # ---- Build the Chroma "where" filter (exact-match rules on METADATA) ----------
    # This is PRE-filtering: Chroma only compares the vector against foods that pass.
    conditions = []
    if cuisine:
        conditions.append({"cuisine_type": _match_cuisine(collection, cuisine)})
    if max_calories is not None:
        conditions.append({"calories": {"$lte": max_calories}})  # $lte = "less than or equal"

    where = None
    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}  # Chroma needs $and to combine several rules

    # ---- Ingredient filter: POST-filtering -------------------------------------------
    # Chroma metadata filters cannot search INSIDE a string, so we fetch extra results
    # and drop the ones without the ingredient. We ask for more than we need because
    # some will be thrown away. (Trade-off discussed in the README.)
    fetch = n_results * 5 if ingredient else n_results
    fetch = max(1, min(fetch, collection.count()))

    response = collection.query(
        query_texts=[query],  # Chroma embeds the question with the SAME model
        n_results=fetch,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Query accepts MANY questions at once, so results are lists of lists.
    # We sent one question, so we take element [0] of each.
    results = []
    for food_id, doc, meta, distance in zip(
        response["ids"][0],
        response["documents"][0],
        response["metadatas"][0],
        response["distances"][0],
    ):
        if ingredient and ingredient.lower() not in meta["ingredients"]:
            continue  # post-filter: skip foods without this ingredient
        results.append(
            {
                "id": food_id,
                "name": meta["food_name"],
                "cuisine": meta["cuisine_type"],
                "cooking_method": meta["cooking_method"],
                "calories": meta["calories"],
                "distance": distance,
                "similarity": 1 - distance,
                "document": doc,
                "metadata": meta,
            }
        )
    return results[:n_results]


def _match_cuisine(collection, text):
    """Case-insensitive lookup: "italian" -> "Italian". Unknown text is returned as-is."""
    for cuisine in known_cuisines(collection):
        if cuisine.lower() == text.strip().lower():
            return cuisine
    return text


# ==========================================================================
# STEP 5: CRUD  (Create, Read, Update, Delete) - search sees changes instantly
# ==========================================================================
def next_food_id(collection):
    """Biggest existing numeric id + 1 (ids are stored as strings)."""
    ids = [int(i) for i in collection.get()["ids"] if i.isdigit()]
    return max(ids, default=0) + 1


def add_food(collection, food):
    """CREATE: store a new food. Chroma embeds it; it is searchable immediately."""
    food = dict(food)  # copy, so we never change the caller's dictionary
    food.setdefault("food_id", next_food_id(collection))
    collection.add(
        ids=[str(food["food_id"])],
        documents=[food_to_text(food)],
        metadatas=[food_to_metadata(food)],
    )
    return food


def get_food(collection, food_id):
    """READ: return the original food dictionary for an id, or None if missing."""
    found = collection.get(ids=[str(food_id)], include=["metadatas"])
    if not found["ids"]:
        return None
    return json.loads(found["metadatas"][0]["raw_json"])


def update_food(collection, food_id, changes):
    """UPDATE: change some fields of a food and RE-EMBED it.

    `changes` is a dict such as {"food_calories_per_serving": 250}.
    Because the text changed, the vector must change too - collection.update() does
    both. Analogy: if you rewrite a book's summary card, the librarian must re-shelve it.
    """
    food = get_food(collection, food_id)
    if food is None:
        return None
    food.update(changes)
    collection.update(
        ids=[str(food_id)],
        documents=[food_to_text(food)],
        metadatas=[food_to_metadata(food)],
    )
    return food


def delete_food(collection, food_id):
    """DELETE: remove a food. Returns True if it existed."""
    if get_food(collection, food_id) is None:
        return False
    collection.delete(ids=[str(food_id)])
    return True


# ==========================================================================
# BONUS: look inside the score with numpy
# ==========================================================================
def cosine_similarity(vec_a, vec_b):
    """Cosine similarity BY HAND: how aligned are two arrows?

        cos = (a . b) / (|a| * |b|)       1 = same direction, 0 = unrelated

    Chroma does this for us (distance = 1 - cosine). We do it once ourselves so the
    number stops being magic. Analogy: two compass needles - the smaller the angle
    between them, the more they agree.
    """
    a, b = np.array(vec_a, dtype=float), np.array(vec_b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def explain_similarity(collection, query, food_id):
    """Return (chroma_similarity, numpy_similarity) for a query and one stored food.

    Both numbers should match. That proves the search score is just cosine similarity.
    """
    ef = collection.configuration["embedding_function"]
    query_vec = ef([query])[0]
    stored = collection.get(ids=[str(food_id)], include=["embeddings"])
    food_vec = stored["embeddings"][0]
    by_hand = cosine_similarity(query_vec, food_vec)

    # Ask Chroma for the same food's score, using its own pipeline.
    all_hits = search_foods(collection, query, n_results=collection.count())
    by_chroma = next(hit["similarity"] for hit in all_hits if hit["id"] == str(food_id))
    return by_chroma, by_hand
