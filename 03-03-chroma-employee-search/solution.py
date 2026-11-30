"""
Lab 06 - Similarity search on EMPLOYEE RECORDS with ChromaDB      (COMPLETE SOLUTION)
==========================================================================================

Run it:   uv run python solution.py

THE BIG IDEA (read this first)
------------------------------
Imagine you are a manager and you ask HR: "Find me someone who knows Python and React."

A KEYWORD search only returns people whose record literally contains those words.
A SIMILARITY search is like asking a very well-read HR colleague: they also think of
the person who lists "Full-stack development, machine learning" because they UNDERSTAND
that this person is a close match, even though the exact words differ.

How does a computer "understand"? It turns text into a list of numbers (a VECTOR).
Texts with similar meaning get similar numbers - like GPS coordinates: two cafes on the
same street have nearly the same coordinates. To find the best match we simply ask:
"which stored coordinates are closest to the coordinates of my question?"

This script does that in 6 small steps:

    1. PREPARE  turn each employee dictionary into one sentence of text
    2. CREATE   make a Chroma COLLECTION (think: a table that stores meaning)
    3. STORE    add the texts; Chroma turns each one into a vector for us
    4. QUERY    embed the question the same way, find the nearest vectors
    5. SHOW     print the closest employees (smaller distance = more similar)
    6. EXPLAIN  (bonus) hand the top matches to a chat model, which writes a
                short recommendation. Search finds; the LLM explains.

Two local models, both served by your own Ollama (nothing leaves your machine):

    nomic-embed-text   the EMBEDDING model: text -> vector   (used in steps 3 and 4)
    gemma3:4b          the CHAT model: reads text, writes text (used in step 6)

Analogy: nomic-embed-text is the librarian who shelves books by meaning;
gemma3:4b is the friendly colleague who reads the 3 books you pulled and tells you
which one to take and why.

The data lives in employee_data.py (15 fake employees).
"""

import chromadb
import ollama
from chromadb.utils import embedding_functions

from employee_data import employees

# --------------------------------------------------------------------------
# SETTINGS - change these to experiment
# --------------------------------------------------------------------------

# Where your local Ollama server listens (this is its default address).
OLLAMA_URL = "http://localhost:11434"

# The EMBEDDING model: turns a text into a vector of 768 numbers.
# Install once with:  ollama pull nomic-embed-text
EMBED_MODEL = "nomic-embed-text"

# The CHAT model used only for the bonus step 6.
# Install once with:  ollama pull gemma3:4b
CHAT_MODEL = "gemma3:4b"

# The name of our "table" inside Chroma.
COLLECTION_NAME = "employee_collection"

# WHICH key-value pairs become searchable meaning?
# We embed these fields. We deliberately SKIP "name" and "id": a name like "Michael
# Brown" says nothing about what someone can DO, so it would only add noise.
# (We still keep the name - see METADATA in build_collection.)
FIELDS_TO_EMBED = ["role", "department", "experience", "skills", "location", "employment_type"]


# --------------------------------------------------------------------------
# STEP 1: turn one employee dictionary into one piece of text
# --------------------------------------------------------------------------
def employee_to_text(employee):
    """Combine the chosen key-value pairs of ONE employee into one sentence-like string.

    Example result for employee_1:
      "Role: Software Engineer. Department: Engineering. Experience: 5 years.
       Skills: Python, JavaScript, React, Node.js, databases. Location: New York.
       Employment type: Full-time."

    WHY text? An embedding model reads TEXT. It cannot read a dictionary. Labels such
    as "Role:" and "Skills:" give the model context about what each value means.
    """
    parts = []
    for key in FIELDS_TO_EMBED:
        value = employee[key]
        # Make "employment_type" read nicely as "Employment type".
        label = key.replace("_", " ").capitalize()
        if key == "experience":
            # 5 is just a number; "5 years" is language the model understands.
            value = f"{value} years"
        parts.append(f"{label}: {value}.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# STEP 2 + 3: create a collection and store the employees
# --------------------------------------------------------------------------
def build_collection(client=None, ef=None):
    """Create a Chroma collection, add every employee to it, and return the collection.

    A *collection* is like a table in a normal database: a named bucket that holds
    documents, their IDs, their metadata and their vectors.

    `client` and `ef` are optional so the TESTS can swap in a tiny fake embedding
    function and run without downloading the real model. When you run the lab
    normally you pass nothing and the real ones are used.
    """
    # The client is our connection to Chroma. chromadb.Client() keeps everything IN
    # MEMORY - when the script ends the data is gone. Perfect for learning.
    # (To save to disk you would use chromadb.PersistentClient(path="./db").)
    if client is None:
        client = chromadb.Client()

    # The embedding function is the "translator": text in, vector out.
    # We hand it to the collection so Chroma calls it for us automatically on every
    # add() and every query().
    if ef is None:
        # Chroma ships a ready-made wrapper that sends our texts to Ollama's
        # embedding endpoint and returns the vectors. No model is loaded in Python:
        # Ollama (a separate program) does the heavy lifting.
        ef = embedding_functions.OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "A collection for storing employee data"},
        configuration={
            # "cosine" = measure closeness by the ANGLE between two vectors.
            # It compares direction (meaning), not length (how many words).
            # Alternatives: "l2" (straight-line distance), "ip" (inner product).
            "hnsw": {"space": "cosine"},
            "embedding_function": ef,
        },
    )
    print(f"Collection created: {collection.name}")

    # --- DOCUMENTS: the text that will be turned into vectors ---------------
    documents = [employee_to_text(employee) for employee in employees]

    # --- IDS: every document needs a UNIQUE id so we can find / update / delete it
    # later. The employee data already has one, so we reuse it: "employee_1", ...
    ids = [employee["id"] for employee in employees]

    # --- METADATA: extra labels stored NEXT TO the vector (not turned into one).
    # They let us (a) show the name in results and (b) FILTER, e.g. "only Marketing".
    # Chroma metadata values must be simple: text, number or True/False - no lists.
    metadatas = [
        {
            "name": employee["name"],
            "role": employee["role"],
            "department": employee["department"],
            "experience": employee["experience"],  # stays a NUMBER so we can use >= later
            "location": employee["location"],
            "employment_type": employee["employment_type"],
        }
        for employee in employees
    ]

    # add() does three things at once:
    #   a) calls the embedding function on every document -> 15 vectors
    #   b) stores text + vector + metadata + id           -> into the collection
    #   c) builds an HNSW index so nearest-neighbour search stays fast at scale
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    return collection


# --------------------------------------------------------------------------
# STEP 4: the similarity search
# --------------------------------------------------------------------------
def similarity_search(collection, query_text, n_results=3, where=None):
    """Return the n_results employees closest in MEANING to query_text.

    `where` is an optional METADATA FILTER applied BEFORE ranking, for example
    {"department": "Marketing"}. Analogy: first walk to the Marketing shelf,
    then pick the closest books on that shelf.

    Returns a list of dicts sorted from closest to farthest:
      [{"id": ..., "text": ..., "distance": ..., "metadata": {...}}, ...]
    """
    # query() embeds the query text with the SAME model as the documents (it must -
    # vectors from different models cannot be compared), then asks the index for
    # the nearest neighbours.
    results = collection.query(query_texts=[query_text], n_results=n_results, where=where)

    # Chroma can answer many queries at once, so every field is a list of lists:
    #   results["ids"][0]       -> ids for our FIRST (and only) query
    #   results["documents"][0] -> their texts
    #   results["distances"][0] -> their distances
    #   results["metadatas"][0] -> their metadata
    # That "[0]" means "the answer to query number 0".
    if not results or not results["ids"] or len(results["ids"][0]) == 0:
        return []

    hits = []
    for doc_id, text, distance, metadata in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        hits.append({"id": doc_id, "text": text, "distance": distance, "metadata": metadata})
    return hits


# --------------------------------------------------------------------------
# STEP 5: show the results
# --------------------------------------------------------------------------
def print_hits(query_text, hits):
    """Print hits in a readable form. Distance: 0 = identical, bigger = less similar."""
    if not hits:
        print(f'No employees found similar to "{query_text}".')
        return
    print(f'Top {len(hits)} employees similar to "{query_text}":')
    for hit in hits:
        meta = hit["metadata"]
        similarity = 1 - hit["distance"]  # for cosine: 1.0 = same meaning
        print(
            f" - {meta['name']} ({hit['id']}) | {meta['role']}, {meta['department']}, "
            f"{meta['location']} | distance: {hit['distance']:.4f} (similarity {similarity:.2f})"
        )


# --------------------------------------------------------------------------
# STEP 0 (runs first): is Ollama ready?
# --------------------------------------------------------------------------
def check_ollama(url=OLLAMA_URL, models=(EMBED_MODEL, CHAT_MODEL)):
    """Return a list of problems (empty list = everything is ready).

    Why bother? Without this check a stopped Ollama gives a long, confusing
    connection error. A friendly "do this" message saves everyone time.
    """
    try:
        installed = [m.model for m in ollama.Client(host=url).list().models]
    except Exception:
        return [f"Cannot reach Ollama at {url}. Start it (open the Ollama app or run `ollama serve`)."]

    problems = []
    for wanted in models:
        # Installed names look like "nomic-embed-text:latest" or "gemma3:4b".
        # If we asked for a name WITHOUT a tag, accept any tag ("latest", ...).
        if ":" in wanted:
            found = wanted in installed
        else:
            found = any(name.split(":")[0] == wanted for name in installed)
        if not found:
            problems.append(f"Model '{wanted}' is not installed. Run: ollama pull {wanted}")
    return problems


# --------------------------------------------------------------------------
# STEP 6 (bonus): let the chat model explain the matches
# --------------------------------------------------------------------------
def build_recommendation_prompt(query_text, hits):
    """Build the text we send to the chat model: the question + the search results.

    This is the heart of RAG (Retrieval-Augmented Generation):
      R = Retrieval  : Chroma found the relevant records (steps 1-5)
      A = Augmented  : we paste those records into the prompt
      G = Generation : the LLM writes an answer from them
    Analogy: an OPEN-BOOK exam. We hand the student only the pages we fetched.
    """
    lines = []
    for hit in hits:
        meta = hit["metadata"]
        lines.append(f"- {meta['name']}: {hit['text']}")
    candidates = "\n".join(lines)
    return (
        "You are an HR assistant. A manager asked:\n"
        f'"{query_text}"\n\n'
        "These are the best matching employees from our database:\n"
        f"{candidates}\n\n"
        "Using ONLY the information above, recommend the single best person in 2-3 "
        "sentences and say why. If nobody is a good fit, say so. Do not invent facts."
    )


def recommend_with_llm(query_text, hits, client=None):
    """Ask the chat model (gemma3:4b) to pick and explain the best match.

    `client` is optional so tests can pass a fake and avoid calling a real model.
    """
    if not hits:
        return "No candidates to recommend."
    if client is None:
        client = ollama.Client(host=OLLAMA_URL)
    response = client.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": build_recommendation_prompt(query_text, hits)}],
        # Low temperature = less creative = fewer made-up facts. Good for factual tasks.
        options={"temperature": 0.2},
    )
    return response["message"]["content"].strip()


def main():
    problems = check_ollama()
    if problems:
        print("Ollama is not ready:")
        for problem in problems:
            print(f" - {problem}")
        return

    try:
        collection = build_collection()

        # Sanity check: get() with no filter returns EVERYTHING stored.
        all_items = collection.get()
        print("Collection contents:")
        print(f"Number of documents: {len(all_items['documents'])}")

        # 1) The main query from the lab brief.
        # 2) and 3) show that the search follows MEANING, not exact words.
        queries = [
            "Looking for software engineers with Python and React skills",
            "Who can lead a team and mentor junior people?",
            "Someone to run our cloud servers and deployment pipelines",
        ]
        for query_text in queries:
            print()
            print_hits(query_text, similarity_search(collection, query_text))

        # BONUS: search + FILTER. Same question, but only inside one department.
        print("\n--- Same idea, but only employees in Marketing (metadata filter) ---")
        query_text = "Someone good with social media and content"
        hits = similarity_search(collection, query_text, where={"department": "Marketing"})
        print_hits(query_text, hits)

        # BONUS: numeric filter - only people with at least 10 years of experience.
        print("\n--- Only employees with 10+ years of experience ---")
        query_text = "Technical leadership and architecture"
        hits = similarity_search(collection, query_text, where={"experience": {"$gte": 10}})
        print_hits(query_text, hits)

        # STEP 6 (bonus): search first, then let gemma3:4b explain the best matches.
        print("\n--- Search + LLM: ask gemma3:4b to recommend someone ---")
        query_text = "We need someone to design our cloud architecture and mentor the team"
        hits = similarity_search(collection, query_text, n_results=3)
        print_hits(query_text, hits)
        print("\nRecommendation from", CHAT_MODEL + ":")
        print(recommend_with_llm(query_text, hits))
    except Exception as error:  # a friendly message instead of a scary traceback
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
