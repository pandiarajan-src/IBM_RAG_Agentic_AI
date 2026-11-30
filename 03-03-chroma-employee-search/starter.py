"""
Lab 06 - Similarity search on EMPLOYEE RECORDS with ChromaDB      (YOUR WORKING FILE)
==========================================================================================

Run it:   uv run python starter.py
Check it: LAB_MODULE=starter uv run pytest -v

Your job: replace every  `raise NotImplementedError("TODO n ...")`  with real code.
Work top to bottom. Each TODO has a HINT. Stuck? Peek at solution.py - but try first.

The 5 steps (same as solution.py):
    1. PREPARE  employee dictionary -> one piece of text          (TODO 1)
    2. CREATE   a Chroma collection                               (TODO 2)
    3. STORE    ids + metadata + add()                            (TODO 3, 4, 5)
    4. QUERY    ask Chroma for the nearest vectors                (TODO 6)
    5. SHOW     turn Chroma's answer into a tidy list             (TODO 7)
    6. EXPLAIN  (bonus) ask gemma3:4b to recommend someone        (TODO 8)

Analogy: Chroma is a library shelved by MEANING. You are the librarian who
(1) writes a summary card for each book, (2) opens the shelf, (3) shelves the cards,
(4) fetches the nearest cards to a question, (5) reads them out nicely.
"""

import chromadb
import ollama
from chromadb.utils import embedding_functions

from employee_data import employees  # the 15 employee dictionaries

OLLAMA_URL = "http://localhost:11434"  # where your local Ollama listens
EMBED_MODEL = "nomic-embed-text"       # EMBEDDING model: text -> 768 numbers
CHAT_MODEL = "gemma3:4b"               # CHAT model: used only in the bonus TODO 8
COLLECTION_NAME = "employee_collection"

# Which key-value pairs do we turn into meaning? (Not "name"/"id": they say nothing
# about what a person can do.)
FIELDS_TO_EMBED = ["role", "department", "experience", "skills", "location", "employment_type"]


# --------------------------------------------------------------------------
# STEP 1: one employee dictionary -> one piece of text
# --------------------------------------------------------------------------
def employee_to_text(employee):
    """Return ONE string describing the employee, using FIELDS_TO_EMBED.

    Target shape (employee_1):
      "Role: Software Engineer. Department: Engineering. Experience: 5 years.
       Skills: Python, JavaScript, React, Node.js, databases. Location: New York.
       Employment type: Full-time."
    """
    # TODO 1: build that string.
    # HINT: loop over FIELDS_TO_EMBED; for each key make a label with
    #       key.replace("_", " ").capitalize(); write f"{label}: {value}."
    #       For "experience" write the value as f"{value} years". Join with " ".
    raise NotImplementedError("TODO 1: build the text for one employee")


# --------------------------------------------------------------------------
# STEP 2 + 3: create the collection and store the employees
# --------------------------------------------------------------------------
def build_collection(client=None, ef=None):
    """Create a collection, add all employees, return the collection.

    `client` and `ef` are optional: the tests pass fakes so no model download is needed.
    """
    if client is None:
        client = chromadb.Client()  # in-memory database: gone when the script ends
    if ef is None:
        # The "translator" from text to vectors: Chroma sends the text to your local
        # Ollama (nomic-embed-text) and gets the vector back. Chroma calls it for us.
        ef = embedding_functions.OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)

    # TODO 2: create the collection.
    # HINT: collection = client.create_collection(
    #           name=COLLECTION_NAME,
    #           metadata={"description": "A collection for storing employee data"},
    #           configuration={"hnsw": {"space": "cosine"}, "embedding_function": ef},
    #       )
    #       "cosine" = compare the ANGLE between vectors (direction = meaning).
    raise NotImplementedError("TODO 2: create the collection")

    print(f"Collection created: {collection.name}")

    documents = [employee_to_text(employee) for employee in employees]

    # TODO 3: ids - a unique id per document. The data already has one: employee["id"].
    ids = None  # replace None with a list comprehension over `employees`

    # TODO 4: metadatas - one small dict per employee, stored next to the vector.
    # HINT: keys name, role, department, experience, location, employment_type.
    #       Keep experience as a NUMBER (not text) so we can filter with >= later.
    #       Values must be text / number / True-False (no lists).
    metadatas = None  # replace None with a list comprehension over `employees`

    # TODO 5: store everything. ONE call embeds all 15 texts and builds the index.
    # HINT: collection.add(documents=..., metadatas=..., ids=...)
    raise NotImplementedError("TODO 5: add the documents to the collection")

    return collection


# --------------------------------------------------------------------------
# STEP 4 + 5: search and tidy up the answer
# --------------------------------------------------------------------------
def similarity_search(collection, query_text, n_results=3, where=None):
    """Return the n_results employees closest in meaning to query_text.

    `where` is an optional metadata filter, e.g. {"department": "Marketing"}.
    Return a list of dicts, closest first:
      [{"id": ..., "text": ..., "distance": ..., "metadata": {...}}, ...]
    """
    # TODO 6: ask Chroma. It embeds query_text with the SAME model for you.
    # HINT: results = collection.query(query_texts=[query_text], n_results=n_results, where=where)
    raise NotImplementedError("TODO 6: query the collection")

    # Chroma answers MANY queries at once, so each field is a list of lists.
    # results["ids"][0] is the answer to our single query (query number 0).
    if not results or not results["ids"] or len(results["ids"][0]) == 0:
        return []

    # TODO 7: build the list of hit dicts.
    # HINT: for doc_id, text, distance, metadata in zip(results["ids"][0],
    #       results["documents"][0], results["distances"][0], results["metadatas"][0]):
    hits = []
    return hits


def recommend_with_llm(query_text, hits, client=None):
    """BONUS (RAG): give the top hits to gemma3:4b and return its recommendation.

    RAG = Retrieval-Augmented Generation. Chroma RETRIEVES the records, we paste
    them into the prompt (AUGMENT), the LLM GENERATES an answer from them.
    Analogy: an open-book exam - the student only gets the pages we fetched.
    """
    if not hits:
        return "No candidates to recommend."
    if client is None:
        client = ollama.Client(host=OLLAMA_URL)

    # TODO 8: build a prompt and call the chat model.
    # HINT: 1) candidates = "\n".join(f"- {h['metadata']['name']}: {h['text']}" for h in hits)
    #       2) prompt = the manager's question + candidates + the rule
    #          "Using ONLY the information above, recommend the single best person in
    #           2-3 sentences. If nobody fits, say so. Do not invent facts."
    #       3) response = client.chat(model=CHAT_MODEL,
    #              messages=[{"role": "user", "content": prompt}],
    #              options={"temperature": 0.2})      # low = fewer made-up facts
    #       4) return response["message"]["content"].strip()
    raise NotImplementedError("TODO 8: ask the chat model for a recommendation")


def print_hits(query_text, hits):
    """Print hits. Distance: 0 = identical, bigger = less similar. (Already done for you.)"""
    if not hits:
        print(f'No employees found similar to "{query_text}".')
        return
    print(f'Top {len(hits)} employees similar to "{query_text}":')
    for hit in hits:
        meta = hit["metadata"]
        similarity = 1 - hit["distance"]
        print(
            f" - {meta['name']} ({hit['id']}) | {meta['role']}, {meta['department']}, "
            f"{meta['location']} | distance: {hit['distance']:.4f} (similarity {similarity:.2f})"
        )


def main():
    # Quick check that Ollama is running (so you get a friendly message, not a wall of red text).
    try:
        ollama.Client(host=OLLAMA_URL).list()
    except Exception:
        print(f"Cannot reach Ollama at {OLLAMA_URL}. Start it, then run:")
        print(f"  ollama pull {EMBED_MODEL}   and   ollama pull {CHAT_MODEL}")
        return

    try:
        collection = build_collection()
        all_items = collection.get()  # no filter = return everything stored
        print("Collection contents:")
        print(f"Number of documents: {len(all_items['documents'])}")

        for query_text in [
            "Looking for software engineers with Python and React skills",
            "Who can lead a team and mentor junior people?",
            "Someone to run our cloud servers and deployment pipelines",
        ]:
            print()
            print_hits(query_text, similarity_search(collection, query_text))

        # BONUS (do it after everything else works): the metadata filter.
        print("\n--- Only employees in Marketing ---")
        query_text = "Someone good with social media and content"
        print_hits(query_text, similarity_search(collection, query_text, where={"department": "Marketing"}))

        # BONUS (TODO 8): search first, then let gemma3:4b explain.
        print("\n--- Search + LLM ---")
        query_text = "We need someone to design our cloud architecture and mentor the team"
        hits = similarity_search(collection, query_text, n_results=3)
        print_hits(query_text, hits)
        print("\nRecommendation from", CHAT_MODEL + ":")
        print(recommend_with_llm(query_text, hits))
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
