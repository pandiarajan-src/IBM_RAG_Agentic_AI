"""
Step 2 - What is an EMBEDDING?  Turn sentences into numbers and compare them by hand.

    uv run python step2_embeddings_by_hand.py

Part A needs nothing (pure maths).  Part B needs Ollama + nomic-embed-text.

Analogy: GPS coordinates for MEANING. "Paris" and "Lyon" have nearby coordinates;
"Tokyo" is far away. An embedding model gives every sentence coordinates (768 of
them instead of 2), and similar meaning lands close together.
"""

import ollama

import config
from image_processor import cosine_similarity

# ---------------------------------------------------------------------------
# Part A - the maths on tiny 2-number vectors (the table from the original lab)
# ---------------------------------------------------------------------------
print("PART A: cosine similarity on 2-number vectors")
print(f"{'vector 1':>10} {'vector 2':>10} {'cosine':>8}   meaning")
for v1, v2, meaning in [
    ([1, 2], [1, 2], "identical"),
    ([1, 2], [2, 1], "similar direction"),
    ([1, 2], [-1, -2], "opposite"),
    ([1, 2], [2, 4], "SAME direction, twice as long -> still 1.0 (length is ignored!)"),
]:
    print(f"{str(v1):>10} {str(v2):>10} {cosine_similarity(v1, v2):>8.2f}   {meaning}")

# ---------------------------------------------------------------------------
# Part B - real embeddings of real sentences
# ---------------------------------------------------------------------------
print("\nPART B: real embeddings from nomic-embed-text")
sentences = {
    "A": "A red satin cocktail dress with black high heels.",
    "B": "A crimson evening gown paired with black pointed pumps.",   # SAME meaning, different words
    "C": "Grey jogger pants and a purple hoodie with white running shoes.",  # different outfit
    "D": "The stock market closed higher on Tuesday.",                       # not fashion at all
}
client = ollama.Client(host=config.OLLAMA_HOST)
vectors = {k: client.embed(model=config.EMBED_MODEL, input=t)["embeddings"][0] for k, t in sentences.items()}

print(f"Each sentence became a vector of {len(vectors['A'])} numbers. First 5 of A: "
      f"{[round(x, 3) for x in vectors['A'][:5]]}\n")
for pair in [("A", "B"), ("A", "C"), ("A", "D")]:
    print(f"similarity {pair[0]} vs {pair[1]}: {cosine_similarity(vectors[pair[0]], vectors[pair[1]]):.2f}   "
          f"({sentences[pair[0]][:28]}... vs {sentences[pair[1]][:28]}...)")

print("\nExpected pattern: A~B highest (same meaning, different words), A~C lower, A~D lowest.")
print("This is exactly how the app decides which catalog outfit is closest.")
