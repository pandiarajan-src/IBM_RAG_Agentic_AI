"""Step 2 - Embed the profiles and store them in ChromaDB. Needs Ollama (embeddings only).

    uv run python step2_index.py
"""
import math

from icebreaker import config
from icebreaker.index import add_person, count_chunks, get_embed_model, list_people
from icebreaker.profiles import load_profile_dir
from icebreaker.generate import explain_error

try:
    embed = get_embed_model()
    # Embedding = text -> a list of numbers. Similar meaning -> similar numbers.
    a = embed.get_text_embedding("Priya loves rock climbing")
    b = embed.get_text_embedding("She enjoys bouldering at the gym")
    c = embed.get_text_embedding("Quarterly tax filing deadlines")
    cos = lambda x, y: sum(p * q for p, q in zip(x, y)) / (math.hypot(*x) * math.hypot(*y))
    print(f"One sentence became {len(a)} numbers (model {config.embed_model()}).")
    print(f"climbing vs bouldering: {cos(a, b):.2f}   climbing vs tax deadlines: {cos(a, c):.2f}\n")

    for docs in load_profile_dir("sample_profiles"):
        n = add_person(docs)
        print(f"stored {docs[0].metadata['person']}: {n} chunks")
    print(f"\nChromaDB now holds {count_chunks()} chunks for: {', '.join(list_people())}")
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"ERROR: {explain_error(exc)}")
