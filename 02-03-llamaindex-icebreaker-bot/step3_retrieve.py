"""Step 3 - Retriever: fetch one person's best-matching chunks. Run step 2 first.

    uv run python step3_retrieve.py "Priya Raman" "hobbies outside work"
"""
import sys

from icebreaker.generate import explain_error
from icebreaker.index import list_people, retrieve

person = sys.argv[1] if len(sys.argv) > 1 else "Priya Raman"
query = " ".join(sys.argv[2:]) or "hobbies outside work"

try:
    if person not in list_people():
        raise SystemExit(f"'{person}' is not indexed. People available: {list_people() or 'none - run step 2'}")
    print(f"Person: {person} | Query: {query}\n")
    for hit in retrieve(person, query, k=3):
        print(f"score {hit.score:.3f} | {hit.metadata['section']}")       # 1.0 = same meaning
        print(f"    {hit.get_content()[:160]!r}\n")
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"ERROR: {explain_error(exc)}")
