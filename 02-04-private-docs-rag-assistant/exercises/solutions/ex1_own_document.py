"""Exercise 1 - SOLUTION: work on your own document.

Run:   uv run python exercises/solutions/ex1_own_document.py exercises/data/remote_work_and_security_guide.txt "How many days can I work remotely?"
       uv run python exercises/solutions/ex1_own_document.py https://example.com/some.txt "What is this about?"

The notebook downloaded a file with `wget`. We accept either a local path or a URL
(downloaded with httpx, which is already installed). Everything after that is the
same pipeline you already built: ingest_file() = load -> split -> embed -> store.
"""
import sys
from pathlib import Path

# This file lives two folders below the lab root, so Python cannot find `rag` by itself.
# Adding the lab root to the import path fixes that.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tempfile

import httpx

from rag import chains, db, ingest, llm

source, question = sys.argv[1], " ".join(sys.argv[2:]) or "Can you give me a short summary?"

try:
    if source.startswith(("http://", "https://")):
        response = httpx.get(source, timeout=30, follow_redirects=True)
        response.raise_for_status()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / (Path(source).name or "download.txt")
            path.write_bytes(response.content)
            result = ingest.ingest_file(path)
    else:
        result = ingest.ingest_file(source)
    print(f"{result['filename']}: {result['status']} ({result['chunks']} chunks)\n")

    # Ask a normal question...
    print("Q:", question)
    print("A:", chains.answer_question(question)["answer"], "\n")

    # ...and summarise the whole thing (map-reduce)
    print("Summary:\n" + chains.summarize_document(result["id"])["summary"])
except Exception as exc:  # noqa: BLE001
    sys.exit(f"Problem: {llm.explain_error(exc)}")
