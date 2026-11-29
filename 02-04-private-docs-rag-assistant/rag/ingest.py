"""Ingestion: file -> load -> split -> embed -> store -> register. One call does all of it.

Notebook equivalent: everything under "Preprocessing" (load, split, embed and store),
packaged as a function so the web app, the CLI and the tests all share it.

Analogy: a coat-check desk. We tag each file with a fingerprint (hash of its
bytes). Hand in the same file again and the desk says "already have it" instead
of storing a second copy.
"""
import hashlib
from pathlib import Path

from . import db, store
from .loader import load_file
from .splitter import split_documents


def file_fingerprint(path: Path) -> str:
    """SHA-256 of the file's bytes. Same content -> same fingerprint, whatever the file name."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def ingest_file(path: str | Path, display_name: str | None = None) -> dict:
    """Add one document to the library. Returns {id, filename, chunks, status}.

    status is "ingested" the first time and "already_loaded" afterwards.
    """
    path = Path(path)
    doc_id = file_fingerprint(path)

    existing = db.get_document(doc_id)
    if existing:
        return {**existing, "status": "already_loaded"}

    documents = load_file(path, display_name)      # 1. load
    chunks = split_documents(documents)            # 2. split
    store.add_chunks(doc_id, chunks)               # 3. embed + store (the slow step: one model call per chunk)
    record = db.add_document(doc_id, display_name or path.name, len(chunks))  # 4. register LAST, so a crash
    return {**record, "status": "ingested"}        #    above leaves no half-registered document


def remove_document(doc_id: str) -> bool:
    """Forget a document: its chunks leave ChromaDB, its row leaves SQLite."""
    store.remove_chunks(doc_id)
    return db.delete_document(doc_id)
