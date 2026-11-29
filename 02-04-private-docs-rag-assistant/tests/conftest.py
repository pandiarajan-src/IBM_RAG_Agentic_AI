"""Shared test set-up (pytest loads this file automatically).

Every test gets its OWN fake Ollama, its OWN empty ChromaDB folder and its OWN SQLite
file, so tests cannot affect each other - the golden rule of reliable tests.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))           # so `import rag` and `import main` work
sys.path.insert(0, str(ROOT / "tests"))

import fake_ollama  # noqa: E402

SAMPLE = ROOT / "samples" / "innovatech_company_policies.txt"
PRACTICE = ROOT / "exercises" / "data" / "remote_work_and_security_guide.txt"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    server = fake_ollama.start()
    fake_ollama.Handler.requests_seen.clear()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma3:4b")
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    for name in ("RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP", "RAG_TOP_K", "RAG_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def sample() -> Path:
    return SAMPLE


@pytest.fixture
def practice() -> Path:
    return PRACTICE


@pytest.fixture
def loaded(sample):
    """The sample policies, already ingested. Returns the ingest result."""
    from rag.ingest import ingest_file

    return ingest_file(sample)


def chat_requests() -> list[dict]:
    """Every /api/chat call the fake server has seen (how we count LLM calls)."""
    return [r for r in fake_ollama.Handler.requests_seen if r["path"] == "/api/chat"]


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal but valid text PDF (so tests need no PDF library for writing)."""
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content_id = 5 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    path.write_bytes(out)
    return path
