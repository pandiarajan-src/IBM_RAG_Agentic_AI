import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakes  # noqa: E402

SAMPLES = ROOT / "sample_profiles"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Every test gets one fake Ollama server (embeddings + chat) and an empty ChromaDB folder."""
    server = fakes.start()
    fakes.Handler.requests_seen.clear()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("OLLAMA_HOST", url)
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("ICEBREAKER_CHROMA_DIR", str(tmp_path / "chroma"))
    for name in ("OLLAMA_MODEL", "ICEBREAKER_MAX_TOKENS", "ICEBREAKER_TOP_K", "ICEBREAKER_CHUNK_SIZE", "ICEBREAKER_CHUNK_OVERLAP"):
        monkeypatch.delenv(name, raising=False)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def samples_dir() -> Path:
    return SAMPLES


@pytest.fixture
def loaded(samples_dir):
    """All five sample attendees, already indexed."""
    from icebreaker.index import add_person
    from icebreaker.profiles import load_profile_dir

    for docs in load_profile_dir(samples_dir):
        add_person(docs)
