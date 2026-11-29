"""FastAPI tests: the whole backend over HTTP, using the fake Ollama."""
import pytest
from conftest import chat_requests
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client():
    with TestClient(main.app) as c:   # `with` runs the start-up (lifespan) code
        yield c


@pytest.fixture
def uploaded(client, sample):
    response = client.post("/api/documents", files={"file": (sample.name, sample.read_bytes(), "text/plain")})
    assert response.status_code == 201
    return response.json()


# ---- health, models ---------------------------------------------------------------------
def test_health_reports_ollama_and_models(client):
    body = client.get("/api/health").json()
    assert body["ollama"] is True and body["missing"] == []


def test_health_lists_missing_models(client, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "not-installed:1b")
    assert client.get("/api/health").json()["missing"] == ["not-installed:1b"]


def test_health_when_ollama_is_down(client, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    body = client.get("/api/health").json()
    assert body["ollama"] is False and "Cannot reach Ollama" in body["detail"]


def test_models_hides_embedding_models(client):
    body = client.get("/api/models").json()
    assert "gemma3:4b" in body["models"] and "qwen2.5:7b" in body["models"]
    assert all("embed" not in m for m in body["models"])
    assert body["default"] == "gemma3:4b"


# ---- documents ----------------------------------------------------------------------------
def test_upload_list_and_duplicate(client, uploaded, sample):
    assert uploaded["status"] == "ingested" and uploaded["filename"] == sample.name
    again = client.post("/api/documents", files={"file": ("copy.txt", sample.read_bytes(), "text/plain")})
    assert again.json()["status"] == "already_loaded"
    assert len(client.get("/api/documents").json()) == 1


def test_upload_rejects_wrong_type(client):
    response = client.post("/api/documents", files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
    assert response.status_code == 400


def test_upload_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr("rag.config.MAX_UPLOAD_MB", 0)
    response = client.post("/api/documents", files={"file": ("a.txt", b"x", "text/plain")})
    assert response.status_code == 413


def test_upload_rejects_empty_file(client):
    response = client.post("/api/documents", files={"file": ("empty.txt", b"  ", "text/plain")})
    assert response.status_code == 422


def test_upload_strips_path_from_file_name(client):
    response = client.post("/api/documents", files={"file": ("../../etc/secret.txt", b"Some text here.", "text/plain")})
    assert response.json()["filename"] == "secret.txt"


def test_load_samples_endpoint(client):
    body = client.post("/api/documents/samples").json()
    assert len(body["documents"]) == 1 and len(client.get("/api/documents").json()) == 1


def test_delete_document(client, uploaded):
    assert client.delete(f"/api/documents/{uploaded['id']}").status_code == 204
    assert client.delete(f"/api/documents/{uploaded['id']}").status_code == 404
    assert client.get("/api/documents").json() == []


# ---- ask ----------------------------------------------------------------------------------
def test_ask_before_upload_is_a_409(client):
    assert client.post("/api/ask", json={"question": "hello?"}).status_code == 409


def test_ask_returns_answer_sources_and_session(client, uploaded):
    body = client.post("/api/ask", json={"question": "Can I smoke in company vehicles?"}).json()
    assert "not permitted in company vehicles" in body["answer"]
    assert body["sources"] and body["session_id"] and body["grounded"] is True
    assert body["model"] == "gemma3:4b"


def test_conversation_memory_across_requests(client, uploaded):
    first = client.post("/api/ask", json={"question": "Tell me about the smoking policy."}).json()
    second = client.post("/api/ask", json={"question": "Where can I do it?", "session_id": first["session_id"]}).json()
    assert "smoking policy" in second["standalone_question"]
    messages = client.get(f"/api/sessions/{first['session_id']}/messages").json()
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert client.delete(f"/api/sessions/{first['session_id']}").status_code == 204
    assert client.get(f"/api/sessions/{first['session_id']}/messages").json() == []


def test_model_override_and_naive_mode(client, uploaded):
    body = client.post(
        "/api/ask", json={"question": "Can I eat in company vehicles?", "model": "qwen2.5:7b", "grounded": False}
    ).json()
    assert body["model"] == "qwen2.5:7b" and not body["answer"].startswith("I don't know")
    assert chat_requests()[-1]["model"] == "qwen2.5:7b"


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "x" * 2001}, {"question": "hi", "k": 0}, {"question": "hi", "model": "bad model; rm -rf"}],
)
def test_ask_validates_input(client, uploaded, payload):
    assert client.post("/api/ask", json=payload).status_code == 422


def test_missing_model_gives_install_hint(client, uploaded):
    response = client.post("/api/ask", json={"question": "mobile phone policy?", "model": "missing-model"})
    assert response.status_code == 502 and "ollama pull" in response.json()["detail"]


def test_ollama_down_gives_friendly_502(client, uploaded, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    response = client.post("/api/ask", json={"question": "mobile phone policy?"})
    assert response.status_code == 502 and "Cannot reach Ollama" in response.json()["detail"]


# ---- summarize ----------------------------------------------------------------------------
def test_summarize(client, uploaded):
    body = client.post("/api/summarize", json={"doc_id": uploaded["id"]}).json()
    assert body["summary"].startswith("Overview.") and body["chunks_used"] == uploaded["chunks"]
    assert body["filename"] == uploaded["filename"]


def test_summarize_unknown_document(client):
    assert client.post("/api/summarize", json={"doc_id": "nope"}).status_code == 404
