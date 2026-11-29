"""The web API (FastAPI). Run it with:   uv run uvicorn main:app --reload

Analogy: the front desk of an office. The React page (the visitor) never talks to
the back rooms (ChromaDB, Ollama, SQLite) directly. It hands a request to the desk;
the desk checks it, passes it to the right back room, and returns a tidy answer.

FastAPI gives us, for free:
  * request validation - the Pydantic classes below describe what a valid request looks like;
    anything else is rejected with a clear 422 error before our code runs
  * interactive docs - open http://localhost:8000/docs and try every endpoint in the browser

Endpoint map
  GET    /api/health                   is Ollama up? are the models installed?
  GET    /api/models                   chat models you can choose from
  GET    /api/documents                list loaded documents
  POST   /api/documents                upload + ingest one file
  POST   /api/documents/samples        load the bundled Innovatech sample documents
  DELETE /api/documents/{doc_id}       remove a document
  POST   /api/ask                      question -> grounded answer + sources (with memory)
  POST   /api/summarize                map-reduce summary of one document
  GET    /api/sessions/{id}/messages   replay a conversation
  DELETE /api/sessions/{id}            forget a conversation
"""
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import chains, config, db, ingest, llm, store

MODEL_PATTERN = r"^[\w.\-:/]{1,100}$"  # e.g. "gemma3:4b", "library/qwen2.5:7b" - no spaces or odd symbols


# ---- Request / response shapes --------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(None, max_length=64, description="Omit to start a new conversation.")
    model: str | None = Field(None, pattern=MODEL_PATTERN, description="Override the default chat model.")
    grounded: bool = Field(True, description="False = naive prompt, to see hallucination (Step 4).")
    k: int | None = Field(None, ge=1, le=20, description="How many chunks to retrieve.")


class SummarizeRequest(BaseModel):
    doc_id: str = Field(max_length=64)
    model: str | None = Field(None, pattern=MODEL_PATTERN)


# ---- App set-up -----------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at start-up: create the data folder and tables so the first request is fast."""
    with db.connect():
        pass
    yield


app = FastAPI(title="Private Docs RAG Assistant", version="1.0.0", lifespan=lifespan)

# CORS = "which web pages may call this API from a browser?". In development the React dev
# server (port 5173) is a different origin from this API (port 8000), so we allow exactly it.
# In Docker, React is served by THIS app, so same origin and CORS is not even needed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def ollama_call(fn, *args, **kwargs):
    """Run an Ollama-dependent function; turn any failure into a friendly 502 (bad gateway)."""
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - we really do want to catch everything here
        raise HTTPException(status_code=502, detail=llm.explain_error(exc)) from exc


# NOTE: these are plain `def`, not `async def`. FastAPI runs plain functions in a worker
# thread, so a slow LLM call does not freeze the server. (`async def` + blocking code = frozen server.)

# ---- Health and models ----------------------------------------------------------------
@app.get("/api/health")
def health():
    """Tell the UI whether Ollama is reachable and whether the two models we need are installed."""
    try:
        installed = _all_models()
    except Exception as exc:  # noqa: BLE001
        return {"ollama": False, "detail": llm.explain_error(exc), "missing": []}

    def is_installed(wanted: str) -> bool:
        # "nomic-embed-text" is installed as "nomic-embed-text:latest"; a bare name matches any tag.
        return any(m == wanted or (":" not in wanted and m.split(":")[0] == wanted) for m in installed)

    missing = [m for m in (config.chat_model(), config.embed_model()) if not is_installed(m)]
    return {"ollama": True, "chat_model": config.chat_model(), "embed_model": config.embed_model(), "missing": missing}


def _all_models() -> list[str]:
    """Every model Ollama reports, including embedding models (llm.list_models hides those)."""
    response = httpx.get(f"{config.ollama_host()}/api/tags", timeout=5)
    response.raise_for_status()
    return [m["model"] for m in response.json().get("models", [])]


@app.get("/api/models")
def models():
    return {"models": ollama_call(llm.list_models), "default": config.chat_model()}


# ---- Documents ------------------------------------------------------------------------
@app.get("/api/documents")
def list_documents():
    return db.list_documents()


@app.post("/api/documents", status_code=201)
def upload_document(file: UploadFile = File(...)):
    # Never trust the client's file name: keep only the last path component ("../../etc/x" -> "x").
    name = Path(file.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}")

    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)  # read one byte past the limit to detect "too big"
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB.")

    with tempfile.TemporaryDirectory() as tmp:  # temp folder is deleted automatically afterwards
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)

        def run_ingest():
            try:
                return ingest.ingest_file(path, name)
            except ValueError as exc:  # unreadable / empty file: the CLIENT's problem (422), not Ollama's (502)
                raise HTTPException(422, str(exc)) from exc

        return ollama_call(run_ingest)


@app.post("/api/documents/samples")
def load_samples():
    """Ingest every file in samples/ - lets a new user try the app in one click."""
    results = [ollama_call(ingest.ingest_file, p) for p in sorted((config.BASE_DIR / "samples").glob("*.txt"))]
    return {"documents": results}


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str):
    if not ollama_call(ingest.remove_document, doc_id):
        raise HTTPException(404, "Document not found.")


# ---- Questions and summaries ----------------------------------------------------------
@app.post("/api/ask")
def ask(req: AskRequest):
    if not db.list_documents():
        raise HTTPException(409, "No documents are loaded yet. Upload one first.")
    session_id = req.session_id or uuid.uuid4().hex
    result = ollama_call(chains.chat, session_id, req.question, req.model, req.grounded, req.k)
    return {**result, "session_id": session_id, "model": req.model or config.chat_model(), "grounded": req.grounded}


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    document = db.get_document(req.doc_id)
    if not document:
        raise HTTPException(404, "Document not found.")
    result = ollama_call(chains.summarize_document, req.doc_id, req.model)
    return {**result, "filename": document["filename"], "model": req.model or config.chat_model()}


# ---- Conversation memory --------------------------------------------------------------
@app.get("/api/sessions/{session_id}/messages")
def session_messages(session_id: str):
    return db.get_messages(session_id)


@app.delete("/api/sessions/{session_id}", status_code=204)
def clear_session(session_id: str):
    db.clear_session(session_id)


# ---- Serve the built React app (Docker / production) ----------------------------------
# Mounted LAST so the /api routes above win. In development this folder does not exist
# and you use the Vite dev server instead (see README).
static_dir = Path(os.environ.get("RAG_STATIC_DIR", config.BASE_DIR / "static"))
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="ui")
