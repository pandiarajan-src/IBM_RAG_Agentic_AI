"""Configuration: every tunable setting lives here, read from environment variables.

Analogy: the control panel of a washing machine. The program (code) stays the same;
you turn the dials (env vars) to change temperature, spin speed, and so on.

WHY functions instead of constants?  Settings are read *when called*, not when the
module is imported. That lets tests (and you, in a terminal) change a dial with
`export RAG_TOP_K=8` without restarting Python or editing code.
"""
import os
from pathlib import Path

# Folder that contains README.md, main.py, rag/ ... (the lab root)
BASE_DIR = Path(__file__).resolve().parent.parent

# Name of the ChromaDB "collection" (like a table name in a normal database)
COLLECTION = "company_docs"

# Upload rules (enforced in main.py). Keep them strict: uploads are untrusted input.
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
MAX_UPLOAD_MB = 10

# Conversation memory: how many past question/answer PAIRS we feed back to the model.
# More memory = better follow-ups but a longer prompt (slower, costlier, can hit the context limit).
MAX_HISTORY_TURNS = 6


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# ---- Ollama (the local LLM server) -------------------------------------------------
def ollama_host() -> str:
    return _env("OLLAMA_HOST", "http://localhost:11434")


def chat_model() -> str:
    """Model that writes answers. Apache-2.0 licensed by default (see README, tech stack)."""
    return _env("OLLAMA_MODEL", "gemma3:4b")


def embed_model() -> str:
    """Model that turns text into numbers. NOT a chat model - it only produces vectors."""
    return _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def max_new_tokens() -> int:
    """Upper limit on the answer length (notebook: GenParams.MAX_NEW_TOKENS)."""
    return int(_env("RAG_MAX_TOKENS", "512"))


# ---- Chunking and retrieval --------------------------------------------------------
def chunk_size() -> int:
    """Max characters per chunk. The notebook used 1000; we use 500 so even a short document yields enough chunks to learn from."""
    return int(_env("RAG_CHUNK_SIZE", "500"))


def chunk_overlap() -> int:
    """Characters repeated between neighbouring chunks (the notebook used 0; we use 50)."""
    return int(_env("RAG_CHUNK_OVERLAP", "50"))


def top_k() -> int:
    """How many chunks the retriever hands to the LLM per question."""
    return int(_env("RAG_TOP_K", "4"))


# ---- Storage -----------------------------------------------------------------------
def data_dir() -> Path:
    path = Path(_env("RAG_DATA_DIR", str(BASE_DIR / "data")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def chroma_dir() -> str:
    return str(data_dir() / "chroma")


def db_path() -> str:
    return str(data_dir() / "rag.db")
