"""All settings in one place.

Think of this as the control panel of the lab: if you want to change how DocChat
behaves, try here first. Values can be overridden in a .env file (see
.env.example) or with normal shell environment variables.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent   # the lab folder
load_dotenv(ROOT_DIR / ".env")                      # does nothing if there is no .env


def _env(name: str, default: str) -> str:
    """Read an environment variable; an empty value counts as 'not set'."""
    return os.getenv(name) or default


# ---- Models -----------------------------------------------------------------
OLLAMA_HOST = _env("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = _env("OLLAMA_MODEL", "gemma3:4b")
EMBED_MODEL = _env("EMBED_MODEL", "nomic-embed-text")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = _env("OPENROUTER_MODEL", "~deepseek/deepseek-flash-latest")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# "ollama" or "openrouter". If you do not choose, having a key selects OpenRouter.
LLM_PROVIDER = _env("LLM_PROVIDER", "openrouter" if OPENROUTER_API_KEY else "ollama").lower()

# Ollama's default context window can be small, and text that does not fit is
# silently thrown away. 8192 tokens is roomy enough for TOP_K chunks.
OLLAMA_NUM_CTX = 8192

# ---- Chunking ---------------------------------------------------------------
CHUNK_SIZE = 1200        # maximum characters in one chunk
CHUNK_OVERLAP = 150      # characters repeated between neighbours, so sentences are not cut off

# ---- Retrieval --------------------------------------------------------------
TOP_K = 5                          # chunks handed to the agents
CANDIDATES_PER_SEARCH = 10         # each search proposes this many before merging
HYBRID_WEIGHTS = (0.4, 0.6)        # (keyword search, vector search)

# ---- Agents -----------------------------------------------------------------
MAX_RESEARCH_ATTEMPTS = 2          # 1 first draft + 1 correction. Prevents endless loops.

# ---- Files ------------------------------------------------------------------
ALLOWED_TYPES = [".pdf", ".docx", ".txt", ".md"]
MAX_TOTAL_SIZE = 50 * 1024 * 1024  # 50 MB
CACHE_DIR = ROOT_DIR / ".cache"    # parsed chunks
CHROMA_DIR = ROOT_DIR / ".chroma"  # vector database
SAMPLES_DIR = ROOT_DIR / "samples"
