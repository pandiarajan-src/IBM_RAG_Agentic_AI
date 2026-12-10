"""
config.py - ALL the settings of the Style Finder in one place.

Why a config file?  Imagine a TV remote: you change the volume without
opening the TV.  Here you change the model, the threshold or the folder
names WITHOUT touching the logic in the other files.

Every other file does `import config` and reads `config.SOMETHING`.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders  (Path(__file__).parent = "the folder this file lives in", so the lab
# works no matter which directory you start Python from)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"            # the catalog pictures
CATALOG_FILE = DATA_DIR / "catalog.json"   # outfit + item details (names, prices, links)
CAPTION_CACHE = DATA_DIR / "captions.json" # remembers gemma's descriptions (saves minutes)
EXAMPLES_DIR = BASE_DIR / "examples"       # 3 pictures to try in the app
CHROMA_DIR = BASE_DIR / "chroma_db"        # where ChromaDB keeps its files on disk

# ---------------------------------------------------------------------------
# Models (both run on YOUR Mac through Ollama - no cloud, no API key)
#   gemma3:4b        -> can LOOK at a picture and write about it  (vision LLM)
#   nomic-embed-text -> turns TEXT into a list of 768 numbers    (embedding model)
# ---------------------------------------------------------------------------
OLLAMA_HOST = "http://localhost:11434"
LLM_MODEL = "gemma3:4b"
EMBED_MODEL = "nomic-embed-text"

# Low temperature = steady, repeatable answers (good for catalog work).
LLM_TEMPERATURE = 0.2
LLM_TOP_P = 0.6
LLM_MAX_TOKENS = 700          # upper limit for the length of one answer

# ---------------------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------------------
MAX_IMAGE_SIDE = 768          # shrink big photos: a 4000 px photo only makes gemma slower

# ---------------------------------------------------------------------------
# Retrieval (searching the catalog)
# ---------------------------------------------------------------------------
COLLECTION_NAME = "outfits"
# Cosine similarity: 1.0 = identical meaning, 0 = unrelated.
# >= threshold  -> "this IS the catalog outfit"   (exact match)
# <  threshold  -> "these are SIMILAR outfits"    (close, not the same)
# 0.80 is a starting guess. Run step3 to see real scores, then tune it!
SIMILARITY_THRESHOLD = 0.80
TOP_K = 3                     # how many catalog outfits to fetch (1st = best match)

# The question we ask gemma about EVERY picture (catalog pictures and user pictures).
# IMPORTANT: both sides must use the SAME question, otherwise the descriptions
# are not comparable (like comparing a poem about a dress with a price list).
CAPTION_PROMPT = (
    "Describe the outfit in this image for a clothing catalog. "
    "In 2 to 3 plain sentences, list every garment and accessory with its color, "
    "pattern and material, then name the overall style (casual, formal, sporty ...). "
    "Do not describe the background. Do not mention any person's name."
)
