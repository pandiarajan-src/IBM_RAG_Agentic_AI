"""
build_index.py - run this ONCE before the app: it builds the searchable outfit index.

    uv run python build_index.py

What happens (12 pictures):
    for each catalog picture:  gemma3:4b writes a description  (the slow part, ~10-30 s each)
                               nomic-embed-text makes a vector
                               ChromaDB stores the vector
Descriptions are cached in data/captions.json, so running it again takes seconds.
Delete data/captions.json if you change the pictures or CAPTION_PROMPT.
"""

import json
import sys

import config
from catalog_store import build_index, get_collection, load_catalog
from image_processor import ImageProcessor


def main():
    catalog = load_catalog()
    processor = ImageProcessor()

    # Load the caption cache from the last run (if any).
    cache = {}
    if config.CAPTION_CACHE.exists():
        cache = json.loads(config.CAPTION_CACHE.read_text(encoding="utf-8"))

    collection = get_collection(fresh=True)  # start from an empty collection
    try:
        cache = build_index(processor, catalog, collection, caption_cache=cache)
    except Exception as e:
        print(f"\nCould not build the index: {e}\n"
              "Is Ollama running?  Try:  ollama list   (you need gemma3:4b and nomic-embed-text)")
        sys.exit(1)
    finally:
        config.CAPTION_CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    print(f"\nDone. {collection.count()} outfits indexed in {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
