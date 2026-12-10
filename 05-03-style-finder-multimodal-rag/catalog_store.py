"""
catalog_store.py - the "shop's filing cabinet": loads the catalog and builds the vector index.

Two kinds of data live here, and it is worth keeping them apart in your head:

  1. STRUCTURED data  (catalog.json)  - names, prices, links. A plain list of dicts.
  2. VECTOR data      (ChromaDB)      - one embedding per OUTFIT picture, used only to
                                        FIND the right outfit. The prices are not stored
                                        in the vectors - we look them up by outfit id.

Analogy: a library.  The vectors are the "which shelf?" index cards;
catalog.json is the books themselves.
"""

import json
import logging

import chromadb

import config

logger = logging.getLogger(__name__)


def load_catalog(path=config.CATALOG_FILE):
    """Read catalog.json -> list of dicts, one dict per ITEM (e.g. 'Blue denim jeans').

    Several items share the same "Image" value because one picture shows a whole outfit.
    """
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if not rows:
        raise ValueError(f"The catalog {path} is empty")
    return rows


def get_collection(client=None, fresh=False):
    """Open (or re-create) the ChromaDB collection that holds one vector per outfit.

    client: a ChromaDB client. None -> a PERSISTENT one that saves into ./chroma_db,
            so we only build the index once. Tests pass an in-memory client instead.
    fresh:  True -> delete the old collection first (used by build_index to rebuild).

    The cosine setting matters: it tells Chroma to rank by the ANGLE between
    vectors (meaning), not by their length. Chroma then returns "distance";
    similarity = 1 - distance.
    """
    if client is None:
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if fresh:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass  # nothing to delete the first time - that's fine
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )


def build_index(processor, catalog, collection, caption_cache=None, progress=print):
    """Describe every catalog picture with gemma, embed the description, store it in Chroma.

    This is the "offline" half of RAG: do the slow work ONCE, so that answering a
    user's question later is fast.

    processor:     an ImageProcessor (does picture -> caption -> vector)
    catalog:       list of item dicts from load_catalog()
    collection:    ChromaDB collection from get_collection()
    caption_cache: optional dict {image_file: caption}. Re-using captions means a
                   rebuild takes seconds instead of minutes (gemma is the slow part).
    Returns the (possibly updated) caption cache so the caller can save it.
    """
    caption_cache = {} if caption_cache is None else caption_cache

    # One entry per OUTFIT (picture), not per item: de-duplicate by image file name.
    outfits = {}
    for row in catalog:
        outfits.setdefault(row["Image"], row["Outfit"])

    ids, vectors, captions, metadatas = [], [], [], []
    for number, (image_file, outfit_name) in enumerate(outfits.items(), start=1):
        progress(f"[{number}/{len(outfits)}] {image_file}  ({outfit_name})")

        caption = caption_cache.get(image_file)
        if caption is None:  # not seen before -> ask gemma to look at the picture
            caption = processor.describe_image(
                processor.image_to_base64(config.IMAGE_DIR / image_file)
            )
            caption_cache[image_file] = caption
        vector = processor.embed_text(caption)  # fast: nomic is a small model

        ids.append(image_file)
        vectors.append(vector)
        captions.append(caption)
        metadatas.append({"image": image_file, "outfit": outfit_name})

    collection.upsert(ids=ids, embeddings=vectors, documents=captions, metadatas=metadatas)
    logger.info("Indexed %d outfits", len(ids))
    return caption_cache
