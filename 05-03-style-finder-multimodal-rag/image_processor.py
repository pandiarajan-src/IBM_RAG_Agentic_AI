"""
image_processor.py - turns a PICTURE into something a computer can SEARCH with.

The original IBM lab used ResNet50 (a pure image model) to turn each picture
straight into a vector.  We use a different, very common recipe called
"caption-then-embed", because we only have two Ollama models:

    picture --(gemma3:4b looks at it)--> a text DESCRIPTION
    description --(nomic-embed-text)--> a VECTOR (768 numbers)
    vector --(ChromaDB)--> "which catalog outfit has the closest vector?"

Analogy: you can't alphabetize photographs, but you CAN alphabetize captions.
So we write a caption for each photo first, then file the captions by meaning.

Important rule: the catalog pictures and the user's picture must go through
EXACTLY the same two steps, otherwise their vectors are not comparable.
"""

import base64
import logging
from io import BytesIO

import numpy as np
import ollama
import requests
from PIL import Image

import config

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Picture -> base64 -> caption -> vector -> nearest catalog outfits."""

    def __init__(self, client=None):
        # `client` is the object that talks to Ollama. By default we make a real one.
        # Tests pass a FAKE one instead, so they run without Ollama (see tests/).
        self.client = client or ollama.Client(host=config.OLLAMA_HOST)

    # ------------------------------------------------------------------
    # Step A: picture -> base64 text
    # ------------------------------------------------------------------
    def image_to_base64(self, image_input, is_url=False):
        """Load a picture and return it as a base64 JPEG string.

        Why base64?  A JSON message can only carry TEXT. Base64 is a way to write
        any binary file (a picture) using only letters and digits - like spelling
        out a photo over the phone.

        image_input: a file path, or a URL if is_url=True
        """
        if is_url:
            response = requests.get(image_input, timeout=30)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
        else:
            image = Image.open(image_input)

        image = image.convert("RGB")  # PNG may have transparency; JPEG can't. Also makes all pictures uniform.
        image.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))  # shrink only if bigger (keeps shape)

        buffer = BytesIO()                       # an in-memory "file" - nothing is written to disk
        image.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    # ------------------------------------------------------------------
    # Step B: picture -> text description   (uses gemma3:4b, the VISION model)
    # ------------------------------------------------------------------
    def describe_image(self, image_b64):
        """Ask gemma3:4b to describe the outfit in the picture. Returns plain text."""
        response = self.client.chat(
            model=config.LLM_MODEL,
            messages=[{
                "role": "user",
                "content": config.CAPTION_PROMPT,
                "images": [image_b64],   # <- this is how Ollama receives pictures
            }],
            options={"temperature": config.LLM_TEMPERATURE, "top_p": config.LLM_TOP_P,
                     "num_predict": config.LLM_MAX_TOKENS},
        )
        return response["message"]["content"].strip()

    # ------------------------------------------------------------------
    # Step C: text -> vector   (uses nomic-embed-text, the EMBEDDING model)
    # ------------------------------------------------------------------
    def embed_text(self, text):
        """Turn text into a list of numbers where similar MEANING = similar numbers."""
        response = self.client.embed(model=config.EMBED_MODEL, input=text)
        return response["embeddings"][0]

    # ------------------------------------------------------------------
    # A + B + C together: this is the ONE call the rest of the app uses
    # ------------------------------------------------------------------
    def encode_image(self, image_input, is_url=False):
        """Return {"base64": ..., "caption": ..., "vector": ...}.

        On any error we return None for all three (and print why) so the app can
        show a friendly message instead of crashing.
        """
        try:
            image_b64 = self.image_to_base64(image_input, is_url=is_url)
            caption = self.describe_image(image_b64)
            vector = self.embed_text(caption)
            return {"base64": image_b64, "caption": caption, "vector": vector}
        except Exception as e:  # network down, Ollama not running, corrupt file ...
            logger.error("Error encoding image: %s", e)
            return {"base64": None, "caption": None, "vector": None}

    # ------------------------------------------------------------------
    # Retrieval: vector -> closest catalog outfits (uses ChromaDB)
    # ------------------------------------------------------------------
    def find_closest_matches(self, user_vector, collection, k=config.TOP_K):
        """Return the k closest catalog outfits as a list of (metadata, similarity).

        Best match first. similarity = 1 - cosine distance, so 1.0 means identical.
        """
        try:
            result = collection.query(
                query_embeddings=[user_vector],
                n_results=k,
                include=["metadatas", "distances"],
            )
            metadatas = result["metadatas"][0]    # [0] = results for our 1st (only) query
            distances = result["distances"][0]
            return [(m, 1.0 - d) for m, d in zip(metadatas, distances)]
        except Exception as e:
            logger.error("Error finding matches: %s", e)
            return []

    def find_closest_match(self, user_vector, collection):
        """Convenience: only the single best match -> (metadata, similarity), or (None, None)."""
        matches = self.find_closest_matches(user_vector, collection, k=1)
        return matches[0] if matches else (None, None)


def cosine_similarity(a, b):
    """Cosine similarity of two vectors, written out so you can SEE the maths.

        cos(a, b) = (a . b) / (|a| * |b|)

    a . b is the "dot product" (multiply pairs, add up). Dividing by the lengths
    removes the effect of vector size, leaving only the DIRECTION (= meaning).
    ChromaDB does this for us in the app; step2 uses this function by hand.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
