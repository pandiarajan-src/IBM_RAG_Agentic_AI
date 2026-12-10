"""
EXERCISE - fill in the 3 TODOs, then check yourself:

    uv run python starter/image_processor_starter.py

The self-check at the bottom uses a FAKE Ollama, so it runs instantly and needs no models.
(The finished version is ../image_processor.py - peek only after you have tried!)

You are rebuilding the three "brain" methods of ImageProcessor:
    describe_image      picture (base64) -> text description     [gemma3:4b]
    embed_text          text             -> vector               [nomic-embed-text]
    find_closest_matches vector          -> nearest outfits      [ChromaDB]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # so `import config` works from here

import config


class ImageProcessorStarter:
    def __init__(self, client):
        self.client = client  # an ollama.Client (or, in the self-check, a fake)

    def describe_image(self, image_b64):
        """TODO 1: ask gemma for a description of the picture.

        Hint: call self.client.chat(model=config.LLM_MODEL, messages=[...]).
        The message is ONE dict:  {"role": "user", "content": <prompt>, "images": [image_b64]}
        Use config.CAPTION_PROMPT as the prompt.
        The reply is a dict: reply["message"]["content"] is the text. Return it stripped of spaces.
        """
        raise NotImplementedError("TODO 1")

    def embed_text(self, text):
        """TODO 2: turn text into a vector.

        Hint: self.client.embed(model=config.EMBED_MODEL, input=text)
        The reply holds a LIST of vectors under "embeddings" (one per input text). Return the first.
        """
        raise NotImplementedError("TODO 2")

    def find_closest_matches(self, user_vector, collection, k=3):
        """TODO 3: ask ChromaDB for the k nearest outfits.

        Hint: collection.query(query_embeddings=[user_vector], n_results=k,
                               include=["metadatas", "distances"])
        Results are lists-of-lists (one inner list per query) -> use [0].
        ChromaDB returns a cosine DISTANCE (0 = identical). Convert: similarity = 1 - distance.
        Return a list of (metadata, similarity), best first.
        """
        raise NotImplementedError("TODO 3")


# ----------------------------- self-check (do not edit) -----------------------------
class _FakeClient:
    def chat(self, model, messages, **kw):
        assert messages[0]["images"] == ["IMG"], "send the picture in the 'images' list"
        assert messages[0]["content"] == config.CAPTION_PROMPT, "use config.CAPTION_PROMPT"
        return {"message": {"content": "  a red dress  "}}

    def embed(self, model, input):
        return {"embeddings": [[0.1, 0.2, 0.3]]}


class _FakeCollection:
    def query(self, query_embeddings, n_results, include):
        return {"metadatas": [[{"outfit": "A"}, {"outfit": "B"}]], "distances": [[0.1, 0.4]]}


if __name__ == "__main__":
    p = ImageProcessorStarter(_FakeClient())
    checks = [
        ("TODO 1 describe_image", lambda: p.describe_image("IMG") == "a red dress"),
        ("TODO 2 embed_text", lambda: p.embed_text("x") == [0.1, 0.2, 0.3]),
        ("TODO 3 find_closest_matches", lambda: [(m["outfit"], round(s, 2)) for m, s in
                                                 p.find_closest_matches([1], _FakeCollection())] == [("A", 0.9), ("B", 0.6)]),
    ]
    for name, check in checks:
        try:
            print(("PASS " if check() else "FAIL ") + name)
        except NotImplementedError:
            print("TODO " + name)
        except Exception as e:
            print(f"FAIL {name}: {e!r}")
