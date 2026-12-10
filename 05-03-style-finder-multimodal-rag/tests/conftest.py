"""
Shared test helpers.

Testing AI code WITHOUT AI: we build "fakes" - stand-ins that answer predictably.
Analogy: crash-test dummies. You don't need a real driver to test the airbag.

FakeOllama      pretends to be ollama.Client. Its "embedding" is a simple word-count
                vector over a tiny vocabulary, so two descriptions that share words
                (e.g. "red dress") really DO get similar vectors - realistic enough
                to test the whole search logic.
"""

import chromadb
import pytest

VOCAB = ["red", "dress", "black", "white", "blouse", "trousers", "hoodie", "purple",
         "joggers", "grey", "heels", "sneakers", "orange", "formal", "sporty"]


def fake_embed(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    return [float(words.count(w)) for w in VOCAB]


class FakeOllama:
    """Fake ollama.Client. `caption_for` maps a marker in the prompt/image to a canned caption."""

    def __init__(self, caption="A red dress with black heels. Formal style.", reply=None):
        self.caption = caption
        self.reply = reply
        self.chat_calls = []

    def chat(self, model, messages, options=None):
        self.chat_calls.append(messages)
        prompt = messages[0]["content"]
        # caption requests (CAPTION_PROMPT) get the caption; writer requests get `reply`
        if prompt.startswith("Describe the outfit"):
            return {"message": {"content": self.caption}}
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"message": {"content": self.reply if self.reply is not None else "x"}}

    def embed(self, model, input):
        return {"embeddings": [fake_embed(input)]}


@pytest.fixture
def catalog():
    return [
        {"Image": "a.png", "Outfit": "Red dress look", "Style": "formal", "Item Name": "Red dress", "Price": 89.0, "Link": "https://x/a1"},
        {"Image": "a.png", "Outfit": "Red dress look", "Style": "formal", "Item Name": "Black heels", "Price": 59.0, "Link": "https://x/a2"},
        {"Image": "b.png", "Outfit": "Purple hoodie look", "Style": "sporty", "Item Name": "Purple hoodie", "Price": 52.0, "Link": "https://x/b1"},
        {"Image": "c.png", "Outfit": "White blouse look", "Style": "formal", "Item Name": "White blouse", "Price": 55.0, "Link": "https://x/c1"},
    ]


@pytest.fixture
def collection():
    """An in-memory ChromaDB with 3 outfits (vectors made by fake_embed)."""
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection("outfits")
    except Exception:
        pass
    col = client.create_collection("outfits", configuration={"hnsw": {"space": "cosine"}})
    caps = {"a.png": "red dress black heels formal", "b.png": "purple hoodie grey joggers white sneakers sporty",
            "c.png": "white blouse black trousers formal"}
    col.add(ids=list(caps), embeddings=[fake_embed(t) for t in caps.values()], documents=list(caps.values()),
            metadatas=[{"image": k, "outfit": n} for k, n in
                       [("a.png", "Red dress look"), ("b.png", "Purple hoodie look"), ("c.png", "White blouse look")]])
    return col
