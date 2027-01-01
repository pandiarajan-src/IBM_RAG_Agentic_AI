"""Step B of RAG: given a question, find the few chunks that matter.

We search in two different ways and merge the results (HYBRID search):

  * BM25 (keyword search) is like Ctrl+F with brains: great for exact words,
    product names, codes and numbers ("PUE", "o1-mini").
  * Vector search is like asking a librarian who understands meaning: finds
    "electricity use" when you asked about "power consumption".
"""
import hashlib
import re

import chromadb
from rank_bm25 import BM25Okapi

from docchat import config
from docchat.document_processor import Chunk


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers. 'PUE,' and 'pue' must count as the same word.

    A dot inside a number is kept, so 1.19 stays one token.
    """
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())


def reciprocal_rank_fusion(rankings: list[list[int]], weights: tuple[float, ...]) -> list[int]:
    """Merge several ranked lists into one.

    BM25 scores and vector distances are on different scales and cannot be
    added. So we ignore the scores and use only the POSITION in each list:
    being 1st is worth more than being 5th. A chunk that appears in both lists
    collects points twice and floats to the top.

    Analogy: two judges with different scoring systems; we compare their
    rankings, not their marks. (60 is the usual smoothing constant.)
    """
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (60 + position)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder, persist_dir=None):
        """Index the chunks for both kinds of search."""
        self.chunks = chunks
        self.embedder = embedder

        # 1) Keyword index (kept in memory, very fast to build).
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

        # 2) Vector index. The collection name is a fingerprint of the chunks and
        #    the embedding model, so each set of documents has its OWN collection.
        #    Old uploads can never leak into new answers, and re-loading the same
        #    files reuses the stored vectors instead of computing them again.
        fingerprint = hashlib.sha256(
            (getattr(embedder, "model", "") + "".join(c.text for c in chunks)).encode()
        ).hexdigest()[:32]
        client = chromadb.PersistentClient(path=str(persist_dir or config.CHROMA_DIR))
        self.collection = client.get_or_create_collection(
            name=f"docs-{fingerprint}",
            embedding_function=None,                # we compute the vectors ourselves
            configuration={"hnsw": {"space": "cosine"}},
        )
        if self.collection.count() != len(chunks):
            texts = [c.text for c in chunks]
            self.collection.upsert(
                ids=[str(i) for i in range(len(chunks))],
                documents=texts,
                embeddings=embedder.embed_documents(texts),
            )

    def keyword_search(self, question: str, k: int) -> list[int]:
        """Positions (indexes into self.chunks) of the best keyword matches."""
        words = tokenize(question)
        scores = self.bm25.get_scores(words)
        best = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        # Drop chunks that share no word at all with the question.
        wanted = set(words)
        return [i for i in best if wanted & set(tokenize(self.chunks[i].text))][:k]

    def vector_search(self, question: str, k: int) -> list[int]:
        """Positions of the chunks whose meaning is closest to the question."""
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=min(k, len(self.chunks)),
        )
        return [int(i) for i in result["ids"][0]]

    def retrieve(self, question: str, k: int = config.TOP_K) -> list[Chunk]:
        """The hybrid search used by the agents."""
        n = config.CANDIDATES_PER_SEARCH
        merged = reciprocal_rank_fusion(
            [self.keyword_search(question, n), self.vector_search(question, n)],
            config.HYBRID_WEIGHTS,
        )
        return [self.chunks[i] for i in merged[:k]]
