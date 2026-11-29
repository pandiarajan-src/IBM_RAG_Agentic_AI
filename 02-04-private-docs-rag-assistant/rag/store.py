"""Step 2 - EMBED and STORE: chunks -> vectors -> ChromaDB, and the retriever that searches them.

Notebook equivalent:
    embeddings = HuggingFaceEmbeddings()
    docsearch  = Chroma.from_documents(texts, embeddings)

Analogy: embeddings are GPS coordinates for MEANING. "Can I smoke in the car?" and
"Smoking is not permitted in company vehicles" share few words but land at nearby
coordinates. ChromaDB is the map that stores every chunk's coordinates and can
answer "what is closest to this spot?" very quickly.

DIFFERENCES from the notebook (all deliberate):
  * Embeddings come from Ollama (nomic-embed-text) - same laptop, no Hugging Face
    download inside Python, nothing leaves your machine.
  * ChromaDB is saved to disk (persist_directory). The notebook's store lived in
    memory and vanished when the kernel restarted.
  * Distance is "cosine" (angle between vectors) - the right measure for text embeddings.
"""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from . import config


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.embed_model(), base_url=config.ollama_host())


@lru_cache(maxsize=8)
def _open_store(chroma_dir: str, host: str, embed_model: str) -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=OllamaEmbeddings(model=embed_model, base_url=host),
        persist_directory=chroma_dir,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def get_vectorstore() -> Chroma:
    """One shared store per (folder, Ollama host, embedding model).

    lru_cache = "remember the result of the last call with the same arguments", so
    we do not reopen the database on every request. Because the settings are part
    of the cache key, changing the data folder gives you a fresh store.
    """
    return _open_store(config.chroma_dir(), config.ollama_host(), config.embed_model())


def add_chunks(doc_id: str, chunks: list[Document]) -> None:
    """Embed the chunks and save them. Each chunk gets a predictable ID: '<doc_id>:<n>'.

    Predictable IDs make this IDEMPOTENT: running it twice overwrites the same
    entries instead of creating duplicates.
    """
    for chunk in chunks:
        chunk.metadata["doc_id"] = doc_id  # lets us find / delete all chunks of a document later
    ids = [f"{doc_id}:{chunk.metadata['chunk']}" for chunk in chunks]
    get_vectorstore().add_documents(chunks, ids=ids)


def remove_chunks(doc_id: str) -> None:
    """Delete every chunk that belongs to one document (metadata filter)."""
    get_vectorstore().delete(where={"doc_id": doc_id})


def get_doc_chunks(doc_id: str) -> list[Document]:
    """All chunks of one document, in reading order. Used for summarising the WHOLE document."""
    found = get_vectorstore().get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    chunks = [Document(page_content=text, metadata=meta) for text, meta in zip(found["documents"], found["metadatas"])]
    return sorted(chunks, key=lambda c: c.metadata.get("chunk", 0))  # Chroma returns them unordered


def get_retriever(k: int | None = None):
    """The "librarian": question in, the k most similar chunks out.

    k trade-off:  too small -> the answer may not be in the pile.
                  too big   -> noise, slower, may overflow the model's context window.
    """
    return get_vectorstore().as_retriever(search_kwargs={"k": k or config.top_k()})


def search_with_scores(question: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Like the retriever but also returns each distance (0 = same meaning, 1 = unrelated)."""
    return get_vectorstore().similarity_search_with_score(question, k=k or config.top_k())
