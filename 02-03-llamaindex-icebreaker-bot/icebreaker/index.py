"""Step 2 - Embed the cards and keep them in ChromaDB. Step 3 - find the right cards again.

Analogy: a library. Embedding = giving every card map coordinates by *meaning*;
ChromaDB = the shelves (saved on disk); the retriever = the librarian who fetches
the nearest cards. A metadata filter says "only from this person's drawer".
"""
import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, NodeWithScore
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from . import config


def get_embed_model() -> OllamaEmbedding:
    return OllamaEmbedding(model_name=config.embed_model(), base_url=config.ollama_host())


def _collection():
    client = chromadb.PersistentClient(path=config.chroma_dir())       # saved in the data/ folder
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def get_index(embed_model=None) -> VectorStoreIndex:
    """Open (or create) the index that sits on top of the ChromaDB collection."""
    store = ChromaVectorStore(chroma_collection=_collection())
    return VectorStoreIndex.from_vector_store(store, embed_model=embed_model or get_embed_model())


def add_person(docs: list[Document], embed_model=None) -> int:
    """Documents -> chunks (nodes) -> embeddings -> ChromaDB. Re-adding a person replaces them."""
    person = docs[0].metadata["person"]
    remove_person(person)                                               # idempotent: no duplicates
    splitter = SentenceSplitter(chunk_size=config.chunk_size(), chunk_overlap=config.chunk_overlap())
    nodes = splitter.get_nodes_from_documents(docs)                     # long sections get cut further
    get_index(embed_model).insert_nodes(nodes)                          # embeds each node and stores it
    return len(nodes)


def remove_person(person: str) -> None:
    _collection().delete(where={"person": person})


def list_people() -> list[str]:
    metadatas = _collection().get(include=["metadatas"])["metadatas"] or []
    return sorted({m["person"] for m in metadatas if m and "person" in m})


def count_chunks() -> int:
    return _collection().count()


def retrieve(person: str, query: str, k: int | None = None, index: VectorStoreIndex | None = None) -> list[NodeWithScore]:
    """The k chunks of *this person* closest in meaning to the query (score: 1 = same meaning)."""
    only_this_person = MetadataFilters(filters=[MetadataFilter(key="person", value=person)])
    retriever = (index or get_index()).as_retriever(similarity_top_k=k or config.top_k(), filters=only_this_person)
    return retriever.retrieve(query)
