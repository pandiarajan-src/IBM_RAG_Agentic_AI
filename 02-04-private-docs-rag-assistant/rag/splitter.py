"""Step 1b - SPLIT: cut long Documents into small, search-friendly chunks.

Notebook equivalent:
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)

WHY split at all?
  1. An LLM can only read a limited amount at once (its "context window").
  2. Search works best on focused pieces: a chunk about "smoking" matches a
     smoking question far better than a whole handbook that mentions it once.

Analogy: cutting a manual into index cards. Too big and a card is unfocused;
too small and a card has no context. 500-1000 characters is a common sweet spot.

chunk_overlap = repeating the last line of one card at the top of the next, so a
sentence sliced at the boundary is not lost.

TWO SPLITTERS (you compare them in step1_load_split.py):
  * CharacterTextSplitter (what the notebook used) cuts ONLY at one separator
    ("\n\n" by default). If a paragraph is longer than chunk_size it stays
    oversized - the notebook calls this "random" splitting.
  * RecursiveCharacterTextSplitter (our default) tries "\n\n", then "\n", then
    " ", then single characters - so chunks reliably respect chunk_size while
    still preferring natural breaks (paragraphs, then lines, then words).
"""
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from . import config


def build_splitter(kind: str = "recursive", chunk_size: int | None = None, chunk_overlap: int | None = None):
    """Create a splitter. Arguments default to the values in config.py."""
    size = chunk_size or config.chunk_size()
    overlap = config.chunk_overlap() if chunk_overlap is None else chunk_overlap
    if kind == "character":
        return CharacterTextSplitter(separator="\n\n", chunk_size=size, chunk_overlap=overlap)
    if kind == "recursive":
        return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    raise ValueError("kind must be 'recursive' or 'character'")


def split_documents(documents: list[Document], kind: str = "recursive", **kwargs) -> list[Document]:
    """Split, then number the chunks. `chunk` lets us say "chunk 3 of this file" in citations."""
    chunks = build_splitter(kind, **kwargs).split_documents(documents)
    for number, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = number
    return chunks
