"""Step 1 tests: splitting into chunks."""
import pytest

from rag.loader import load_file
from rag.splitter import build_splitter, split_documents


def test_recursive_splitter_respects_chunk_size(sample):
    chunks = split_documents(load_file(sample), kind="recursive", chunk_size=300, chunk_overlap=0)
    assert len(chunks) > 5
    assert max(len(c.page_content) for c in chunks) <= 300


def test_character_splitter_can_exceed_chunk_size(sample):
    # The notebook's splitter only cuts at blank lines, so long paragraphs stay oversized.
    chunks = split_documents(load_file(sample), kind="character", chunk_size=200, chunk_overlap=0)
    assert max(len(c.page_content) for c in chunks) > 200


def test_overlap_repeats_text_between_neighbours(sample):
    chunks = split_documents(load_file(sample), kind="recursive", chunk_size=300, chunk_overlap=80)
    shared = [a.page_content[-20:] in b.page_content for a, b in zip(chunks, chunks[1:])]
    assert any(shared)


def test_chunks_are_numbered_and_keep_source(sample):
    chunks = split_documents(load_file(sample))
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["source"] == sample.name for c in chunks)


def test_defaults_come_from_environment(sample, monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "250")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "0")
    chunks = split_documents(load_file(sample))
    assert max(len(c.page_content) for c in chunks) <= 250


def test_unknown_splitter_kind():
    with pytest.raises(ValueError):
        build_splitter("magic")
