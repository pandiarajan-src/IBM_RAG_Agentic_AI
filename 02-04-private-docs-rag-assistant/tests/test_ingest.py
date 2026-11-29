"""Step 2 tests: embedding, storing and the idempotent ingest."""
import pytest

from rag import db, ingest, store


def test_ingest_stores_chunks_and_registers_document(sample):
    result = ingest.ingest_file(sample)
    assert result["status"] == "ingested"
    assert result["chunks"] > 5
    assert store.get_vectorstore()._collection.count() == result["chunks"]
    assert db.get_document(result["id"])["filename"] == sample.name


def test_same_file_is_not_ingested_twice(sample):
    first = ingest.ingest_file(sample)
    second = ingest.ingest_file(sample)
    assert second["status"] == "already_loaded"
    assert second["id"] == first["id"]
    assert store.get_vectorstore()._collection.count() == first["chunks"]


def test_same_content_under_another_name_is_recognised(sample, tmp_path):
    copy = tmp_path / "renamed.txt"
    copy.write_bytes(sample.read_bytes())
    ingest.ingest_file(sample)
    assert ingest.ingest_file(copy)["status"] == "already_loaded"


def test_retriever_finds_the_right_chunk(loaded):
    docs = store.get_retriever(k=2).invoke("Can I smoke in company vehicles?")
    assert any("Smoking is also not permitted in company vehicles" in d.page_content for d in docs)


def test_search_with_scores_returns_distances(loaded):
    results = store.search_with_scores("mobile phone policy", k=3)
    assert len(results) == 3
    assert results[0][1] <= results[-1][1]  # best (smallest distance) first


def test_get_doc_chunks_returns_reading_order(loaded):
    chunks = store.get_doc_chunks(loaded["id"])
    assert [c.metadata["chunk"] for c in chunks] == list(range(loaded["chunks"]))


def test_remove_document_clears_both_stores(loaded):
    assert ingest.remove_document(loaded["id"]) is True
    assert store.get_vectorstore()._collection.count() == 0
    assert db.list_documents() == []
    assert ingest.remove_document(loaded["id"]) is False


def test_unreadable_file_registers_nothing(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        ingest.ingest_file(empty)
    assert db.list_documents() == []
