"""Tests for file processing and hybrid retrieval (no AI needed)."""
import pytest

from conftest import FakeEmbedder
from docchat import config
from docchat.document_processor import Chunk, process_files, split_markdown
from docchat.retriever import HybridRetriever, reciprocal_rank_fusion, tokenize

REPORT = config.SAMPLES_DIR / "greenfield_environment_report.md"


def test_chunks_keep_file_name_and_headings():
    chunks = split_markdown("# Report\n## Water\nWe used a lot.", "r.md")
    assert chunks[0].text.startswith("[r.md | Report > Water]")


def test_long_sections_are_split():
    chunks = split_markdown("# T\n" + "word " * 1000, "r.md")
    assert len(chunks) > 1
    assert all(len(c.text) <= config.CHUNK_SIZE + 100 for c in chunks)


def test_table_stays_with_its_heading():
    chunks = process_files([REPORT])
    pue = next(c for c in chunks if "Singapore, 2nd facility" in c.text)
    assert "Data centre efficiency" in pue.text


def test_second_run_uses_the_cache(monkeypatch):
    first = process_files([REPORT])
    monkeypatch.setattr("docchat.document_processor.to_markdown", lambda p: pytest.fail("parsed again"))
    assert process_files([REPORT]) == first


def test_same_file_twice_gives_no_duplicates():
    assert len(process_files([REPORT, REPORT])) == len(process_files([REPORT]))


def test_unsupported_and_oversized_files_are_rejected(tmp_path, monkeypatch):
    bad = tmp_path / "a.exe"
    bad.write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        process_files([bad])
    monkeypatch.setattr(config, "MAX_TOTAL_SIZE", 10)
    with pytest.raises(ValueError, match="larger"):
        process_files([REPORT])


def test_docx_is_parsed_by_docling(tmp_path):
    """DOCX needs no model download, so this exercises the real Docling path offline."""
    from docx import Document

    path = tmp_path / "note.docx"
    doc = Document()
    doc.add_heading("Server room", level=1)
    doc.add_paragraph("Keep it below 27 degrees.")
    doc.save(path)
    assert "27 degrees" in process_files([path])[0].text


def test_tokenize_keeps_decimals_and_ignores_case():
    assert tokenize("PUE, was 1.19.") == ["pue", "was", "1.19"]


def test_fusion_rewards_items_found_by_both_searches():
    assert reciprocal_rank_fusion([[1, 2], [3, 2]], (0.5, 0.5))[0] == 2


def test_hybrid_search_finds_the_right_passage():
    retriever = HybridRetriever(process_files([REPORT]), FakeEmbedder())
    top = retriever.retrieve("PUE Singapore 2nd facility", k=2)
    assert any("Singapore, 2nd facility" in c.text for c in top)


def test_document_sets_do_not_leak_into_each_other():
    embedder = FakeEmbedder()
    HybridRetriever([Chunk("secret salary list", "old.md")], embedder)
    new = HybridRetriever([Chunk("water report", "new.md")], embedder)
    assert [c.source for c in new.retrieve("secret salary")] == ["new.md"]
