"""Step 1 tests: loading files."""
import pytest
from conftest import make_pdf

from rag.loader import load_file


def test_text_file_is_one_document(sample):
    docs = load_file(sample)
    assert len(docs) == 1
    assert docs[0].metadata == {"source": sample.name}
    assert "Mobile Phone Policy" in docs[0].page_content


def test_markdown_is_supported(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Title\nHello", encoding="utf-8")
    assert load_file(path)[0].page_content.startswith("# Title")


def test_display_name_overrides_file_name(tmp_path):
    path = tmp_path / "upload.txt"
    path.write_text("hello world", encoding="utf-8")
    assert load_file(path, "Original Name.txt")[0].metadata["source"] == "Original Name.txt"


def test_pdf_gives_one_document_per_page_with_page_numbers(tmp_path):
    pdf = make_pdf(tmp_path / "two.pdf", ["First page text", "Second page text"])
    docs = load_file(pdf)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "Second page" in docs[1].page_content


def test_unsupported_extension_is_rejected(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        load_file(path)
