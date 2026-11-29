"""Step 1a - LOAD: turn a file on disk into LangChain `Document` objects.

Notebook equivalent:  loader = TextLoader(filename); documents = loader.load()

Analogy: a mailroom clerk. They open the envelope and hand over the letter (text)
plus a sticky note saying where it came from (metadata).

A `Document` is just two fields:
    page_content : str   - the text
    metadata     : dict  - facts about the text (file name, page number ...)
Metadata is what later lets us say "this answer came from page 3 of policies.txt".

WHY our own tiny loader instead of langchain-community's TextLoader/PyPDFLoader?
Those live in a package that is being phased out and pulls in dozens of
dependencies. A loader is ~30 lines - worth seeing with your own eyes.
"""
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_text(path: Path, display_name: str) -> list[Document]:
    """.txt / .md : the whole file is ONE Document (this is what TextLoader does)."""
    # errors="replace" -> a stray bad byte becomes "?" instead of crashing the upload
    text = path.read_text(encoding="utf-8", errors="replace")
    return [Document(page_content=text, metadata={"source": display_name})]


def load_pdf(path: Path, display_name: str) -> list[Document]:
    """.pdf : one Document per page, so we can cite page numbers later."""
    documents = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # skip blank pages (cover pages, images)
            documents.append(Document(page_content=text, metadata={"source": display_name, "page": page_number}))
    return documents


def load_file(path: str | Path, display_name: str | None = None) -> list[Document]:
    """Pick the right loader from the file extension.

    `display_name` is the name shown to users. For uploads, the file on disk has a
    temporary name, so the caller passes the original name here.
    """
    path = Path(path)
    name = display_name or path.name
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        documents = load_text(path, name)
    elif suffix == ".pdf":
        documents = load_pdf(path, name)
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Use .txt, .md or .pdf.")
    if not documents or not any(d.page_content.strip() for d in documents):
        # A scanned PDF has pictures of text, not text. OCR would be needed (see PRODUCTION.md).
        raise ValueError(f"No readable text found in '{name}'.")
    return documents
