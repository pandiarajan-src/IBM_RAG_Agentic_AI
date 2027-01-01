"""STEP 1: Why do we need Docling?

    uv run python steps/step1_parse.py

samples/scanned_memo.pdf is a PICTURE of text, like a photocopy. A simple PDF
reader only finds text that is stored as characters, so it finds nothing.
Docling runs OCR (reads the picture) and returns Markdown.

First run downloads Docling's models (needs internet once, a few minutes).
"""
import _bootstrap  # noqa: F401
import pypdfium2

from docchat import config
from docchat.document_processor import split_markdown, to_markdown

# pdf = config.SAMPLES_DIR / "scanned_memo.pdf"
pdf = config.SAMPLES_DIR / "lecture-1-cheatsheet.pdf"

print("=== 1) Simple text extraction (pypdfium2) ===")
document = pypdfium2.PdfDocument(pdf)
plain = "".join(page.get_textpage().get_text_range() for page in document)
print(repr(plain.strip()) or "(nothing)")

print("\n=== 2) Docling (layout analysis + OCR) ===")
markdown = to_markdown(pdf)
print(markdown)

print("\n=== 3) The chunks we would index ===")
for chunk in split_markdown(markdown, pdf.name):
    print("-----\n" + chunk.text)
