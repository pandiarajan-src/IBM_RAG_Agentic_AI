"""Step A of RAG: turn files into small, searchable pieces called CHUNKS.

Analogy: before a librarian can help you, the books must be cut into labelled
index cards. Each card (chunk) holds one idea and remembers where it came from.

    file --(Docling)--> Markdown --(split by headings, then by size)--> chunks
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from docchat import config


@dataclass(frozen=True)
class Chunk:
    text: str      # what the models will read
    source: str    # file name, so answers can be traced back


def file_hash(path: Path) -> str:
    """A fingerprint of the file CONTENT. Same content = same fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_markdown(path: Path) -> str:
    """Convert any supported file to Markdown text."""
    if path.suffix.lower() in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="replace")   # already plain text

    # Docling understands page layout and tables, and runs OCR on scanned pages.
    # It is imported here because it is heavy (it loads AI models) and we only
    # need it for PDF and DOCX. The first PDF downloads those models once.
    from docling.document_converter import DocumentConverter

    return DocumentConverter().convert(path).document.export_to_markdown()


def split_markdown(markdown: str, source: str) -> list[Chunk]:
    """Cut Markdown into chunks in two passes.

    Pass 1: cut at headings, so one chunk talks about one topic.
    Pass 2: cut sections that are still too long into CHUNK_SIZE pieces.

    Every chunk starts with its file name and heading path. A table row such as
    "2022 | 1.19" means nothing on its own; "Report > Data centres" tells both
    the search and the model what it is about.
    """
    by_heading = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    by_size = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )

    chunks: list[Chunk] = []
    for section in by_heading.split_text(markdown):
        headings = " > ".join(section.metadata.values())
        label = f"[{source}{' | ' + headings if headings else ''}]"
        for piece in by_size.split_text(section.page_content):
            chunks.append(Chunk(text=f"{label}\n{piece}", source=source))
    return chunks


def process_files(paths: list[str | Path]) -> list[Chunk]:
    """Validate, convert, split and cache a list of files."""
    paths = [Path(p) for p in paths]

    for path in paths:
        if path.suffix.lower() not in config.ALLOWED_TYPES:
            raise ValueError(f"Unsupported file type: {path.name}. Use {config.ALLOWED_TYPES}")
    if sum(p.stat().st_size for p in paths) > config.MAX_TOTAL_SIZE:
        raise ValueError(f"Files are larger than {config.MAX_TOTAL_SIZE // 1024 // 1024} MB in total")

    config.CACHE_DIR.mkdir(exist_ok=True)
    chunks: list[Chunk] = []
    seen: set[str] = set()

    for path in paths:
        # Parsing a big PDF takes minutes, so remember the result. The cache key
        # includes the chunk settings: change them and we parse again.
        key = f"{file_hash(path)}-{config.CHUNK_SIZE}-{config.CHUNK_OVERLAP}"
        cache_file = config.CACHE_DIR / f"{key}.json"

        if cache_file.exists():
            file_chunks = [Chunk(**item) for item in json.loads(cache_file.read_text())]
        else:
            file_chunks = split_markdown(to_markdown(path), path.name)
            cache_file.write_text(json.dumps([asdict(c) for c in file_chunks]))

        for chunk in file_chunks:        # skip exact duplicates (same file uploaded twice)
            if chunk.text not in seen:
                seen.add(chunk.text)
                chunks.append(chunk)

    if not chunks:
        raise ValueError("No text could be read from these files")
    return chunks
