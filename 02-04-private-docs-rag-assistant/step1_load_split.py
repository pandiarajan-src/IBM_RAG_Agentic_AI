"""STEP 1 - Load a document and split it into chunks.      (No Ollama needed)

Notebook sections covered: "Load the document" and "Splitting the document into chunks".

Run:   uv run python step1_load_split.py
       uv run python step1_load_split.py path/to/your_file.txt
Try:   RAG_CHUNK_SIZE=300 RAG_CHUNK_OVERLAP=0 uv run python step1_load_split.py

What you will see
  1. The loader turns the file into a `Document` (text + metadata).
  2. Two splitters cut it into chunks - compare their results.
  3. The overlap between neighbouring chunks.

Concept: you cannot hand a whole handbook to a small LLM (limited context window),
and a search over huge blobs is blurry. So we cut it into "index cards".
"""
import sys
from pathlib import Path

from rag import config
from rag.loader import load_file
from rag.splitter import split_documents

path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.BASE_DIR / "samples" / "innovatech_company_policies.txt"

# ---- 1. LOAD ---------------------------------------------------------------------------
documents = load_file(path)
print(f"Loaded {path.name}: {len(documents)} Document(s), {len(documents[0].page_content)} characters")
print(f"  metadata of the first Document -> {documents[0].metadata}")
print(f"  first 150 characters           -> {documents[0].page_content[:150]!r}\n")

# ---- 2. SPLIT with two different splitters ---------------------------------------------
# "character" = what the notebook used. Cuts ONLY at blank lines, so a long paragraph
#               stays in one piece even if it is bigger than chunk_size.
# "recursive" = our default. Falls back to line breaks, then spaces, to honour chunk_size.
for kind in ("character", "recursive"):
    chunks = split_documents(documents, kind=kind)
    sizes = [len(c.page_content) for c in chunks]
    print(f"{kind:>9} splitter: {len(chunks):>2} chunks | smallest {min(sizes):>4} | largest {max(sizes):>4} "
          f"(limit {config.chunk_size()})")

# ---- 3. LOOK at the recursive chunks and their overlap ---------------------------------
chunks = split_documents(documents, kind="recursive")
print(f"\nFirst three recursive chunks (chunk_size={config.chunk_size()}, overlap={config.chunk_overlap()}):")
for chunk in chunks[:3]:
    text = chunk.page_content
    print(f"\n--- chunk {chunk.metadata['chunk']} ({len(text)} chars) ---")
    print(f"START: {text[:70]!r}")
    print(f"END  : {text[-70:]!r}")

print("\nCompare the END of one chunk with the START of the next: any repeated text is the overlap.")
print("Overlap protects sentences that would otherwise be sliced in half at a chunk border.")
print("\nQuestions to ask yourself:")
print("  - Does any chunk start or end in the middle of a thought?")
print("  - What happens with RAG_CHUNK_SIZE=200?  With RAG_CHUNK_OVERLAP=0?")
