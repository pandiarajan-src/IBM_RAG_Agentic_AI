# Lab 05 - Similarity Search on Text with ChromaDB

**Time:** 45 min | **Level:** beginner | **Needs:** Python, a terminal, Ollama with `nomic-embed-text` (embeddings) and `gemma3:4b` (bonus). No API key.
**Verified (2026-11-29):** `chromadb 1.5.9`, Python 3.13, uv 0.13.8. The create/add/get/query code and 9 plumbing tests pass using a fake embedder. Your local Ollama (`nomic-embed-text`, `gemma3:4b`) is not reachable from the authoring sandbox, so the 3 "meaning" tests were **skipped** and the output below shows its *shape*, not exact numbers. Run Task 6 and tell me what differs.

---

## 1. Problem statement

A grocery shopper types **"apple"**. Your shelf has `golden apple`, `fresh red apples` and `red fruit`. A normal keyword search (`LIKE '%apple%'`) finds two of them and **misses** `red fruit`. Search for **"morning drink"** and it finds nothing at all, even though `aromatic coffee beans` is exactly what the shopper wants.

Keyword search matches *spelling*. We need search that matches *meaning*. This is the retrieval half of every RAG (Retrieval-Augmented Generation) system.

## 2. What you will learn

After this lab you can:

1. Explain what an **embedding** and a **vector database** are.
2. Create a Chroma **collection** and store texts with IDs and metadata.
3. Run a **similarity search** and read the **distance** scores.
4. Show that search by meaning beats search by spelling.
5. Test search code with and without the real model.
6. Describe how this becomes full RAG (bonus task).

## 3. What we build

```
 TEXTS --(embedding model)--> vectors --> ChromaDB (in memory)
                                              ^
 "apple" --(same model)--> vector ------------+  find 3 nearest
                                              |
                              golden apple, fresh red apples, red fruit
```

One small script (`solution.py`, ~100 lines, comments explain everything), tests, and a bonus RAG script.

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **Embedding** | A list of numbers (768 for `nomic-embed-text`) that captures a text's meaning | GPS coordinates for meaning: similar ideas get nearby coordinates |
| **Embedding model** | The program that makes the numbers | A translator from words to coordinates. `nomic-embed-text` runs in your local Ollama, free |
| **Vector database** | Stores vectors and finds the nearest quickly | A library shelved by meaning, not by alphabet |
| **Collection** | A named bucket of documents in Chroma | A table in a normal database |
| **Cosine distance** | `1 - cosine similarity`; smaller = closer | The angle between two compass needles: same direction = same meaning |
| **HNSW index** | Shortcut structure for fast nearest-neighbour search | A road map with highways, so you do not check every house |
| **Metadata** | Extra labels per document, usable as filters | Sticky tags on each book |

**Golden rule:** documents and queries must be embedded by the **same model**. Mixing models is like comparing GPS coordinates with street addresses.

## 5. Why this tech stack

| Choice | Alternatives | Why this one |
|---|---|---|
| **ChromaDB** (embedded) | FAISS, Qdrant, pgvector | Pure `pip`-style install, no server, nice Python API, same DB used in Labs 03/04 |
| **`nomic-embed-text` via Ollama** | sentence-transformers MiniLM, OpenAI embeddings | Already on your machine, free, offline, no PyTorch install (small `uv sync`), same Ollama you use for the LLM |
| **uv** | pip, poetry | Project rule: fast, reproducible (`uv.lock`) |
| **pytest** | unittest | Short, readable tests |
| **Ollama + `gemma3:4b`** (bonus only) | Claude API | Local and free; keeps the lab offline |

My pick for the whole lab: **Chroma in-memory + nomic-embed-text + uv**. It has the fewest moving parts, so you learn the idea, not the tooling.

## 6. Files in this folder

| File | Purpose |
|---|---|
| `starter.py` | Your working file, with `TODO`s |
| `solution.py` | Finished, heavily commented reference |
| `rag_next_step.py` | Bonus: add an LLM to turn search into RAG |
| `tests/` | `pytest` checks for either file |
| `pyproject.toml`, `uv.lock`, `.python-version` | Environment definition |

## 7. Tasks

### Task 1 - Set up the environment (uv only, no pip)

First make sure Ollama is running and has the embedding model: `ollama pull nomic-embed-text` (check with `ollama list`).

```bash
cd 05-chroma-similarity-search

# 1. Which Pythons do you have? Use the newest INSTALLED one - do not install a newer one.
pyenv versions
pyenv local 3.13.x          # replace with the newest version listed (rewrites .python-version)

# 2. Install uv once (skip if `uv --version` works)
brew install uv             # macOS;  Windows: winget install astral-sh.uv

# 3. Create the environment from pyproject.toml / uv.lock
uv sync
```

`uv sync` is the only install command you need. Run everything as `uv run ...`; there is nothing to "activate".

> **Check:** `uv run python -c "import chromadb; print(chromadb.__version__)"` prints `1.5.9`.

### Task 2 - Create a collection

Open `starter.py` and read it top to bottom. Then do **TODO 1** and **TODO 2**:

- **TODO 1:** `client.create_collection(...)` with name, metadata, and `configuration={"hnsw": {"space": "cosine"}, "embedding_function": ef}`. The embedding function is attached to the collection, so Chroma embeds for you on every `add` and `query`.
- **TODO 2:** make IDs `food_1 ... food_14` with `[f"food_{i + 1}" for i, _ in enumerate(TEXTS)]`.

Why a unique ID? It is how you update or delete one document later.

### Task 3 - Add the texts, then inspect

- **TODO 3:** `collection.add(documents=TEXTS, metadatas=[...], ids=ids)`. This single call embeds 14 texts and builds the index.
- Run `uv run python starter.py`. You should see `Number of documents: 14`.

### Task 4 - Query

- **TODO 4:** `collection.query(query_texts=["apple"], n_results=3)`.

Print the raw result once and look at it. Every field is a **list of lists** (`results["ids"][0]`) because Chroma can answer many queries at once; `[0]` means "the answer to query number 0".

### Task 5 - Handle and display results

- **TODO 5:** if `results["ids"]` is empty, return `[]` (and `print_hits` prints `No documents found...`).
- **TODO 6:** loop with `zip(ids, documents, distances)` and build `{"id", "text", "distance"}` dicts.
- **TODO 7:** print them.

### Task 6 - Check the output

```bash
uv run python solution.py        # the reference
uv run python starter.py         # yours
```

Expected **shape** (your exact distances will differ slightly):

```
Collection created: my_grocery_collection
Collection contents:
Number of documents: 14

Top 3 similar documents to "apple":
 - ID: food_13  Text: "golden apple"      distance: 0.xxxx  (similarity 0.xx)
 - ID: food_1   Text: "fresh red apples"  distance: 0.xxxx  (similarity 0.xx)
 - ID: food_14  Text: "red fruit"         distance: 0.xxxx  (similarity 0.xx)   <- no word "apple" in it!
...
```

Questions to answer in your own words:

1. Why can `red fruit` appear for "apple" when it never contains that word?
2. Is a distance of 0.2 better or worse than 0.6? Why?
3. Where does `whole wheat bread` rank, and does that make sense?

### Task 7 - Run the tests

```bash
uv run pytest -v                    # tests solution.py
LAB_MODULE=starter uv run pytest -v # tests YOUR starter.py (fails until your TODOs are done)
```

Two kinds of tests: **plumbing** tests use a tiny fake embedder, so they run instantly and offline. **Meaning** tests (marked `model`) use the real model and are skipped if it cannot load. Testing the machine with dummy parcels first, real parcels second.

### Task 8 (bonus) - From search to RAG

```bash
ollama pull gemma3:4b        # skip if you already have it
ollama pull nomic-embed-text # the embedding model
uv run python rag_next_step.py "What can I put on my toast?"
```

It prints the exact prompt sent to the LLM: your top-3 search hits plus the question. That is RAG: an **open-book exam**. Chroma is the librarian who fetches the pages; the LLM is the student who answers from those pages only. Without Ollama running, the script still prints the prompt.

### Experiments (5 min each)

- Change `n_results` to 5 and 14. What happens to the distances at the bottom?
- Query `"seafood"`, `"breakfast"`, `"vegan protein"`. Which results surprise you?
- Change `"space": "cosine"` to `"l2"`. Do the rankings change? Do the numbers?
- Add your own 10 items to `TEXTS`, with a metadata `category`. Then try `where={"category": "dairy"}` in `query()`.

## 8. Common problems

| Symptom | Cause / fix |
|---|---|
| `Connection refused` / `model not found` | Ollama not running, or run `ollama pull nomic-embed-text` |
| `Collection ... already exists` | You used a persistent client and re-ran; delete the collection or use `get_or_create_collection` |
| Error mentioning `hnsw` / `configuration` | Older Chroma; run `uv sync` to get the pinned `1.5.9` |
| Results look random | Documents and query embedded by different models |
| Data gone after the script ends | `chromadb.Client()` is in memory by design; use `PersistentClient(path=...)` to keep it |

## 9. Taking this to production

This lab is a learning toy. Here is what changes when real users arrive:

| Area | In this lab | In production |
|---|---|---|
| Storage | In memory, lost on exit | `PersistentClient` or a Chroma server; backups; or Qdrant / pgvector at larger scale |
| Data | 14 short strings | Real documents need **chunking** (split into ~200-500 token pieces) before embedding |
| Embedding model | `nomic-embed-text`, local CPU/GPU | Pick by language, domain and quality (benchmark on *your* data); pin the version |
| Changing the model | N/A | Vectors from different models are incompatible: **re-embed everything** |
| Quality | Eyeballing top 3 | Build a labelled question set; measure recall@k; add re-ranking or hybrid (keyword + vector) search |
| Updates | Add once | Handle upserts, deletes and duplicates by stable IDs |
| Access control | None | Metadata filters per user/tenant; never mix private data in one searchable pool |
| Scale and speed | Instant | Millions of vectors need memory planning, index tuning, batching, caching |
| Ops | Run by hand | API service (FastAPI), health checks, logs, latency and cost metrics, CI running these tests |

**Biggest surprise for most teams:** retrieval quality, not the LLM, decides whether the final RAG answer is good. Measure it early.

## 10. Conclusion

You built the librarian: texts become vectors, a vector database stores them, and a query finds the nearest by **meaning**. Keyword search could never have connected `apple` to `red fruit`, or `morning drink` to `coffee`. Add chunking for real documents and an LLM on top, and you have RAG. Labs 03 and 04 do exactly that.

**Next:** try the experiments, then re-read `solution.py` and explain each section to a teammate.
