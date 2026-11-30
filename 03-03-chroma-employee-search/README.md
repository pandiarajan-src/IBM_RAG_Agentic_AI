# Lab 06 - Similarity Search on Employee Records with ChromaDB

**Time:** 45-60 min | **Level:** beginner | **Needs:** Python, a terminal, [Ollama](https://ollama.com) running locally with `nomic-embed-text` and `gemma3:4b`. No API key, no Docker, nothing leaves your machine.
**Verified (2026-11-29):** `chromadb 1.5.9`, Python 3.13, uv. 17 plumbing tests pass using a fake embedder and a fake chat client. The authoring sandbox has no Ollama, so the 5 "meaning" tests were **skipped** and the real `nomic-embed-text` / `gemma3:4b` output is **not yet confirmed**. When you run Task 7, tell me whether they pass.

---

## 1. Problem statement

HR has 15 employee records. A manager asks: *"Who knows Python and React?"*

A keyword search (`skills LIKE '%web developer%'`) finds nobody, yet John (`JavaScript, React, Node.js`), Alex (`Full-stack development, React`) and Matthew (`JavaScript, HTML/CSS`) all build web apps. Ask for *"someone to run our cloud servers"* and keyword search finds nothing, yet Kevin (`Docker, Kubernetes, AWS, CI/CD`) is exactly right.

Keyword search matches *spelling*. We need search that matches *meaning*. This is the retrieval half of every RAG (Retrieval-Augmented Generation) system, and the same idea behind "find similar candidates" features in HR tools.

## 2. What you will learn

After this lab you can:

1. Create a **collection** in Chroma DB and store employee records in it.
2. Turn chosen key-value pairs of a record into text and then into **vector embeddings**.
3. Store documents, IDs and **metadata** together in the collection.
4. Run a **similarity search** and read the distance scores.
5. Combine search with **metadata filters** (for example, only Marketing, or 10+ years).
6. Use a local chat model (`gemma3:4b`) to explain the search results: the first step toward **RAG**.
7. Test search code with and without the real models.

## 3. What we build

```
 employee dict --> one text --(embedding model)--> vector --> ChromaDB (in memory)
 {"role": ..., "skills": ...}                                      ^
                                                                   |
 "Python and React skills" --(same model)--> vector ---------------+  find 3 nearest
                                                                   |
                                                    John Doe, Alex Rodriguez, ...
```

```
 top 3 matches + question --> gemma3:4b --> "Michael Brown is the best fit because..."
```

One small script (`solution.py`, heavily commented), a guided `starter.py` with TODOs, and tests. Two local models do two different jobs: **`nomic-embed-text`** turns text into vectors, **`gemma3:4b`** reads the matches and writes a recommendation.

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **Embedding** | A list of numbers (768 here) that captures a text's meaning | GPS coordinates for meaning: similar ideas get nearby coordinates |
| **Embedding model** | The program that makes the numbers (`nomic-embed-text`) | A translator from words to coordinates |
| **Chat model (LLM)** | A model that reads text and writes text (`gemma3:4b`) | A colleague who reads the pages you fetched and answers |
| **RAG** | Retrieve records, paste them into the prompt, let the LLM answer from them | An open-book exam: the student only gets the pages you fetched |
| **Vector database** | Stores vectors and finds the nearest ones quickly | A library shelved by meaning, not alphabet |
| **Collection** | A named bucket of documents in Chroma | A table in a normal database |
| **Document** | The text that gets embedded (one per employee) | The summary card of one book |
| **Metadata** | Labels stored *beside* the vector, usable as filters | Sticky tags on each book: "Marketing", "12 years" |
| **Cosine distance** | `1 - cosine similarity`; 0 = same meaning, bigger = less similar | The angle between two compass needles: same direction = same meaning |
| **HNSW index** | Shortcut structure for fast nearest-neighbour search | A road map with highways, so you do not check every house |

**Golden rule:** documents and queries must be embedded by the **same model**. Mixing models is like comparing GPS coordinates with street addresses.

**Design choice worth discussing:** we embed `role, department, experience, skills, location, employment_type` but **not** `name`. A name says nothing about what a person can do, so it would only add noise. We keep the name as metadata so we can still print it.

## 5. Why this tech stack

| Choice | Alternatives | Why this one |
|---|---|---|
| **ChromaDB** (embedded) | FAISS, Qdrant, pgvector | Runs inside your Python process, no server, friendly API, open source (Apache 2.0) |
| **Ollama + `nomic-embed-text`** (embeddings) | sentence-transformers `all-MiniLM-L6-v2`, OpenAI embeddings | Already running on your machine, one runtime for both models, no PyTorch install, free and private |
| **Ollama + `gemma3:4b`** (chat) | Claude API, larger local models | Small enough for a laptop, free, offline; good enough to summarise 3 records |
| **uv** | pip, poetry | Team rule: fast, reproducible (`uv.lock`). We never use `pip` |
| **pytest** | unittest | Short, readable tests |

**My pick for the whole lab:** Chroma in-memory + Ollama (`nomic-embed-text` + `gemma3:4b`) + uv. Fewest moving parts, so you learn the idea, not the tooling. No FastAPI, React or Docker here on purpose; this lab is about the search itself.

## 6. Files in this folder

| File | Purpose |
|---|---|
| `employee_data.py` | The 15 employee dictionaries (the data, nothing else) |
| `starter.py` | **Your working file**, with 7 `TODO`s |
| `solution.py` | Finished reference, comments explain every step |
| `tests/` | `pytest` checks that run against either file (fake models, so they run anywhere) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Environment definition |

## 7. Tasks

### Task 1 - Set up the environment (uv only, no pip)

```bash
cd 06-chroma-employee-search

# 1. Which Pythons do you have? Use the newest INSTALLED one - do not install a newer one.
pyenv versions
pyenv local 3.13.x          # replace with the newest version listed (rewrites .python-version)

# 2. Install uv once (skip if `uv --version` works)
brew install uv             # macOS;  Windows: winget install astral-sh.uv

# 3. Create the environment from pyproject.toml / uv.lock
uv sync

# 4. Make sure Ollama is running and both models are installed
ollama list                   # should show nomic-embed-text and gemma3:4b
ollama pull nomic-embed-text  # only if missing
ollama pull gemma3:4b         # only if missing
```

`uv sync` is the only Python install command you need. Run everything as `uv run ...`; there is nothing to "activate". Because Ollama runs the models, the Python environment is small (no PyTorch).

> **Check:** `uv run python -c "import chromadb; print(chromadb.__version__)"` prints `1.5.9`.

### Task 2 - Read the data

Open `employee_data.py`. Each employee is a dictionary: keys are column names, values are the row. Which field would you search on first? Which is a number, not text?

### Task 3 - Prepare the text and create the collection

Open `starter.py` and read it top to bottom. Then do:

- **TODO 1:** `employee_to_text()` joins the chosen fields into one string like `Role: Software Engineer. Department: Engineering. Experience: 5 years. Skills: ...`. Labels give the model context; `5 years` is language, `5` is not.
- **TODO 2:** `client.create_collection(...)` with `configuration={"hnsw": {"space": "cosine"}, "embedding_function": ef}`. The embedding function (already created for you: Chroma's `OllamaEmbeddingFunction` pointing at `nomic-embed-text`) is attached to the collection, so Chroma embeds for you on every `add` and `query`.

### Task 4 - Store the employees

- **TODO 3:** IDs. The data already has unique ones (`employee_1` ...). Why must an ID be unique? (How else would you update or delete one record later?)
- **TODO 4:** metadata dicts (`name, role, department, experience, location, employment_type`). Keep `experience` a number.
- **TODO 5:** `collection.add(documents=..., metadatas=..., ids=...)`. This one call embeds 15 texts and builds the index.

Run `uv run python starter.py`. You should see `Number of documents: 15`. (The program stops with `Error: TODO 8` at the very end until you do the bonus in Task 5b; that is expected.)

### Task 5 - Query and show results

- **TODO 6:** `collection.query(query_texts=[query_text], n_results=n_results, where=where)`.
- **TODO 7:** loop with `zip(ids, documents, distances, metadatas)` and build one dict per hit.

Print the raw `results` once and look at it: every field is a **list of lists** (`results["ids"][0]`) because Chroma can answer many queries at once. `[0]` means "the answer to query number 0".

### Task 5b - Let gemma3:4b explain (bonus, RAG)

- **TODO 8:** in `recommend_with_llm()`, build a prompt from the question plus the top-3 records, and call `client.chat(model=CHAT_MODEL, ...)`. Two details matter: the instruction **"Using ONLY the information above"** (keeps the model inside the facts) and a low `temperature` (less creative, fewer invented facts).

This is **RAG** in 10 lines: Chroma retrieves, you paste the results into the prompt, the LLM answers. Try removing the "ONLY" rule and see if the model starts adding details that are not in the records.

### Task 6 - Check the output

```bash
uv run python solution.py        # the reference
uv run python starter.py         # yours
```

Expected **shape** (your exact numbers will differ):

```
Collection created: employee_collection
Collection contents:
Number of documents: 15

Top 3 employees similar to "Looking for software engineers with Python and React skills":
 - <name> (employee_N) | <role>, <department>, <city> | distance: 0.xxxx (similarity 0.xx)
 ...
```

With the real model, expect software engineers (for example John Doe or Alex Rodriguez) at the top for this query. That is the point of the lab: check it, and see whether the order surprises you. The last section prints a short recommendation written by `gemma3:4b`; its wording will differ on every run.

Answer in your own words:

1. Why can a record rank high even when it does not contain every word of your query?
2. Is a distance of 0.3 better or worse than 0.7? Why?
3. Why did we leave `name` out of the embedded text?

### Task 7 - Run the tests

```bash
uv run pytest -v                       # tests solution.py
LAB_MODULE=starter uv run pytest -v    # tests YOUR starter.py (fails until your TODOs are done)
```

Two kinds of tests: **plumbing** tests use a tiny fake embedder and a fake chat client, so they run instantly without Ollama (do we store 15 records? are results sorted? does the filter work? does the prompt contain the matches?). **Meaning** tests (marked `ollama`) use the real `nomic-embed-text` and are skipped if Ollama is not running. Dummy parcels first, real parcels second.

### Experiments (5 min each)

- Change `n_results` to 5 and 15. What happens to the distances at the bottom?
- Query `"someone who can teach and coach others"`, `"remote-friendly data scientist"`, `"budget and campaigns"`. Which results surprise you?
- Remove `"skills"` from `FIELDS_TO_EMBED`. Which queries get worse?
- Add `"name"` to `FIELDS_TO_EMBED`. Does anything improve? Why not?
- Change `"space": "cosine"` to `"l2"`. Do the rankings change? Do the numbers?
- `nomic-embed-text` works best when texts start with `search_document: ` and queries with `search_query: `. Add those prefixes and compare the top 3.
- Change `CHAT_MODEL` to another model you have in Ollama. Does the recommendation improve?
- Add a 16th employee to `employee_data.py` and find them with a query.
- Filter by `{"employment_type": "Part-time"}`, or combine filters: `{"$and": [{"department": "Engineering"}, {"experience": {"$gte": 10}}]}`.

## 8. Common problems

| Symptom | Cause / fix |
|---|---|
| `Cannot reach Ollama` | Ollama is not running: open the app or run `ollama serve` |
| `Model ... is not installed` | `ollama pull nomic-embed-text` / `ollama pull gemma3:4b` |
| First query is slow | Ollama loads the model into memory on first use; later calls are fast |
| `Collection ... already exists` | You used a persistent client and re-ran; delete the collection or use `get_or_create_collection` |
| Error mentioning `hnsw` / `configuration` | Older Chroma; run `uv sync` to get the pinned `1.5.9` |
| Results look random | Documents and query embedded by different models (did you change `EMBED_MODEL` after adding data? Re-run so everything is re-embedded) |
| `NotImplementedError: TODO n` | That TODO in `starter.py` is not done yet |
| Filter returns nothing | Key or value spelled differently from the metadata (`"Marketing"`, not `"marketing"`) |
| Data gone after the script ends | `chromadb.Client()` is in memory by design; use `PersistentClient(path=...)` to keep it |

## 9. Taking this to production

This lab is a learning toy. Here is what changes when real users arrive:

| Area | In this lab | In production |
|---|---|---|
| Storage | In memory, lost on exit | `PersistentClient` or a Chroma server; backups; Qdrant / pgvector at larger scale |
| Data | 15 clean records | Messy HR systems, duplicates, missing fields; a sync job to keep vectors fresh |
| **Privacy** | Fake people | Real employee data is personal data: access control, audit logs, retention rules, legal review (GDPR and local laws) |
| **Fairness** | None | Using similarity to rank people can encode bias (names, locations, gender-coded words). Test it, and keep a human in the decision |
| Embedding model | `nomic-embed-text` on one laptop | Pick by language and domain; benchmark on *your* data; pin the version; a GPU server or hosted API for throughput |
| LLM answers | `gemma3:4b`, trusted blindly | Small models can hallucinate: keep "answer only from the records", show the sources, add evaluation, consider a bigger model |
| Changing the model | N/A | Vectors from different models are incompatible: **re-embed everything** |
| Quality | Eyeballing top 3 | Labelled question set; measure recall@k; add re-ranking or hybrid (keyword + vector) search |
| Updates | Add once | Upserts and deletes by stable IDs (people leave, skills change) |
| Access control | None | Metadata filters per user or tenant; never mix private pools |
| Scale and speed | 15 vectors | Millions of vectors need memory planning, index tuning, batching, caching |
| Ops | Run by hand | API service (FastAPI), health checks (is Ollama up?), logs, latency metrics, these tests in CI |

**Biggest surprise for most teams:** retrieval quality, not the LLM, decides whether the final answer is good. Measure it early.

## 10. Conclusion

You built a librarian for people: employee records become text, text becomes vectors, a vector database stores them, and a question finds the nearest by **meaning**. Filters narrow the shelf first, then similarity ranks what is left. The bonus step already put an LLM on top, which is RAG in miniature; add chunking for long documents and you are close to a real system.

**Next:** do the experiments, then re-read `solution.py` and explain each step to a teammate without looking at the comments.
