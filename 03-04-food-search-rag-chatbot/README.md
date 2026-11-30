# Lab 07 - Interactive Food Search and RAG Chatbot (ChromaDB + Ollama)

**Time:** 60-90 min | **Level:** intermediate | **Needs:** Python, a terminal, [Ollama](https://ollama.com) running locally with `gemma3:4b` and `nomic-embed-text`. No API key, no GPU requirement, no cloud.

**Verified (2026-11-29):** `chromadb 1.5.9`, Python 3.13, uv. 31 tests pass offline (fake embedder + fake LLM). 2 "meaning" tests are **skipped** because the authoring sandbox had no Ollama; the real `nomic-embed-text` / `gemma3:4b` runs and the real `FoodDataSet.json` (download was blocked there) are **not yet confirmed**. The code reads the dataset defensively (lists, nested dicts, "45g" strings all handled). Run Section 8 and tell me if anything differs.

---

## 1. Problem statement

You run a food-delivery startup. Customers type things like *"something light and vegetarian"* or *"Italian under 500 calories"*. A keyword search (`name LIKE '%light%'`) finds nothing: no dish is *named* "light". Worse, a plain chatbot (an LLM with no menu) will happily **invent** dishes you do not sell.

We need (1) search that understands **meaning**, (2) exact **filters** (cuisine, calories, ingredient), and (3) a chatbot that talks naturally but only recommends **real** dishes from our data.

## 2. What you will learn

1. Build an **interactive CLI** with `input()` / `print()` - no web framework.
2. Turn dictionaries (with lists and nested dicts) into **text** and **metadata**.
3. Create a Chroma collection and run **similarity search** with a score.
4. Combine similarity with **filters**: cuisine, max calories, ingredient.
5. Do **CRUD** on a vector database and see search results change immediately.
6. Build a **RAG** chatbot: retrieve foods, put them in the prompt, let `gemma3:4b` answer.
7. Compare **plain search results vs. AI-enhanced answers**.
8. Test AI code **without** AI (fake embedder, fake LLM).

## 3. What we build

```
                           food_core.py  (the shared "kitchen")
 FoodDataSet.json --> text + metadata --(nomic-embed-text via Ollama)--> ChromaDB (in memory)
                                                                             ^
        cli_search.py  ---- search / filter / add / update / delete ---------+
                                                                             |
        rag_chatbot.py:  question --> parse filters --> Chroma top-3 --------+
                              |                                  |
                              +---- prompt = rules + history + foods + question
                                                   |
                                          gemma3:4b (Ollama)  --> friendly answer
```

| File | Role |
|---|---|
| `food_core.py` | Load data, build text/metadata, create collection, `search_foods`, CRUD, numpy score check |
| `cli_search.py` | Interactive menu (thin: only asks and prints) |
| `rag_chatbot.py` | The RAG chatbot (retrieve -> augment -> generate) |
| `download_data.py` | Downloads the real dataset into `data/` |
| `data/sample_food_data.json` | 20 foods, same layout - used when the real file is absent |
| `tests/` | `test_search.py` (search, filters, CRUD, CLI), `test_chatbot.py` (RAG with a fake LLM) |

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **Embedding** | List of numbers (768 here) capturing a text's meaning | GPS coordinates for meaning |
| **Vector database** | Stores vectors, finds nearest ones fast | A library shelved by meaning, not alphabet |
| **Collection** | Named bucket in Chroma | A table |
| **Metadata** | Exact labels stored beside the vector (cuisine, calories) | Sticky tags on a book's spine |
| **Cosine similarity** | Angle between two vectors; 1 = same meaning. Chroma returns *distance* = 1 - similarity | Two compass needles pointing the same way |
| **Pre-filter vs post-filter** | Pre: Chroma skips non-matching items before comparing. Post: we search first, then throw away misses | Pre: only open the Italian shelf. Post: grab 15 books, discard the non-Italian ones |
| **CRUD** | Create, Read, Update, Delete | Add, look up, rewrite and remove a menu card |
| **LLM** | Model that writes text | A brilliant student who never saw *your* menu |
| **RAG** | Retrieve facts -> paste into prompt -> generate | An exam where the student may bring one page of notes, picked by a fast librarian |
| **Hallucination** | LLM inventing facts | The student confidently answering from imagination |
| **System prompt** | Rules given before the chat | A job description |
| **Dependency injection** (`llm=` parameter) | Pass the AI in as an argument | A stand-in actor during rehearsal, so tests need no real AI |

**Golden rule:** documents and questions must be embedded by the **same model**. Mixing models is like comparing GPS coordinates with street addresses.

**Design choices worth discussing**
- We embed name, description, cuisine, method, ingredients, benefits and features. We do **not** embed calories: numbers are a weak signal for a text model, so calories are *metadata* with an exact `<=` filter.
- Cuisine and calories use Chroma's **pre-filter**. Ingredients use a **post-filter** because Chroma metadata filters cannot look *inside* a string.

## 5. Why this tech stack

| Choice | Alternatives | Why this one |
|---|---|---|
| **ChromaDB** | FAISS, Qdrant, pgvector | Simplest API for learning; runs inside your process; filters built in |
| **Ollama `nomic-embed-text`** (embeddings) | `sentence-transformers` MiniLM, OpenAI embeddings | Already in your Ollama: one tool for chat *and* embeddings, no extra ~90 MB download, no key. Strong open model (768 dims) |
| **Ollama `gemma3:4b`** (chat) | `llama3.2`, Claude API | Runs on a laptop, free, private, fully offline. **Pick:** gemma3:4b. Swap to Claude API when you need higher quality |
| **numpy** | plain Python lists | We compute cosine similarity by hand once, to demystify the score |
| **CLI only** | FastAPI + React | Lab goal is the retrieval and RAG logic; a UI would hide it. Production path in Section 10 |
| **uv** | pip, poetry | One fast tool for Python, venv and lockfile |
| **No Docker here** | Compose | Ollama needs your machine's GPU/CPU directly and the lab is a terminal app; adding containers would add steps, not learning |

## 6. Setup

```bash
# 1) Python: use the newest version you already have (do not install a new one)
pyenv versions                       # e.g. 3.12.4, 3.13.1  -> pick the highest
uv python pin 3.13                   # replace with your highest installed version

# 2) Libraries (never use pip in this lab)
uv sync

# 3) Models (skip what you already have; check with `ollama list`)
ollama pull gemma3:4b
ollama pull nomic-embed-text

# 4) Data (optional - without it the lab uses the 20-food sample)
uv run python download_data.py       # or: wget <URL in download_data.py> -P data/
```

## 7. The tasks

### Task 1 - Read the kitchen (15 min)
Open `food_core.py` and read it top to bottom. For each function, say out loud which of the five steps it belongs to (LOAD, PREPARE, STORE, SEARCH, CRUD). Then answer:
- Why is `calories` metadata but not part of the embedded text?
- Why does `build_collection` store `raw_json` in the metadata?

### Task 2 - Interactive search (15 min)
```bash
uv run python cli_search.py
```
1. Menu **1**: search `something sweet to finish dinner`, then `light vegetarian lunch`. Notice no dish contains those exact words.
2. Menu **2**: query `hearty dinner`, cuisine `indian`, max calories `400`, then add ingredient `chicken`.
3. Menu **3**: "find similar" to Apple Pie (use the id).
4. Menu **4**: add your own dish, then search for it. Menu **5**: change its calories. Menu **6**: delete it and confirm it vanishes.
5. Menu **7**: compare Chroma's score with numpy's - they match, because the score *is* cosine similarity.

### Task 3 - Talk to the RAG chatbot (15 min)
```bash
uv run python rag_chatbot.py
```
Try, in order: `a light vegetarian lunch` -> `Italian dishes under 500 calories` -> `something cheaper?` (follow-up uses history) -> `do you have sushi with pineapple?` (watch it refuse to invent). Each answer is preceded by **[Plain search]** hits so you can compare raw retrieval with the AI-written answer. Type `reset` to clear memory.

### Task 4 - Experiments (20 min, pick two)
1. In `rag_chatbot.py` change `TOP_K` from 3 to 1, then 8. How do answers change?
2. Delete rule 1 from `SYSTEM_PROMPT`. Does the bot start inventing dishes?
3. In `food_core.py` remove `Ingredients` from `food_to_text`. Which searches get worse?
4. `nomic-embed-text` works best with prefixes: embed documents as `"search_document: " + text` and questions as `"search_query: " + text`. Try it with a wrapper embedding function. Is ranking better?
5. Extend `parse_query` to understand "high protein" (add a `min_protein` filter on `protein_g`).

### Task 5 - Run the tests (10 min)
```bash
uv run pytest                 # fast, offline: fake embedder + fake LLM
uv run pytest -m model        # real nomic-embed-text meaning tests (needs Ollama)
```
Read `tests/conftest.py` first: it explains why we test with *fakes* and with the *real thing*.

## 8. Expected results

- `uv run pytest`: **31 passed**, plus 2 more when Ollama is running.
- Search `plant-based chickpea curry` puts **Chana Masala** at the top (sample data).
- `Italian dishes under 500 calories` shows only Italian items with <= 500 kcal (in the sample: Tiramisu and nothing else cheap - an honest "few matches" is correct).
- If Ollama is not running both programs print how to start it instead of a traceback.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| "Ollama is not running, or 'nomic-embed-text' is missing" | Start the Ollama app (or `ollama serve`), then `ollama pull nomic-embed-text` |
| Chatbot prints "SEARCH-ONLY mode" | `ollama pull gemma3:4b` (the name has a **3**: `gemma3`) |
| First start takes a few seconds | The program embeds every food at startup (one Ollama call each) - normal |
| Search returns fewer than 5 results | A filter is too strict; remove one |
| Old result after editing code | The database is in memory and rebuilt at each start; restart the program |

## 10. Taking this to production

**Target shape:** React UI -> **FastAPI** (`/search`, `/chat`, `/foods` CRUD) -> Chroma server or `PersistentClient` -> Ollama/vLLM (or Claude API). Put each in Docker Compose; keep SQLite for users and chat logs.

| Step | What changes |
|---|---|
| Persistence | `chromadb.PersistentClient(path="./db")` or a Chroma server; embed **once** and only re-embed changed foods (we re-embed everything at startup today) |
| API | Wrap `search_foods` and `chat_once` in FastAPI; the CLI code is already thin, so this is mostly copy-and-route |
| Streaming | `ollama.chat(..., stream=True)` so users see words appear |
| Query understanding | Replace regex `parse_query` with an LLM call returning JSON filters |
| Quality | Hybrid search (keywords + vectors), re-ranking, `search_document:` / `search_query:` prefixes for nomic |

**Challenges you will meet when scaling**
1. **Embedding cost and latency:** thousands of foods x one HTTP call each. Batch, cache, run embedding offline.
2. **Model changes:** a new embedding model means **re-embedding everything**; vectors from different models cannot mix. Version your collections.
3. **Stale data:** update/delete must stay in sync with your source-of-truth database.
4. **Filter performance:** post-filtering (our ingredient filter) wastes work at scale; promote filterable facts to proper metadata fields.
5. **Concurrency:** one local 4B model serves a few users; use a GPU server, queue, or hosted API.
6. **Hallucination and safety:** keep the "only use CONTEXT" rule, log answers, and **never** present allergy or medical claims as facts from an LLM.
7. **Evaluation:** build a list of questions with expected dishes and track hit-rate (the tests are the seed of that).
8. **Observability and cost:** log retrieved items, latency per step, token counts.

## 11. Conclusion

Search by **meaning** found dishes without matching words; **filters** added exact control; **RAG** let an LLM talk naturally while staying inside your menu. The same three layers (embed, retrieve with filters, generate from retrieved facts) power most "chat with your data" products. Next lab ideas: wrap this in FastAPI + React, add re-ranking, or evaluate retrieval quality with a test set.
