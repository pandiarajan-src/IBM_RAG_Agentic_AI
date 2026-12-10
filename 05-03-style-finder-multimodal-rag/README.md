# Lab 11 - Style Finder: Multimodal RAG for Fashion
### gemma3:4b (vision) + nomic-embed-text + ChromaDB + Gradio

**Time:** 45-60 min | **Level:** beginner | **Needs:** a Mac terminal, [pyenv](https://github.com/pyenv/pyenv) with Python 3.14.x, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com). No API key, no cloud, no Docker.

**Verified:** 17 offline tests pass (fake Ollama, Python 3.14.6, `chromadb 1.5`, `gradio 6.33`), and the Gradio page starts. **Not yet confirmed** (the authoring sandbox had no Mac or Ollama): real `gemma3:4b` descriptions and the real similarity scores, so the default `SIMILARITY_THRESHOLD = 0.80` is a starting guess. Step 5 teaches you to tune it. Tell me what scores you see.

---

## 1. Problem statement

A shopper sees an outfit and asks: *"What is this, and where can I buy it?"* A plain LLM can describe the clothes but will **invent** names and prices. A plain database has the real prices but cannot **look at a photo**. We need both: **vision to understand the photo, a database to supply the truth**.

## 2. Objectives - what you will learn

1. Explain **multimodal RAG** (images + text, Retrieval-Augmented Generation).
2. Send a picture to a **vision LLM** (`gemma3:4b`) and get text back.
3. Turn text into **embeddings** (`nomic-embed-text`) and compare them with **cosine similarity**.
4. Store and search vectors in **ChromaDB**.
5. **Augment** a prompt with retrieved facts so the LLM cannot invent prices.
6. Add **safety nets** around an LLM, split code into **modules**, and **test AI code without AI**.
7. Ship it as a **Gradio** web page.

## 3. The solution we build

```
 OFFLINE (once)  build_index.py                      ONLINE (every upload)  app.py
 ----------------------------                        ------------------------------------------
 12 catalog pictures                                 user's picture
   | gemma3:4b writes a caption                        | gemma3:4b writes a caption      (same prompt!)
   | nomic-embed-text -> vector                        | nomic-embed-text -> vector
   v                                                   v
 ChromaDB (12 vectors)  <---- nearest by cosine ---- query
                                  |
                                  v   best outfit id -> catalog.json -> real names, prices, links
                                  v
                       gemma3:4b writes the answer using ONLY those facts
                                  |  score >= 0.80 -> "ITEM DETAILS" (exact)
                                  |  score <  0.80 -> "SIMILAR ITEMS" (honest: not the same)
                                  v
                       + runner-up outfits as "More looks you may like"
```

**How this differs from the original IBM lab:** it used ResNet50 to make *image* vectors, IBM watsonx + Llama 4 Maverick for the LLM, a scraped Taylor Swift dataset, and `pip`. We use `gemma3:4b` to **caption** each image and `nomic-embed-text` to embed the **caption** ("caption-then-embed", because nomic embeds text only). We draw our own practice catalog with Pillow, so there is nothing to scrape or download. Everything runs on your Mac with `uv`.

| File | Role |
|---|---|
| `config.py` | **All settings** (models, threshold, folders). Read first. |
| `step1_see_image.py` | Send one picture to gemma3:4b, print what it sees. |
| `step2_embeddings_by_hand.py` | Cosine similarity by hand, then real embeddings. |
| `starter/image_processor_starter.py` | **Exercise**: 3 TODOs with a built-in self-check. |
| `image_processor.py` | **The vision brain** (picture -> base64 -> caption -> vector -> search). Solution of the exercise. |
| `catalog_store.py` | Loads `catalog.json`, builds the ChromaDB index. |
| `build_index.py` | Run once: indexes the 12 catalog outfits. |
| `step3_find_match.py` | Prints top-3 matches + scores so you can tune the threshold. |
| `llm_service.py` | **The writer**: builds the augmented prompt + safety nets. |
| `helpers.py` | Item lookup, "more looks" section, Markdown cleanup. |
| `app.py` | The pipeline in `process_image()` + the Gradio page. |
| `data/` | `catalog.json` (38 items), 12 outfit pictures, `make_sample_images.py` (the prop department). |
| `examples/` | 3 pictures to try: `test-1`, `test-2` (catalog outfits, new background) and `test-3` (NOT in the catalog). |
| `tests/` | 17 offline tests + 1 that needs real Ollama (auto-skips). |

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **RAG** | Fetch real facts first, then let the LLM write using them | An open-book exam: look it up, then answer |
| **Multimodal** | More than one kind of data (images + text) | A detective using photos *and* witness notes |
| **Vision LLM** | An LLM that accepts pictures | A stylist who can look at a photo and talk |
| **Caption-then-embed** | Describe the picture in words, then embed the words | You can't alphabetize photos, but you can alphabetize captions |
| **Embedding** | A list of numbers (768) that captures meaning | GPS coordinates for meaning |
| **Cosine similarity** | How much two vectors point the same way (1 = same meaning) | Two compasses: do they point the same direction? |
| **Vector database (ChromaDB)** | Stores vectors, finds the nearest fast | A library index card system sorted by meaning |
| **Base64** | Writing a binary file using only letters/digits | Spelling a photo over the phone |
| **Threshold** | Score above which we claim "exact match" | The bouncer's "is this really you?" strictness |
| **Prompt engineering** | Role + facts + steps + format in the prompt | A clear job brief for a new employee |
| **Safety nets** | Check and repair model output in code | A spell-checker after an overconfident typist |
| **Dependency injection / fakes** | Hand parts in, so tests can swap in dummies | Crash-test dummies instead of real drivers |

## 5. Why this tech stack

| Choice | Options considered | Our pick and why |
|---|---|---|
| Vision + text LLM | `gemma3:4b` / `llava` / Claude API | **gemma3:4b**: you asked for it; it sees images, is free, private, runs on a Mac. Trade-off: a 4B model is less precise than big cloud models. |
| Embeddings | `nomic-embed-text` / `bge-m3` | **nomic-embed-text**: you asked for it; small, fast, good quality. It embeds **text only**, hence caption-then-embed. |
| Vector DB | ChromaDB / FAISS / pgvector | **ChromaDB**: open source, no server, saves to a folder, simple Python API. |
| Structured data | `catalog.json` / SQLite | **JSON**: 38 rows, readable by students. SQLite becomes the pick when the catalog grows or needs editing (see Section 10). |
| UI | Gradio / FastAPI + React | **Gradio**: a working page in ~40 lines. FastAPI + React is the production route. |
| Ollama client | `ollama` package / LangChain | **`ollama` package**: fewer layers, so students see exactly what is sent. |
| Packages | `uv` (never `pip`) | **uv**: fast, reproducible via `uv.lock`. |
| Docker | skipped | Ollama on a Mac cannot use the GPU inside Docker; local is faster to learn on. |

## 6. Setup (Mac)

> The original lab used Linux `apt`. On a Mac use **Homebrew** (`brew`).

```bash
cd 11-style-finder-multimodal-rag

# 1. Ollama: install, start, download both models (~3.3 GB + 0.3 GB, one time)
brew install ollama            # or download the app from ollama.com
brew services start ollama     # runs in the background (or: `ollama serve` in another terminal)
ollama pull gemma3:4b
ollama pull nomic-embed-text
ollama list                    # you should see both models

# 2. Python: use the newest 3.14.x you ALREADY have in pyenv (do not install a new one)
pyenv versions                 # note the highest 3.14.x, e.g. 3.14.2
pyenv local 3.14.2             # <- replace with YOUR version; writes .python-version

# 3. Libraries with uv (never pip)
uv sync --python "$(pyenv which python)"
uv run python -V               # must print Python 3.14.x
```

## 7. Hands-on steps

| # | Command | What you learn |
|---|---|---|
| 1 | `uv run python step1_see_image.py` | A picture goes in, **text** comes out. Run twice: wording differs, so we compare by meaning. |
| 2 | `uv run python step2_embeddings_by_hand.py` | Cosine maths, then real vectors: "red dress" ~ "crimson gown", both far from "stock market". |
| 3 | Open `starter/image_processor_starter.py`, fill in the 3 TODOs, run it until you see 3x `PASS` | You write describe / embed / search yourself. Compare with `image_processor.py` afterwards. |
| 4 | `uv run python build_index.py` | Indexes 12 outfits (5-10 min the first time, seconds afterwards thanks to `data/captions.json`). |
| 5 | `uv run python step3_find_match.py` | Top-3 matches + scores. **Tune `SIMILARITY_THRESHOLD`** to sit between the test-1/2 scores and the test-3 scores. |
| 6 | `uv run python app.py` -> open http://127.0.0.1:7860 | Click an example, press **Analyze Style**. Then upload your own photo. |
| 7 | `uv run pytest` | 17 pass, 1 skipped (or 18 pass if Ollama is running). |

> The original lab used port 5000. On a Mac, port 5000 is taken by **AirPlay Receiver**, so we use **7860**.

### Expected result (to check yourself)
- `test-1` -> *White blouse and black trousers* and `test-2` -> *Purple hoodie and grey joggers*, shown with `ITEM DETAILS`.
- `test-3` (orange dress, not in catalog) -> a **lower** score, a "SIMILAR ITEMS" answer that says it is not an exact match.
- Prices and links in the answer always equal `catalog.json`. The model may phrase things differently each run.

### Experiments (once it works)
1. Change `CAPTION_PROMPT` to ask for colors only. Delete `data/captions.json`, rebuild. Do scores get better or worse?
2. Set `SIMILARITY_THRESHOLD` to `0.99`, then `0.1`. What does the app say in each case?
3. Add a 13th outfit: edit `OUTFITS` in `data/make_sample_images.py`, re-run it, then `build_index.py`.
4. Upload a photo of a dog. What happens? (The nearest outfit is still returned. That is a real RAG weakness: see Section 9.)

## 8. Key code to read slowly

1. `image_processor.py` - the whole picture -> vector path in four short methods.
2. `llm_service.py::generate_fashion_response` - the **augmented prompt** and the **safety nets**.
3. `app.py::process_image` - the entire RAG pipeline in ~30 lines.

## 9. Known limits (honest list)

- **Captions vary.** gemma may describe the same picture slightly differently each run; vectors absorb this, but borderline scores can flip.
- **Same-format captions look similar.** All captions share the same structure, so even different outfits can score fairly high. This is why the threshold must be tuned on real numbers.
- **Always returns *something*.** Nearest-neighbour search never says "nothing found". Only the threshold prevents false "exact" claims.
- **Small model.** `gemma3:4b` can miss accessories or mix colors. Try `ollama pull gemma3:12b` and change `LLM_MODEL`.
- **Cartoon mannequins.** The sample catalog is drawn shapes, so descriptions are simple. Real photos make the task harder and more realistic.

## 10. Taking this to production

**Upgrade path** (pick one per row; our pick first):

| Part | Lab version | Production option and why |
|---|---|---|
| API | Python function in Gradio | **FastAPI** `POST /analyze` (our pick): any front end can call it; React for the UI |
| Catalog | `catalog.json` | **SQLite -> Postgres**: edits, prices that change daily, joins |
| Vectors | ChromaDB folder | **ChromaDB server** or **pgvector** (our pick if you already run Postgres: one database for everything) |
| Indexing | Run by hand | A **background job** that re-indexes when products change |
| Models | One laptop's Ollama | **vLLM / hosted API** for GPU throughput |
| Deploy | `uv run` | **Docker** image per service + `docker compose` |

**Challenges you will meet when scaling:**

1. **Latency.** Two LLM calls per request (caption + write) take 10-40 s on a laptop. Fix: smaller images, cache captions by image hash, a faster model, stream the answer, answer asynchronously.
2. **Concurrency.** One Ollama serves one request at a time. Fix: queue + worker pool, or a GPU server with batching.
3. **Catalog drift.** Prices change; stale vectors and stale links. Fix: store only ids in vectors and read prices live from the database (we already do this).
4. **Quality measurement.** "Looks right" does not scale. Build a labelled test set (photo -> correct outfit) and track top-1 accuracy whenever you change a model or prompt.
5. **Threshold calibration.** Re-tune whenever the embedding model or caption prompt changes; add an "out of catalog" class.
6. **Hallucination and refusals.** Keep the safety nets, validate links and prices against the database, log every failure.
7. **Cost and privacy.** Customer photos are personal data: define retention, never log images, consider on-premise models (a reason we chose Ollama).
8. **Index size.** 12 vectors are trivial; millions need approximate-nearest-neighbour tuning, metadata filters (price, category) and sharding.
9. **Model upgrades.** A new embedding model means **re-embedding everything** (vectors from different models are not comparable). Plan a re-index job.
10. **Security.** Limit upload size and file types; an uploaded image can carry text that tries to instruct the model (prompt injection).

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` / "Is Ollama running?" | `brew services start ollama`, check `ollama list` |
| `model "gemma3:4b" not found` | `ollama pull gemma3:4b` (same for `nomic-embed-text`) |
| `The index is empty` | `uv run python build_index.py` |
| First answer takes a minute | Ollama is loading the model into memory; later calls are faster |
| `uv sync` says no Python 3.14 | `pyenv versions` shows none? Ask your lead; do not install a new version unprompted |
| Scores look odd after changing the prompt | Delete `data/captions.json`, delete `chroma_db/`, rebuild |

## 12. Conclusion

You built a complete multimodal RAG pipeline: a vision model **reads** the photo, an embedding model turns the words into **meaning vectors**, ChromaDB **finds** the closest catalog outfit, and the LLM **writes** an answer from real data with safety nets around it. The same pattern powers visual product search, insurance claim triage, and medical-image retrieval. Swap the catalog and the prompts, and it is a different product.

**Next steps:** a Docker + FastAPI version, a labelled evaluation set, hybrid search (metadata filters + vectors), real product photos.
