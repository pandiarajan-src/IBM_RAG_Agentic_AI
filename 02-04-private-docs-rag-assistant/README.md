# Lab 04 - Summarise and Question Private Documents with RAG, LangChain, ChromaDB and a Local LLM

**Time:** 90 minutes | **Level:** beginner-intermediate | **Builds on:** Lab 01 (Ollama basics), Lab 02 (PDF QA bot)
**Verified:** 2026-11-18 with Python 3.13, langchain-core 1.8.2, langchain-ollama 1.1.0, langchain-chroma 1.1.0, chromadb 1.5.9, FastAPI 0.163.2, React 19.3, Vite 8.3 - 73 pytest + 11 vitest tests pass against the Ollama simulator. *Not* run against a real model or `docker build` in the authoring sandbox (no GPU, no Docker daemon): run Steps 3-7 once with a real model and tell me what differs.

---

## 1. Problem statement

It is your first day at Innovatech. Your manager hands you a folder of company policies, handbooks and project notes, and says: *"Read these, and keep them private."*

You cannot paste confidential files into a public chatbot. A plain local chatbot (Lab 01) has never read them, so it **guesses**. And even a PDF bot (Lab 02) cannot answer *"summarise the whole handbook"*, nor *"what can't I do in it?"* (what is "it"?).

We need an assistant that, entirely on your own computer:

1. answers questions **only from your documents** and says *"I don't know"* when they do not say,
2. **remembers the conversation**, so follow-ups work,
3. **summarises a whole document**, not just a few passages,
4. **shows the source text** behind each answer so you can verify it.

## 2. What you will learn

By the end you can:

1. Split documents into chunks, embed them and store them in a vector database (ChromaDB).
2. Build a RAG chain with LangChain (retriever + prompt + LLM) and explain what each part does.
3. Stop hallucination with a grounded prompt, and **prove** it works by comparing prompts.
4. Add conversation memory (condense-then-retrieve) and explain what memory costs.
5. Summarise whole documents with map-reduce, and explain why plain RAG cannot.
6. Choose and swap LLMs, and compare them on the same questions.
7. Wrap it in a FastAPI backend and a React front end, test it without a model, and containerise it.

## 3. What we will build

```
INGEST (once per document)
  file --> Loader --> Splitter --> Embedding model --> ChromaDB  (vectors, on disk)
           Document   chunks       numbers                |
                                                          +--> SQLite (document registry)

ASK (every question)
  question --(+ chat history from SQLite)--> Condense --> Retriever (top-k chunks)
        --> Grounded prompt --> LLM --> answer + sources --> saved to SQLite

SUMMARISE (on demand)
  ALL chunks of one document --> MAP (summarise each) --> REDUCE (merge) --> summary
```

Everything runs locally: Ollama (LLM and embeddings), ChromaDB and SQLite (files in `data/`), FastAPI + React.

### Where this lab comes from

It is the IBM *"Summarize private documents using RAG, LangChain and LLMs"* notebook, rebuilt as a real application. Same ideas, different engine room:

| Notebook section | Here | Why we changed it |
|---|---|---|
| Install `langchain==0.1.16`, `ibm-watsonx-ai`, Hugging Face | `uv sync` with LangChain **1.x**, Ollama | Old pins are a year+ out of date; `RetrievalQA` and `langchain.chains` are legacy |
| Load document (`TextLoader`, `wget`) | `rag/loader.py` + upload endpoint | No download step; also reads PDFs |
| Split (`CharacterTextSplitter`) | `rag/splitter.py` (both splitters, compared in Step 1) | Notebook notes the chunks come out "random" - we show why and fix it |
| Embed + Chroma in memory | `rag/store.py`, persistent ChromaDB | Notebook store vanished on restart |
| LLM from **watsonx.ai** (key, hosted) | `rag/llm.py`, **Ollama** (local, free, private) | Private documents must not leave the machine |
| `RetrievalQA` "stuff" | LCEL chain in `rag/chains.py` | Current LangChain style |
| "Summarise" fails with the first model | Map-reduce `summarize_document` | Real fix, not "try another model" |
| Prompt template, "I don't know" | `rag/prompts.py` (naive vs grounded) | Side-by-side proof |
| `ConversationBufferMemory` | Condense question + SQLite history | Memory that survives restarts |
| `qa()` loop agent | `step7_agent.py` and the web app | Plus a UI |
| Exercises 1-3 | `exercises/` with solutions | Own doc, return sources, other model |

## 4. Tech stack and why

| Choice | Why | Alternatives considered |
|---|---|---|
| **Python 3.13 + uv** | uv is the team standard: one tool for Python versions, venv, locking (`uv.lock`) and running | pip + venv (slower, no lock file) |
| **LangChain 1.x** (MIT) - `langchain-core`, `-text-splitters`, `-ollama`, `-chroma` | Standard interfaces (`Document`, `Retriever`, `Runnable`) make every part swappable; we install only four small packages | LlamaIndex (more batteries, more magic), plain Python (re-invents the interfaces) |
| **Ollama** (MIT) with **gemma3:4b** (Apache-2.0, 1.5 GB) and **nomic-embed-text** (Apache-2.0) | Free, offline, no API key; documents never leave the laptop; permissive licences are safe to ship | `llama3.2` (Llama licence, not MIT/Apache), Claude API (better answers, costs money, data leaves the machine - see PRODUCTION.md) |
| **ChromaDB** (Apache-2.0), embedded | Team default vector DB; runs in-process and saves to a folder | FAISS (no metadata filtering), pgvector / Qdrant (for scale) |
| **SQLite** | Team default; registry + chat memory in one file, nothing to install | PostgreSQL (when you have many users) |
| **FastAPI** (MIT) | Team default; typed requests, automatic `/docs` page, easy to test | Flask (no built-in validation) |
| **React + Vite** (MIT) | Team default front end; Vite gives a fast dev server | Gradio (Labs 01-02: faster for prototypes, less control) |
| **pypdf** (BSD) | Small, pure Python PDF text extraction | Docling / PyMuPDF (better on tables and scans, heavier) |
| **pytest** + fake Ollama, **vitest** | Tests run in seconds with no model or GPU | Mocking LangChain objects (hides HTTP and streaming bugs) |
| **Docker Compose** | Same environment on every laptop | Bare venv |

> **Model choice:** a 2B model is fast on any laptop but easily confused. It is a good *teaching* model: its mistakes make the lessons visible. For better answers try `qwen2.5:7b` (Apache-2.0) or `granite3.3:8b` (Apache-2.0, 4.9 GB). Exercise 3 compares them.

## 5. Concepts, with analogies

The big picture is an **open-book exam**: the model may not answer from memory; it must find the right pages first.

| Concept | Analogy | In one line |
|---|---|---|
| **RAG** (retrieval-augmented generation) | Open-book exam | Fetch relevant text first, then let the LLM answer using only that text |
| **Document / loader** | Mailroom clerk + sticky note | Text plus metadata (where it came from) |
| **Chunk / splitter** | Cutting a manual into index cards | Small pieces are easier to match and fit the model's context window |
| **Chunk overlap** | Repeating the last line on the next card | A sentence cut at the border is not lost |
| **Embedding** | GPS coordinates for meaning | Text becomes numbers; similar meanings land close together |
| **Vector database** | A map that answers "what is nearest?" | ChromaDB stores the coordinates and finds neighbours fast |
| **Retriever / top-k** | A librarian bringing k books | Too few: answer missing. Too many: noise and slow |
| **Prompt template** | An exam paper with blanks | Fixed rules + `{context}` + `{question}` |
| **Hallucination** | A student bluffing on an exam | Confident, fluent and wrong |
| **Grounding** | "Leave blank if you don't know" | An escape hatch plus "use only the context" |
| **Temperature** | A dice | 0 = always the safest word (facts); high = adventurous |
| **LCEL `a \| b \| c`** | An assembly line | Output of each station feeds the next; swap any station |
| **Conversation memory** | Receptionist's notepad | Past turns are replayed - which costs tokens |
| **Condense-then-retrieve** | Spelling out "it" before searching | The LLM rewrites a follow-up into a standalone question |
| **Map-reduce summary** | Interns summarise chapters, a manager merges | Reads every chunk; costs one call each |
| **Idempotent ingest** | A coat-check ticket | The same file is never stored twice |
| **CORS** | A bouncer's guest list | Which web pages may call the API from a browser |

## 6. Setup (10 min)

Prerequisites: [uv](https://docs.astral.sh/uv/), [pyenv](https://github.com/pyenv/pyenv), [Ollama](https://ollama.com/download), Node 22+ (only for the React UI), Docker (optional).

```bash
cd 04-private-docs-rag-assistant

# 1. Python: use the newest version ALREADY installed. Do not install a new one.
pyenv versions                     # e.g. 3.12.9, 3.13.7  -> pick the highest
pyenv local 3.13.7                 # replace with YOUR highest; writes .python-version

# 2. Dependencies, exactly as locked in uv.lock (never use pip in this lab)
uv sync --python "$(pyenv which python)"

# 3. Models (one-time, about 1.8 GB total)
ollama pull gemma3:4b          # chat model, Apache-2.0
ollama pull nomic-embed-text       # embedding model

# 4. Check
uv run pytest -q                   # 73 tests, ~1 minute, no model needed
```

**No model yet, or a slow download?** Use the simulator so you are never blocked. It matches words instead of thinking, but every step runs:

```bash
uv run python tests/fake_ollama.py &              # fake Ollama on :11435
export OLLAMA_HOST=http://127.0.0.1:11435
```

Everything is configurable with environment variables (see `.env.example`): `OLLAMA_MODEL`, `RAG_CHUNK_SIZE`, `RAG_TOP_K`, ...

## 7. Lab steps

Each step is one runnable script with a header comment explaining the idea. **Run it, read the output, then read the code** - the comments are the lesson. Reusable code lives in `rag/`; read it in this order: `config → prompts → loader → splitter → db → store → ingest → llm → chains`.

### Step 1 - Load and split (10 min, no Ollama)

```bash
uv run python step1_load_split.py
RAG_CHUNK_SIZE=200 RAG_CHUNK_OVERLAP=0 uv run python step1_load_split.py
```

1. The loader returns one `Document` with the file text and `{"source": ...}` metadata.
2. Compare the two splitters: `character` (the notebook's) can produce chunks larger than the limit; `recursive` (our default) respects it. This is the notebook's "splitting happens randomly" issue.
3. Compare the END of one chunk with the START of the next: that repeat is the overlap.

**Try it:** run the script on your own `.txt` or `.pdf`. Does any chunk end mid-thought?

### Step 2 - Embed and store (10 min)

```bash
uv run python step2_embed_store.py
```

1. A sentence becomes 768 numbers. *"Can I smoke in the car?"* scores much closer to *"Smoking is not permitted in company vehicles"* than to an unrelated sentence, though they share few words.
2. The sample is stored in `data/chroma/` and registered in `data/rag.db`.
3. Run it again: `already_loaded`. Find the fingerprint logic in `rag/ingest.py`.

### Step 3 - Retrieve and answer (10 min)

```bash
uv run python step3_retrieve_qa.py
uv run python step3_retrieve_qa.py "What is the termination notice period?"
```

1. **A:** the librarian returns k chunks with distances (0 = same meaning). A retriever *always* returns k chunks, relevant or not - distance tells you which.
2. **B:** the full chain answers *"what is mobile policy?"* well. Read `build_rag_chain` in `rag/chains.py` (retriever → format → prompt → LLM → parser).
3. **C:** *"Can you summarize the document?"* retrieves only k of the ~12 chunks, so the "summary" covers a fraction. This is the notebook's failed summary - and it is **not** the model's fault.

**Try it:** `RAG_TOP_K=1` then `RAG_TOP_K=8` and ask a two-part question.

### Step 4 - Prompts: stop the bluffing (8 min)

```bash
uv run python step4_prompt_grounding.py
```

The document says nothing about eating in vehicles. Compare the **naive** prompt (no escape hatch) with the **grounded** one. Read `rag/prompts.py`: the only difference is two sentences, and they change the behaviour.

**Try it:** edit `GROUNDED_PROMPT`, delete "Use ONLY...", rerun. Put it back.

### Step 5 - Conversation memory (8 min)

```bash
uv run python step5_memory.py
```

*"Where can I do it?"* alone searches for nothing useful. With history, the LLM rewrites it to a standalone question (printed in the output) and retrieval works. Read `condense_question` and `chat` in `rag/chains.py`; history lives in the SQLite `messages` table, so it survives restarts.

### Step 6 - Summarise a whole document (10 min)

```bash
uv run python step6_summarize.py
uv run python step6_summarize.py --model qwen2.5:7b      # after: ollama pull qwen2.5:7b
```

Compare **plain RAG** with **map-reduce** (summarise each chunk, then merge). Note how many policies each summary mentions, and how long map-reduce takes. Read `summarize_document`: it also handles documents so long that the mini-summaries do not fit one prompt (it keeps merging in rounds).

### Step 7 - The terminal agent (5 min)

```bash
uv run python step7_agent.py
```

Ask *"What is the smoking policy?"*, then *"Can you list all points of it?"*, then `/sources`, `/summary`, `bye`. This is the notebook's `qa()` loop, reusing everything above.

### Step 8 - The web app (15 min)

Two terminals (development mode, hot reload):

```bash
# terminal 1 - backend
uv run uvicorn main:app --reload                  # http://localhost:8000/docs  <- try every endpoint

# terminal 2 - frontend
cd frontend && npm install && npm run dev         # http://localhost:5173
```

1. Click **Load sample documents**, then **Summarise** (a minute with a real model).
2. Ask *"What is the mobile phone policy?"*, then *"Can I eat in company vehicles?"* Open **Sources** under each answer.
3. Untick **Grounded answers** and ask the eating question again. Re-tick it.
4. Ask a follow-up (*"What am I not allowed to do while driving?"*). The grey "Searched for..." line shows the rewritten question.
5. Switch the **Model** dropdown between two models for the same question.
6. Open `http://localhost:8000/docs`, find `POST /api/ask`, and call it by hand.

Read in this order: `main.py` (endpoints, validation, error mapping) → `frontend/src/api.js` → `App.jsx` → `components/ChatPanel.jsx`.

### Step 9 - Tests (5 min)

```bash
uv run pytest -v                  # backend: 73 tests
cd frontend && npm test           # frontend: 11 tests
```

`tests/fake_ollama.py` is a *flight simulator* for the Ollama API: embeddings are word counts and "answers" are the best-matching sentence. It is crude but makes every pipeline test meaningful with no model. `tests/test_steps.py` runs every step script and exercise solution as a student would, so **the lessons cannot silently break**.

**Try it:** break something (e.g. delete "Use ONLY" from the grounded prompt) and watch which test fails.

### Step 10 - Docker (5 min)

```bash
docker compose up --build         # http://localhost:8000
```

One image serves API and UI (multi-stage build). Ollama stays on your computer. ChromaDB and SQLite live in the `rag_data` volume. Linux: start Ollama with `OLLAMA_HOST=0.0.0.0 ollama serve`.

## 8. Exercises

Three exercises from the notebook, in `exercises/README.md` (solutions in `exercises/solutions/`):

1. **Work on your own document** - ingest a second document and question it.
2. **Return the source** - make the LCEL chain return the exact chunks used.
3. **Use another LLM** - compare models on the same questions.

## 9. Folder map

```
04-private-docs-rag-assistant/
  README.md  PRODUCTION.md          this guide, and taking it to production
  step1..step7_*.py                 one concept per script
  main.py                           FastAPI app (step 8)
  rag/                              the engine: config, prompts, loader, splitter, db, store, ingest, llm, chains
  frontend/                         React + Vite UI (src/, tests, package.json)
  samples/                          Innovatech policies (fictional, 9 policies)
  exercises/                        README, practice document, solutions
  tests/                            pytest suite + fake Ollama
  pyproject.toml  uv.lock           dependencies, locked
  Dockerfile  docker-compose.yml  .env.example
  data/                             ChromaDB + SQLite (created at run time)
```

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| "Cannot reach Ollama" | Start the Ollama app or `ollama serve`; check `OLLAMA_HOST` |
| "A model is not installed" | `ollama pull gemma3:4b` and `ollama pull nomic-embed-text` |
| Re-uploaded a changed file, nothing changed | Same bytes = "already loaded". Remove it first, or change a character |
| Summary takes minutes | One model call per chunk. Use a smaller model or bigger chunks (`RAG_CHUNK_SIZE=1000`) |
| Answers ignore the document | Raise `RAG_TOP_K`, or try a bigger model; a 2B model is easily confused |
| `uv sync` picks the wrong Python | `uv sync --python "$(pyenv which python)"` |
| Port 8000 already in use | `uv run uvicorn main:app --port 8001` and update `vite.config.js` proxy |

## 11. Conclusion

You built a private, local assistant and learned *why* each part exists:

- **RAG** keeps the model honest by putting the right pages on its desk.
- **Chunking, embeddings and top-k** decide whether the right pages are found: most "bad AI answers" are retrieval failures, not model failures.
- **Prompts** are cheap and powerful: two sentences turned a bluffer into a student who says "I don't know".
- **Memory** is a rewrite step plus a database table, and it has a cost.
- **Summaries** need the whole document, so they need map-reduce, not retrieval.
- **Tests and a simulator** let you change AI code with confidence.

Next: read `PRODUCTION.md` - what breaks when 500 employees and 50,000 documents arrive - then do the stretch goals in `exercises/README.md`.
