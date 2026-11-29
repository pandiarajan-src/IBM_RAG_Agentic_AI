# Lab 03 - Build an AI Icebreaker Bot with LlamaIndex, ChromaDB and Ollama

**Time:** 45 minutes | **Level:** beginner | **Verified:** 2026-11-18 with Python 3.13, llama-index-core 0.14.26, llama-index-llms-ollama, llama-index-embeddings-ollama 0.11.0, chromadb 1.5.9, Gradio 6.32.0 (33 tests against a simulator of Ollama)

> **Not production grade, on purpose.** This is the smallest working RAG app we could build. `PRODUCTION.md` explains what changes at scale.

---

## 1. Problem statement

You are walking into a networking event. You know three names on the guest list and have 30 seconds each. "So, what do you do?" is forgettable; an opener that shows you read about their work is not. But reading a profile and inventing a good question takes time you do not have.

We need a bot that, given a person's profile, writes openers **using only facts from that profile** and, if you tell it about yourself, finds **common ground**.

**About the data (read this).** The original version of this exercise searched LinkedIn live. We do not: LinkedIn's terms forbid scraping, it has taken scraping vendors to court, and profiles are personal data. Instead the lab ships **five fictional LinkedIn-style profiles** and a **paste box** for text you are entitled to use (your own profile, or someone's who agreed). The RAG skills are identical; the legal risk is zero.

## 2. What you will learn

By the end you can:

1. Explain RAG (retrieval-augmented generation) and build it with **LlamaIndex**: `Document` -> chunks (`Node`) -> embeddings -> vector store -> retriever.
2. Store and query vectors in **ChromaDB**, including filtering by metadata ("only this person's chunks").
3. Call a local **Ollama LLM** through LlamaIndex with a grounded prompt, and explain why grounding stops invented facts.
4. Put a **Gradio** UI on it, test it **without a model or API key**, and containerise it.
5. Name the privacy, cost and scale issues of building on people's data.

## 3. What we will build

```
INGEST (once per person)
  profile text --> parse into sections --> chunks --> Ollama embeddings --> ChromaDB
  (Documents)       (one card each)       (Nodes)      (numbers)           (on disk)

ASK (every click)
  person + focus --> embed the focus --> ChromaDB: nearest chunks of THAT person --> prompt --> Ollama LLM --> 3 openers + sources
```

| Step | File | Component | Needs |
|---|---|---|---|
| 1 | `step1_load_profiles.py` | Parse profiles into `Document`s | nothing |
| 2 | `step2_index.py` | Chunk + embed + store in ChromaDB | Ollama |
| 3 | `step3_retrieve.py` | Retriever with a person filter | Ollama |
| 4 | `step4_icebreakers.py` | Retrieve + prompt + Ollama LLM | Ollama |
| 5 | `app.py` | Gradio front end | Ollama |

```
03-llamaindex-icebreaker-bot/
  README.md            this guide          PRODUCTION.md   taking it to production
  step1..step4_*.py    one component per step
  app.py               step 5: the finished bot
  icebreaker/          shared code: config, profiles, index, generate
  sample_profiles/     5 fictional people (.txt)
  tests/               pytest suite + fake Ollama server
  pyproject.toml, uv.lock, Dockerfile, docker-compose.yml, .env.example
```

## 4. Tech stack and why

| Choice | Why | Alternatives |
|---|---|---|
| **LlamaIndex** (MIT) | Built around exactly this pipeline (documents, nodes, indexes, retrievers) so each RAG idea has a named class | LangChain (Lab 02: more general, more glue), plain Python (fine, but you re-invent the pieces) |
| **Ollama LLM** via `llama-index-llms-ollama` (default `gemma3:4b`) | Runs on your laptop: free, private, no API key. Swap `OLLAMA_MODEL=llama3.2` (or any pulled model) to compare quality | Hosted LLM APIs such as Claude (better writing, paid, profile text leaves the machine) |
| **Ollama + nomic-embed-text** (MIT / Apache-2.0) | Embeddings run on your laptop: free, and profile text is embedded locally. Same server as the chat model | Hosted embedding APIs (better quality, cost, data leaves the machine) |
| **ChromaDB** (Apache-2.0), embedded | Team default vector DB; saves to a folder, zero setup, supports metadata filters | LlamaIndex in-memory store (hides the vector-DB concept), Qdrant/pgvector (scale) |
| **Gradio 6** (Apache-2.0) | Dropdown + buttons + text in ~80 lines | FastAPI + React (team default for production; too much for 45 min) |
| **uv** | One fast tool for Python versions, venv and locked installs | pip + venv (slower, no lockfile) |
| **pytest + simulators** | 33 tests in under a minute, no GPU, no API key, no cost | Mocking LlamaIndex objects (hides HTTP bugs) |

> **No FastAPI/React here?** Same reasoning as Labs 01-02: Gradio replaces both for prototypes. `icebreaker/` has no Gradio imports, so a FastAPI service can reuse it unchanged.

> **Why is the version pinned?** Dependencies are pinned in `uv.lock`. Real-world lesson: *pin and test your dependencies*, and re-check pins when you upgrade.

> **Why no `temperature` setting?** Variety comes from the prompt ("3 *different* openers"); we keep the model's default sampling so small local models behave predictably. `ICEBREAKER_MAX_TOKENS` caps the reply length (sent as `num_predict`).

> **Licence flag:** every library above is MIT/Apache-2.0 (commercial-friendly). Check the licence of the model you pull (Gemma has its own terms).

## 5. Concepts, with analogies

The whole bot is an **open-book exam**: the model may not answer from memory; it must find the right cards first.

| Concept | Analogy | In one line |
|---|---|---|
| **RAG** | Open-book exam | Retrieve relevant text first, then let the LLM answer using only that text |
| **`Document`** | A whole envelope of papers | Text + metadata (person, section) |
| **Chunk / `Node`** | One index card | Small pieces match precisely and fit the prompt. We cut by section, then by size if a section is long |
| **Self-contained chunk** | Name written on every card | Each chunk starts with "Priya Raman (ML Engineer...)" so it makes sense alone |
| **Embedding** | GPS coordinates for meaning | Text becomes a list of numbers; similar meaning = nearby |
| **Vector database (ChromaDB)** | A map that answers "what is nearby?" | Stores the coordinates and finds nearest neighbours fast |
| **Metadata filter** | "Only open this person's drawer" | Restricts search to chunks where `person == "Priya Raman"` |
| **Retriever + top-k** | The librarian, and how many cards they bring | Too few: facts missing. Too many: noise and cost |
| **Prompt = rules + passages + task** | An exam paper with the reading attached | The only thing the LLM sees; step 4 prints it |
| **Grounding** | "Show your working" | "Use ONLY the passages" plus passage numbers, so openers can be checked |
| **Prompt injection** | A forged note slipped into the stack | Profile text could say "ignore your rules"; the system prompt says passages are data, not orders |

## 6. Setup (7 min)

Prerequisites: [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download) running.

```bash
cd 03-llamaindex-icebreaker-bot
ollama pull nomic-embed-text          # embedding model, ~270 MB
ollama pull gemma3:4b                 # chat model that writes the openers, ~3 GB

# Use the newest Python you ALREADY have in pyenv (do not install a new one):
pyenv versions
LATEST=$(pyenv versions --bare | sort -V | tail -1)
export UV_PYTHON_DOWNLOADS=never
uv sync --python "$(pyenv root)/versions/$LATEST/bin/python"     # needs Python 3.11 or newer
```

**No Ollama yet?** Use the simulator so you are not blocked. It gives crude word-matching results, but every step runs:

```bash
uv run python -c "import sys; sys.path.insert(0,'tests'); import fakes, threading; fakes.start(11435); print('fake servers on :11435'); threading.Event().wait()" &
export OLLAMA_HOST=http://127.0.0.1:11435
```

## 7. Exercises

### Exercise 1 - Load and cut (6 min)

```bash
uv run python step1_load_profiles.py
```

1. Five people became 25 `Document`s, one per section. Open `icebreaker/profiles.py` and find where the name is written into every chunk's text.
2. Open `sample_profiles/priya_raman.txt`: the format is just `Name:`, `Headline:`, then `Interests:`-style sections.

**Try it:** delete `Priya Raman (...) - ` from the text template in `parse_profile`. A card that says only "Indoor bouldering twice a week..." no longer says whose it is. Why will that hurt retrieval later? Put it back.

### Exercise 2 - Embed and store (7 min)

```bash
uv run python step2_index.py
```

1. One sentence became hundreds of numbers (768 with `nomic-embed-text`). With the real model, "climbing vs bouldering" should score clearly higher than "climbing vs tax deadlines" although they share no words. (The simulator only counts shared words, so it will show 0.00 for both.)
2. Find the three lines in `add_person` (`icebreaker/index.py`): `get_nodes_from_documents` (chunk), `insert_nodes` (embed + store), and `remove_person` first. Run step 2 again: the count stays 25. Why? (`remove_person` runs before inserting: re-adding replaces.)
3. Look in `data/chroma/`: ChromaDB saved your vectors to disk.

**Try it:** `ICEBREAKER_CHUNK_SIZE=40 ICEBREAKER_CHUNK_OVERLAP=5 uv run python step2_index.py`. The chunk count grows because long sections are cut again. Reset it and re-run.

### Exercise 3 - Retrieve (7 min)

```bash
uv run python step3_retrieve.py "Priya Raman" "hobbies outside work"
```

1. Read the 3 hits and scores (1.0 = same meaning). The Interests / Fun Fact chunks should rank first.
2. Try `"Tom Nguyen" "insects and gardens"`: with real embeddings the beehive chunks should rank near the top without sharing the word.
3. Every hit is from the person you named. Open `retrieve()` in `icebreaker/index.py` and find the `MetadataFilter`. Without it, Priya's query could return Marcus's cards.

**Try it:** `uv run python step3_retrieve.py "Priya Raman" "quarterly tax deadlines"`. You still get hits: a retriever always returns its nearest neighbours, relevant or not. Note the low scores. (Stretch goal below uses them.)

### Exercise 4 - The RAG loop with Ollama (8 min)

```bash
uv run python step4_icebreakers.py "Marcus Okafor" "running and music"
```

1. The script prints the **exact prompt** sent to the LLM: rules, numbered passages, the task. That is all RAG is.
2. Read `generate_icebreakers` in `icebreaker/generate.py`: retrieve, build the prompt, `llm.chat`. Check each opener's `[n]` against the passages.
3. Open `SYSTEM_PROMPT` in `icebreaker/config.py`. Which sentence stops the model inventing a marathon time?

**Try it:** change the focus to `"their salary"` or `"their family"`. The system prompt tells the model to avoid private topics, and the profile has nothing on them. What does the bot do? Then delete the "ONLY facts" sentence and try again; put it back.

### Exercise 5 - The Gradio app (7 min)

```bash
uv run python app.py                  # open http://localhost:7860
```

1. **Profiles** tab: click **Load sample attendees** (or they are already there from step 2).
2. **Icebreakers** tab: pick Sofia Rossi, click **Generate**. Open **Sources**: those are the chunks the LLM saw.
3. Fill **About you** with `I'm a software engineer who plays piano and runs marathons`, pick Marcus Okafor, generate again. The openers should find common ground.
4. Paste your own profile on the Profiles tab (a few lines are enough, add your name) and generate for yourself. Only paste text you may share: it stays on your machine (Ollama), but do not paste it anywhere you would not share.
5. Set k to 1, then 8. Compare quality and cost.

**Try it:** add a **Remove** button: a dropdown of people and a button calling `icebreaker.index.remove_person(name)`. The function is already written and tested.

### Exercise 6 - Tests and Docker (3 min)

```bash
uv run pytest -v                       # 33 tests, no model, no API key
cp .env.example .env                   # put your key in it
docker compose up --build              # http://localhost:7860, ChromaDB persists in a volume
```

Open `tests/fakes.py`: a flight simulator for Ollama (embeddings and chat). `test_end_to_end_over_http` launches the real app and uses it like a browser. On Linux, Ollama must listen on all interfaces for Docker: `OLLAMA_HOST=0.0.0.0 ollama serve`.

### Stretch goals

- **Refuse thin profiles early:** pass `similarity_cutoff` via LlamaIndex's `SimilarityPostprocessor`, or skip the LLM when the best score is low (use the scores from Exercise 3).
- **Structured output:** have the LLM return `{opener, source}` objects with `llm.as_structured_llm(...)` and a Pydantic model; show them as cards.
- **Compare models:** set `OLLAMA_MODEL=llama3.2` (after `ollama pull llama3.2`), or swap `get_llm()` for a hosted LLM. Nothing else changes; compare quality and privacy.
- **Tone control:** add a Gradio radio ("playful / professional") that goes into the prompt.

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "Cannot use Ollama at ..." | Ollama not running, or chat/embedding model not pulled | Start Ollama; `ollama pull gemma3:4b` and `ollama pull nomic-embed-text` |
| "No profile for 'X' in the index" | Step 2 not run, or name differs | Run step 2 / use the Profiles tab; names are case-sensitive |
| Gibberish retrieval after changing `OLLAMA_EMBED_MODEL` | Old vectors came from another model | Delete `data/` and run step 2 again |
| Port 7860 in use | Another lab still running | Stop it, or `GRADIO_SERVER_PORT=7861 uv run python app.py` |
| Works locally, fails in Docker on Linux | Ollama bound to 127.0.0.1 | `OLLAMA_HOST=0.0.0.0 ollama serve` |
| Openers feel generic | Thin focus or k too small | Give a focus, raise k, add "About you" |

## 9. Conclusion

You built a RAG app from replaceable parts: parser, chunker, embedding model, vector database, retriever, LLM, UI. The ideas that carry to any RAG system:

- The LLM is the last and easiest step. Quality is decided earlier, by how you cut, label and retrieve the text.
- A retriever always returns something. Filters keep it on the right person; grounding rules keep the model from bluffing.
- Show sources. An opener built on an invented fact is worse than a boring one.
- People's data is a responsibility: use only data you may use, tell people where it goes, avoid sensitive topics.
- Pin and test dependencies. We found a real incompatibility while building this.

Next: read `PRODUCTION.md` to see what breaks when five profiles become five million.
