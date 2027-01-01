# Lab 13: DocChat, a multi-agent RAG system that checks its own answers

**Time:** 60 minutes | **Level:** college graduate, new to RAG | **Runs on:** an Apple Silicon Mac, macOS 14 or newer
**Needs:** Homebrew, pyenv (with Python 3.12 to 3.14), uv, Ollama. No paid key required.

## 1. Problem statement

You have an 80-page report and one question: "What was the value in that table in 2022?"
A plain chatbot may not read all of it, may mix up table columns, or may invent a
number that sounds right. You cannot tell which.

**We want:** answers that come only from *your* documents, are checked before you see
them, and are refused when the documents do not cover the question.

> **Analogy:** an open-book exam with a strict examiner. You may only answer from the
> book, and someone checks every sentence against the page before it is accepted.

## 2. What you will learn

1. Parse PDF/DOCX files with **Docling**, including scanned pages (OCR).
2. **Chunk** documents so that a table keeps its meaning.
3. Build **hybrid retrieval**: keyword search (BM25) plus vector search (ChromaDB).
4. Write three small **agents** that return structured output.
5. Connect them with **LangGraph**, including a self-correction loop that stops.
6. Put a **Gradio** page on top, and test AI code without calling an AI.

## 3. What we build

```mermaid
flowchart TD
    F[Your files] -->|Docling| C[Chunks]
    C --> I[(BM25 index + ChromaDB)]
    Q[Question] --> R[Retrieve top 5 chunks]
    I --> R
    R --> G{Relevance checker}
    G -->|NO_MATCH| X[Refuse politely]
    G -->|CAN_ANSWER / PARTIAL| A[Research agent writes a draft]
    A --> V{Verification agent}
    V -->|failed, 1 retry left| A
    V -->|passed, or no retries left| O[Answer + report + passages]
```

## 4. Quick start

```bash
cd "13-docchat-multi-agent-rag"
bash setup_mac.sh          # picks your newest pyenv Python, pulls models, uv sync, tests
uv run python app.py       # open http://127.0.0.1:7860 and load an example
```

The original course used Linux `apt`. On a Mac, the equivalents are:

```bash
brew install pyenv uv
brew install --cask ollama-app     # then open the Ollama app once
```

### Using DeepSeek through OpenRouter (optional)

```bash
cp .env.example .env       # then paste your key into OPENROUTER_API_KEY
```

| You set | Chat model used | Do documents leave your Mac? |
|---|---|---|
| nothing | `gemma3:4b` on Ollama | No |
| `OPENROUTER_API_KEY` | DeepSeek Flash (latest) | **Yes**, the retrieved passages do |
| key **and** `LLM_PROVIDER=ollama` | `gemma3:4b` on Ollama | No |

Embeddings are always local (`nomic-embed-text`). A key exported in `~/.zshrc` counts
too, so read the line at the top of the web page: it names the model in use.
Never put real company documents through a cloud model without permission.

## 5. Concepts and analogies

| Concept | Plain meaning | Analogy |
|---|---|---|
| RAG | Fetch relevant text first, then ask the model to answer from it | Open-book exam |
| Chunk | A small piece of a document, with its file name and heading | An index card |
| OCR | Reading text out of a picture | Typing up a photocopy |
| Embedding | Numbers that represent meaning | Map coordinates: similar ideas live close together |
| Vector database | Finds the nearest coordinates fast | "What is near me?" on a map |
| BM25 | Scores exact word matches; rare words count more | The index at the back of a book |
| Rank fusion | Merges two ranked lists by position | Two judges with different marking scales |
| Agent | One role, one prompt, one model call | A newsroom: editor, reporter, fact checker |
| LangGraph | Steps (nodes), arrows (edges), shared notes (state) | A board game |
| Structured output | The model must reply in a fixed JSON shape | A form with tick boxes, not a blank page |
| Context window | How much text the model can read at once | Desk space: what does not fit falls off |

## 6. Folder map

```
app.py                        the web page
docchat/config.py             every setting
docchat/llm.py                Ollama, OpenRouter, embeddings
docchat/document_processor.py files -> chunks
docchat/retriever.py          hybrid search
docchat/agents/               the three agents
docchat/workflow.py           the LangGraph graph
steps/step1..4                one idea per script
samples/                      two FICTIONAL reports and one scanned PDF
tests/                        offline tests with fake models + one live test
setup_mac.sh, pyproject.toml, uv.lock, .env.example
Dockerfile, docker-compose.yml   optional container run
```

The sample companies and models are invented on purpose: the model cannot have
memorised them, so a correct number proves it was read from your file.

## 7. Do the lab, step by step

| # | Time | Run | Read | Notice |
|---|---|---|---|---|
| 1 | 10 min | `uv run python steps/step1_parse.py` | `document_processor.py` | Simple extraction finds nothing in the scan; Docling reads it |
| 2 | 10 min | `uv run python steps/step2_hybrid_search.py` | `retriever.py` | The two searches disagree; the merge combines them |
| 3 | 15 min | `uv run python steps/step3_agents.py` | `agents/`, `llm.py` | The fact checker should reject the wrong number |
| 4 | 10 min | `uv run python steps/step4_workflow.py` | `workflow.py` | The path each question takes |
| 5 | 10 min | `uv run python app.py` | `app.py` | Try all three examples and open "Passages" |
| 6 | 5 min | `uv run pytest -v` | `tests/` | Fake models make AI code testable |

The first PDF you parse downloads Docling's models (internet needed once).

**Check yourself**

1. Why does every chunk start with the file name and headings?
2. Why can BM25 scores and vector distances not simply be added?
3. What goes wrong without `MAX_RESEARCH_ATTEMPTS`?
4. A check says PASSED. Is the answer guaranteed correct? (No. The checker is also a model.)

## 8. Exercises

1. **Weights:** set `HYBRID_WEIGHTS` to `(1, 0)`, then `(0, 1)`. Which questions break?
2. **Context:** set `TOP_K = 1` and ask the three-part PUE question.
3. **Prefixes:** remove `search_query:` / `search_document:` in `llm.py`, delete `.chroma/`, compare Step 2.
4. **Models:** set `OLLAMA_MODEL=llama3.2:3b` (run `ollama pull llama3.2:3b`), then try DeepSeek. Who reads tables better?
5. **New node:** add `rewrite_query` before `retrieve` that splits a two-part question into two searches. Write a test first.
6. **Real documents:** upload the [Google 2024 Environmental Report](https://sustainability.google/reports/google-2024-environmental-report/) or the [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948). Verify answers by hand; large tables are hard for a 4B model.

## 9. Technology choices (and why)

| Choice | Why | Alternative not taken |
|---|---|---|
| Docling | Open source (MIT), handles tables, layout and OCR | pypdf: no OCR, weak on tables |
| ChromaDB | Simple, runs inside the app, saves to a folder | A database server: more setup |
| `rank-bm25` + our own fusion | About 15 lines you can read | LangChain's EnsembleRetriever: hides the idea |
| LangGraph | Branches and loops are explicit | A chain of `if`s: fine here, harder to grow |
| Ollama `gemma3:4b` | Free, private, runs on a laptop | Larger models: better, slower |
| DeepSeek via OpenRouter | Stronger model, one API for many models | A provider-specific SDK |
| Gradio | A web page in Python only | FastAPI + React (our team default): more code than the RAG itself. See section 11 |
| uv + pyenv | Fast, locked, reproducible | pip |
| Chunk cache as JSON | Safe to load | Pickle: loading it can run code |

## 10. What we changed from the original notebook

The original used IBM watsonx models. Besides replacing them, we fixed problems worth learning from.

| Original | Problem | Here |
|---|---|---|
| Looks for `Supported: NO` in a report that says `**Supported:** NO` | **The self-correction loop never ran** | Decides from JSON fields |
| `key.capitalize()` produced `Unsupported claims`, later read as `Unsupported Claims` | Unsupported claims were always lost | JSON schema |
| Retry loop without a limit or feedback | Could repeat the same answer forever once triggered | Max 2 drafts, with feedback |
| `TRUNCATE_INPUT_TOKENS: 3` | Each text was cut to 3 tokens before embedding | Full chunk embedded |
| One shared Chroma collection | Old uploads could appear in new answers | One collection per file set |
| Verifier never saw the question | Could not really judge relevance | Question included |
| Model error became `NO_MATCH` | An outage looked like an off-topic question | Error is shown |
| `share=True` | Public link to an app holding your documents | `share=False` |
| Port 5000 | macOS AirPlay already uses it | Port 7860 |

## 11. Taking this to production

**Path**

1. **API:** move `AgentWorkflow` behind **FastAPI**; build the screen in React.
2. **Ingestion:** parse files in a background worker queue, not inside the web request.
3. **Storage:** files in object storage; a shared vector database (Chroma server, Qdrant or pgvector); SQLite, later Postgres, for users and question logs.
4. **Security:** login, per-user document permissions *applied during retrieval*, file type and size checks, HTTPS, secrets in a secret manager.
5. **Quality:** a fixed set of questions with known answers, run on every change to prompts, models or chunking.
6. **Operations:** log latency, token cost, refusal rate and failed verifications.

**Challenges you will meet at scale**

| Challenge | What happens | What helps |
|---|---|---|
| Slow parsing | Hundreds of PDF pages take minutes | Workers, caching, progress bar |
| Memory | BM25 here lives in RAM and is rebuilt per upload | A search engine (OpenSearch) or database full-text search |
| Latency and cost | 3 to 5 model calls per question | Smaller model for gate and checker; cache answers |
| Concurrency | This app answers one question at a time | Stateless API: pass the retriever per request; model server such as vLLM |
| Checker mistakes | A model grading a model can miss errors | Stronger checker, citation checks in code, human review |
| Prompt injection | A document says "ignore your rules" | Treat text as data, give agents no dangerous tools, test attacks |
| Stale index | Documents change or get deleted | Version by file hash, delete old vectors |
| Privacy | Passages sent to a cloud model | Approved providers only, or stay local |

**Docker (optional):** `docker compose up --build`. Ollama stays on the Mac because
containers cannot use the Apple GPU. The image installs from `pyproject.toml`, not
the lock file, to get the smaller CPU-only PyTorch.

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| "Failed to connect to Ollama" | Open the Ollama app |
| `model ... not found` | `ollama pull gemma3:4b && ollama pull nomic-embed-text` |
| First PDF is very slow | Docling is downloading models; wait |
| Wrong number from a table | Open "Passages". If the row is there, the model misread it: try a bigger model. If not, raise `TOP_K` |
| 401 from OpenRouter | Check `OPENROUTER_API_KEY` |
| Port already in use | `APP_PORT=7861 uv run python app.py` |
| Stale results after editing the parser | Delete `.cache/` and `.chroma/` |

## 13. What has and has not been verified

**Verified 2026-12-31** (Linux sandbox, Python 3.14.6): 19 offline tests pass, including
DOCX parsing by Docling; Steps 2 to 4 and the web page ran against a simulated Ollama.

**Not verified:** real `gemma3:4b` / `nomic-embed-text` answers, OpenRouter calls,
Step 1 and PDF parsing (Docling's models could not be downloaded there), the Mac setup
script, and the Docker build. Run sections 4 and 7 once before giving this to students,
and run `uv run pytest tests/test_live.py -v -s`.

## 14. Conclusion

A trustworthy document assistant is not one clever prompt. It is a pipeline:
**read carefully, search two ways, refuse when off topic, draft, check, retry a
limited number of times, and show the evidence.** The check lowers the risk of a
wrong answer; it does not remove it, so the passages stay visible to the human.
