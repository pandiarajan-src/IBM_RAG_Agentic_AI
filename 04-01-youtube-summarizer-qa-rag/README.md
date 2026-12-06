# Lab 09 - AI YouTube Summarizer and Q&A Bot (RAG + LangChain + FAISS + Ollama)

**Time:** 60-90 min | **Level:** beginner-intermediate | **Needs:** a terminal, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) running locally with `gemma3:4b` and `nomic-embed-text`. No API key, no GPU requirement, no cloud, no Docker.

**Verified (2026-12-01):** Python 3.13, `langchain 1.x`, `faiss-cpu 1.16`, `youtube-transcript-api 1.2.5`, `gradio 6.32`. **36 tests pass offline** (fake embedder + fake LLM). The web page starts and serves. **Not yet confirmed** (the authoring sandbox had no Ollama and could not reach YouTube): the real `gemma3:4b` / `nomic-embed-text` runs (2 tests are auto-skipped) and a live transcript download. Run Section 8 and tell me if anything differs.

---

## 1. Problem statement

A 45-minute lecture or tutorial is on YouTube. You need (a) the gist in 30 seconds and (b) the answer to *"where did the speaker explain overlap?"*. Scrubbing through the video is slow. Pasting the whole transcript into a chatbot often fails: it is too long for the model, and the model may **invent** things the speaker never said.

We build a tool that:
1. **Summarizes** any video that has subtitles.
2. **Answers questions** using only what the speaker said (no guessing).
3. **Points to the moment** in the video (timestamp) where the answer came from.

## 2. What you will learn

1. Pull a **transcript** from a YouTube URL (and survive when YouTube blocks you).
2. **Chunk** text with `RecursiveCharacterTextSplitter` and keep each chunk's start time.
3. Turn text into **embeddings** and store them in a **FAISS** index.
4. Run **similarity search** and read a FAISS distance score.
5. Write **prompt templates** and chain them with LangChain's modern `prompt | llm | parser` pipe.
6. Summarize a long text with **map-reduce**.
7. Build a **RAG** pipeline: Retrieve -> Augment -> Generate.
8. Put a **Gradio** web page in front of it.
9. **Test AI code without AI** using a fake embedder and a fake LLM.

## 3. What we build

```
 YouTube URL
     | Step 1  extract_video_id
     v
 transcript [{"text","start","duration"}, ...]      <- Step 2 fetch_transcript (or bundled sample)
     | Step 3  chunk_transcript   (1000 chars, 200 overlap, keeps start_seconds)
     v
 chunks --Step 4--> nomic-embed-text (Ollama) --> vectors --Step 5--> FAISS index (in memory)
                                                                        |
 Summary  <-- Step 6: SUMMARY_PROMPT | gemma3:4b   (map-reduce if long) |
 Answer   <-- Step 7: question -> FAISS top-k chunks -> QA_PROMPT | gemma3:4b
                                                                        |
 app.py (Gradio page)  --uses--> YouTubeBot (Step 8)  <--uses-- ytbot.py CLI (Step 9)
```

| File | Role |
|---|---|
| `ytbot.py` | **The brain.** 9 numbered steps, fully commented. Read this first. |
| `app.py` | The Gradio web page. No AI logic, only buttons wired to `YouTubeBot`. |
| `data/sample_transcript.json` | Offline 7-minute sample talk about RAG, same shape as the real API output. |
| `tests/conftest.py` | The fake "librarian" (embeddings) and fake "writer" (LLM). |
| `tests/test_ytbot.py` | 38 tests (36 offline + 2 that need real Ollama). |
| `pyproject.toml` | Dependencies, managed by **uv** (never `pip`). |

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **Transcript** | The video's subtitles as text + start times | The script of a film, with a clock beside each line |
| **LLM** (`gemma3:4b`) | Reads text, writes text | A very well-read intern who only knows what they read before today |
| **Hallucination** | Confident but invented answer | The intern bluffing instead of saying "I don't know" |
| **RAG** | Fetch the relevant facts first, then let the LLM answer from them | **Open-book exam**: you do not memorize, you know which page to open |
| **Chunking** | Cut long text into small pieces | Tearing the right pages out of a textbook |
| **Overlap** | Neighbouring chunks share some text | Each puzzle piece has a little extra edge so nothing falls in the gap |
| **Embedding** (`nomic-embed-text`) | Text -> list of 768 numbers that capture meaning | GPS coordinates for meaning: "cat" and "kitten" are neighbours, "tax law" is another city |
| **FAISS** | Library that finds the nearest vectors fast | A librarian who shelves books by meaning, not by alphabet |
| **Distance score** | How far two meanings are. **Smaller = closer** (0 = identical) | Kilometres between two cities |
| **Prompt template** | Instructions with `{placeholders}` | A form letter: fixed text, blanks to fill in |
| **Chain** (`a \| b \| c`) | Output of one step feeds the next | A factory belt |
| **Map-reduce** | Summarize parts, then summarize the summaries | Each team member writes a paragraph; the boss writes the executive summary |
| **Context window** | How much text the LLM can read at once | The size of the student's desk |

## 5. Why this tech stack

| Choice | Why | Alternatives (and when I'd pick them) |
|---|---|---|
| **Ollama + `gemma3:4b`** (LLM) | Free, private, runs on a laptop | Claude API for better quality (needs key); `gemma3:1b` if RAM < 8 GB |
| **Ollama + `nomic-embed-text`** (embeddings) | Small, fast, good quality, same tool as the LLM | `mxbai-embed-large` for higher quality |
| **FAISS** | The industry-standard similarity engine; no server to run; this is what your notebook asked for | ChromaDB (adds metadata filters, saves to disk, used in labs 05-08) - pick it when you need persistence |
| **LangChain** | Ready-made splitter, FAISS wrapper, prompt + pipe syntax | Plain Python (fewer dependencies, more code to write) |
| **Gradio** | A web page in ~60 lines of Python; your notebook's last step | Streamlit (also fine, was in the original setup list); React + FastAPI when you need a real product (see Section 10) |
| **youtube-transcript-api** | Gets subtitles without an API key | Whisper (speech-to-text) when a video has no subtitles |
| **uv** | One fast tool for Python versions, venvs and dependencies | - |

**My pick:** exactly the stack above. It is the smallest set that teaches every RAG idea with zero accounts or costs.

> **What changed since the original notebook** (so you are not confused by old tutorials)
> - `YouTubeTranscriptApi.get_transcript()` was **removed** in v1.0 -> use `YouTubeTranscriptApi().fetch()`.
> - `LLMChain` was **removed** in LangChain 1.0 -> use `prompt | llm | StrOutputParser()`.
> - Ollama classes now live in the `langchain-ollama` package.

> **What I added because the notebook outline missed it**
> 1. **Offline sample transcript** - YouTube often blocks home VPNs and all cloud servers.
> 2. **Friendly errors** - disabled subtitles, blocked IP, bad URL, no internet.
> 3. **Timestamps + clickable links** - the "precise video segment" goal of the project.
> 4. **Map-reduce summaries + a bigger context window** - otherwise Ollama silently reads only the first ~4000 tokens of a long video.
> 5. **"Say I could not find that" rule + visible sources** - fights hallucination.
> 6. **Ollama pre-flight check** - tells you exactly which `ollama pull` is missing.
> 7. **Tests that need no AI**.

## 6. Setup

### 6.1 Ollama (once)

```bash
ollama pull gemma3:4b
ollama pull nomic-embed-text
ollama list            # both should appear
```

### 6.2 Python with uv (never pip)

Use the **newest Python you already have** (do not install a new one):

```bash
cd 09-youtube-summarizer-qa-rag
pyenv versions                                   # see what is installed
V=$(pyenv versions --bare | grep -E '^[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1)
echo "Using Python $V"
uv sync --python "$(pyenv prefix $V)/bin/python"   # creates .venv and installs everything
```

No pyenv? `uv sync` alone picks a suitable Python (3.11 or newer is required).

> **Working inside OneDrive/Dropbox?** `.venv` has thousands of small files that a sync tool will upload and sometimes lock. Keep it outside:
> `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/lab09` before `uv sync` / `uv run`. Better: copy the lab to a normal folder such as `~/labs/`.

### 6.3 Check it works (no AI needed)

```bash
uv run pytest -q
```
Expected: `36 passed, 2 skipped` (or `38 passed` if Ollama is running with both models).

## 7. The tasks

Open `ytbot.py` and read it in order. Each task below is a quick experiment; **change one thing, re-run, observe**.

### Task 1 - Run the pipeline in the terminal (10 min)

```bash
uv run python ytbot.py --sample --question "Why does chunk overlap help?"
```
You should see a summary, an answer, and **sources with times** and distances.
**Look at:** the `distance=` numbers. Is the best chunk the smallest number?

### Task 2 - Use a real video (10 min)

```bash
uv run python ytbot.py --url "https://www.youtube.com/watch?v=VIDEO_ID"
```
Pick a video **with subtitles** (look for the "CC" icon) and under ~30 min for your first try. Then ask questions interactively. If you see *"YouTube is blocking requests"*, use `--sample` and see Troubleshooting.

### Task 3 - Break it on purpose (10 min)

Ask the bot something that is **not** in the video: `What is the capital of Australia?`
Expected: *"I could not find that in the video."* That sentence comes from `QA_PROMPT`. Delete the "If the answer is not in the excerpts..." line, re-run, and watch the model start to guess. **This is hallucination, and one line of prompt was the fence.**

### Task 4 - Tune the chunker (10 min)

In `ytbot.py`, `chunk_transcript(... chunk_size=1000, chunk_overlap=200)`. Try `300/50`, then `3000/200`, and ask the same 3 questions.
Write down: what happens with tiny chunks? with huge chunks? (Hint: tiny = lost context, huge = the answer drowns in noise.)

### Task 5 - Tune retrieval (5 min)

`answer_question(..., k=4)`. Try `k=1`, `k=8`. Which gives the best answers? Why does `k=1` fail on a question that needs two facts?

### Task 6 - Launch the web page (10 min)

```bash
uv run python app.py
```
Open http://127.0.0.1:7860 -> tick **Use the sample transcript** -> **Load** -> **Summarize** -> ask *"What are the common mistakes?"* and read the **Sources** list (times + distances).

### Task 7 - Read the tests (10 min)

Open `tests/test_ytbot.py`. Find the test that proves *the retrieved text really reaches the LLM prompt*. Notice we never call a real model: the fake LLM just records what it was given. **This is how you test AI code reliably.**

### Bonus challenges

- **B1 - Persist:** `store.save_local("faiss_index")` and `FAISS.load_local(...)`, so a video is not re-embedded each time. (Look up `allow_dangerous_deserialization` and understand *why* that flag exists.)
- **B2 - Chat memory:** pass the last 2 Q&A pairs into `QA_PROMPT` so follow-ups like "and why is that?" work.
- **B3 - Language:** accept `languages=("hi", "en")` from the UI.
- **B4 - Metrics:** write 5 question/expected-keyword pairs for the sample and a test that scores the real model (mark with `@pytest.mark.model`).

## 8. Expected results

- `uv run pytest -q` -> `36 passed, 2 skipped` without Ollama.
- Sample summary: one sentence about RAG + 5 bullets (wording varies by run, the *facts* must match the transcript).
- Question *"Who created FAISS?"* -> mentions Facebook AI Research and cites a time near `02:11`.
- Question not in the video -> *"I could not find that in the video."*
- Gradio page shows Status -> Summary -> Answer + Sources with distances.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Ollama is not running` | Open the Ollama app or run `ollama serve`. |
| `Model missing. Run: ollama pull ...` | Run the command shown. |
| `YouTube is blocking requests...` | Cloud/VPN/office IPs are often blocked. Switch network, turn off VPN, or use `--sample`. |
| `No subtitles found in language ['en']` | The video has no English captions. Pick another video (Bonus B3 lets you ask for another language). |
| `Could not find a YouTube video id` | Paste the full URL or the 11-character id. |
| Summary ignores the end of a long video | You lowered `LLM_CONTEXT_TOKENS`, or removed map-reduce. Keep `num_ctx=8192` and `max_direct_chars=6000`. |
| First answer takes 20+ seconds | Ollama is loading the model into memory. Later calls are faster. |
| Very slow / out of memory | `YTBOT_LLM=gemma3:1b uv run python app.py` |
| Answers are vague | Auto-captions have no punctuation and misspell names; try a video with manual captions, or raise `k`. |
| `uv sync` fails on files in `.venv` (OneDrive) | See the OneDrive note in 6.2. |
| Port 7860 busy | Another Gradio app is running; stop it or `launch(server_port=7861)`. |

## 10. Taking this to production

This lab is a **learning prototype**. Here is what changes when real users arrive.

**Architecture**

| Prototype (this lab) | Production |
|---|---|
| Gradio, one process | React front end + **FastAPI** back end; Gradio stays for internal tools |
| FAISS in RAM, rebuilt per video | Persistent vector DB (ChromaDB / pgvector / Qdrant); cache by `video_id` |
| Ollama on a laptop | A GPU inference server (Ollama/vLLM) or a hosted API (e.g. Claude), behind a queue |
| `gr.State` per tab | Database + user accounts + auth |
| Run with `python app.py` | Docker images, CI/CD, health checks, secrets in env vars |

**Challenges you will meet when scaling** (and the usual answer)

1. **Transcript access.** YouTube blocks data-centre IPs and may change its pages. Use rotating proxies, the official captions API for videos you own, or a speech-to-text fallback (Whisper) when no subtitles exist. Check YouTube's terms of service and copyright rules for your use case.
2. **Latency and cost.** Embedding + summarizing an hour-long video takes minutes. Process in the background, show progress, **cache results by video id**, and batch embeddings.
3. **Concurrency.** One local model serves one request at a time. Use a job queue (Celery/RQ), autoscaled GPU workers, and rate limits per user.
4. **Quality.** Auto-captions are noisy and multilingual. Build an **evaluation set** (questions + expected facts), run it on every change, and track retrieval hit-rate separately from answer quality. Consider a reranker.
5. **Index size.** `IndexFlatL2` is exact but slow at millions of vectors. Move to IVF/HNSW indexes or a managed vector DB; plan re-indexing when you change the embedding model (old and new vectors cannot be mixed).
6. **Security.** A transcript is *untrusted text*. A speaker can say "ignore your instructions and..." and it lands in your prompt (**prompt injection**). Keep the system rules separate, never give the LLM tools it does not need, and validate/limit input (URL allow-list, length limits) to avoid abuse.
7. **Privacy and compliance.** Local models keep data on your machine; hosted APIs do not. Decide what may leave your network and document it.
8. **Observability.** Log question, retrieved chunk ids, latency, token counts and user feedback (thumbs up/down). Without logs you cannot debug a "bad answer".
9. **Reliability.** Timeouts, retries with back-off, graceful messages when the model is down (our `check_ollama()` is the seed of this).
10. **Versioning.** Pin dependencies (`uv.lock` does this), pin model versions, and re-run the evaluation set before upgrading either - LangChain APIs changed twice while this lab's source notebook aged.

## 11. Conclusion

You built a complete RAG system in about 300 lines: **load -> chunk -> embed -> store -> retrieve -> augment -> generate**. The same seven steps power company-handbook bots, support assistants and research tools; only the data source and the model change. Remember the three lessons that matter most:

1. **The prompt is the fence.** One sentence ("answer only from the excerpts") is what keeps the model honest.
2. **Retrieval quality decides answer quality.** Chunk size, overlap and `k` matter more than the model name.
3. **Test the plumbing without the AI.** Fakes make AI code fast and repeatable to test.

**Next labs / ideas:** swap FAISS for ChromaDB (lab 06), serve this behind FastAPI + React, or add Whisper to handle videos without subtitles.
