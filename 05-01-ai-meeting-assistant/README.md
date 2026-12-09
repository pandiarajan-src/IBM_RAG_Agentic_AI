# Lab 10 - AI Meeting Assistant: Instant Notes, Zero Worries
### Whisper (speech-to-text) + Ollama gemma3:4b + LangChain + Gradio

**Time:** 45-60 min | **Level:** beginner | **Needs:** a Mac terminal, [uv](https://docs.astral.sh/uv/), [Homebrew](https://brew.sh), a pyenv-installed **Python 3.14.x or newer**, [Ollama](https://ollama.com) running locally. No API key, no cloud, no Docker.

![AI Meeting Assistant workflow](images/ai-meeting-assistant-workflow.png)

*The workflow we build. In the original IBM picture the two "person" boxes were Llama 3.2 and Granite 3.0. **In this lab both are `gemma3:4b` running in your local Ollama.** Embeddings (`nomic-embed-text`) are introduced in Step 3 for later labs.*

**Verified:** 27 offline tests pass (fake LLM + fake transcriber) on Python 3.14 with the latest `gradio`, `langchain-core`, `langchain-ollama`. **Not yet confirmed** (the authoring sandbox had no Mac, Ollama, ffmpeg or Hugging Face access): real Whisper downloads and real `gemma3:4b` answers (1 test auto-skips). Run Section 7 and tell me if anything differs.

---

## 1. Problem statement

In a 30-minute meeting, ideas fly by. Decisions and "who does what by Friday" get lost, and the note-taker misses half the discussion because they were typing. We want a tool that **listens to the recording and hands back clean minutes plus a task list**.

## 2. Objectives - what you will learn

1. Convert **audio to text** with OpenAI **Whisper** (via Hugging Face `transformers`).
2. Build web pages in a few lines with **Gradio**, including file upload and file download.
3. Run a **local LLM** (`gemma3:4b`) with **Ollama** and call it from **LangChain**; see **embeddings** (`nomic-embed-text`).
4. **Pre-process a transcript**: strip odd characters, fix terminology and acronyms with an LLM "clean-up assistant".
5. Use a **PromptTemplate** and a **chain** (`RunnablePassthrough | prompt | llm | parser`) to produce minutes and a task list; extend it with **summaries / key points / translation**.
6. Experiment with **model parameters** and **different LLMs**.
7. **Test AI code without AI** using fakes.

## 3. The solution we build

Each box of the picture is one function in `meeting_assistant.py`:

```
 Meeting Recording (mp3 / wav ...)
   | transcribe_audio          Whisper (whisper-medium)             sound -> raw words
   v
 remove_non_ascii + product_assistant   gemma3:4b "Transcript Clean-Up Assistant"
   |                                    -> readable text, acronyms expanded, list of changed words
   v
 generate_minutes   PromptTemplate + chain (gemma3:4b)   "Meeting Minutes + Task List Generator"
   |                -> summary, key points, decisions, tasks with owners and deadlines
   v
 (translate)        optional extension -> the same notes in Spanish, Tamil ...
   v
 app.py             Gradio Interface: text box + downloadable meeting_minutes_and_tasks.txt
```

### Where everything lives (and how it maps to the original lab)

| Original lab file / step | In this lab | What it is |
|---|---|---|
| Setup: virtualenv + pip + `apt install ffmpeg` | Section 6 (`uv` + `brew install ffmpeg`) | Environment |
| Step 1 `simple_speech2text.py` | `step1_simple_speech2text.py` | Download sample audio, Whisper (tiny.en) in the terminal |
| Gradio `hello.py` | `step0_hello_gradio.py` | First web page |
| Step 2 `speech2text_app.py` (exercise) | `starter/step2_speech2text_app.py` (exercise), `step2_speech2text_app.py` (solution) | Transcription web app |
| Step 3 `simple_llm.py` (watsonx Granite) | `step3_simple_llm.py` | `gemma3:4b` via Ollama + parameters + embeddings demo |
| Step 4 `remove_non_ascii`, `product_assistant` | `meeting_assistant.py` -> `remove_non_ascii`, `product_assistant`, `clean_transcript` | Transcript clean-up |
| Step 5 PromptTemplate and Chain | `meeting_assistant.py` -> `MINUTES_PROMPT`, `build_minutes_chain` | Minutes + task list |
| Step 6 `speech_analyzer.py` (exercise + solution) | `starter/speech_analyzer.py` (4 TODOs), `starter/speech_analyzer_solution.py` | Everything in ONE file, like the original |
| Step 6 final app, download button | `app.py` + `meeting_assistant.py` | Same, production-style split |
| Exercise "different LLM" | `OLLAMA_MODEL` variable, or the model box in the web page | Try `llama3.2` |
| Exercise "different parameters" | `LLM_PARAMS` in `meeting_assistant.py`, or the temperature slider | Compare outputs |

| Other files | Role |
|---|---|
| `data/` | Two sample meetings (sprint planning, earnings call with `four zero one k`...), raw transcripts, `make_sample_audio.sh` |
| `images/` | The workflow picture |
| `tests/` | 28 tests (27 run offline, 1 needs real Ollama) |
| `pyproject.toml`, `uv.lock` | Latest dependencies, managed by **uv** (never `pip`) |

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **Whisper / ASR** | A neural network that turns speech into text | A court stenographer who heard 680,000 hours of speech |
| **tiny.en vs medium** | Small English-only (~40 MB) vs large multilingual (~1.5 GB) | Pocket dictionary vs full encyclopedia |
| **30 s chunks** | Whisper hears 30-second windows; long audio is cut and re-glued | Reading a scroll one page at a time |
| **Pipeline (`transformers`)** | One object: load model + convert audio + decode | A vending machine: coin in, snack out |
| **Gradio** | Turns a Python function into a web page | A shop window built in front of your kitchen |
| **Ollama** | Runs LLMs on your laptop at `localhost:11434` | A private librarian living in your Mac |
| **gemma3:4b** | Google's open 4-billion-parameter model | A fast junior assistant for short, clear jobs |
| **Embedding (`nomic-embed-text`)** | A sentence turned into numbers; similar meaning = close numbers | GPS coordinates in "meaning-space" |
| **Clean-up assistant** | An LLM job that fixes jargon, acronyms, punctuation | A copy editor who knows your industry |
| **remove_non_ascii** | Drop emojis and odd symbols before the LLM sees them | A sieve that keeps only plain letters |
| **Prompt template** | A prompt with `{blanks}` | A form letter: "Dear {name}" |
| **Chain (`a \| b \| c`)** | Output of one step feeds the next | An assembly line |
| **RunnablePassthrough** | Passes the input on unchanged | A conveyor belt segment |
| **Temperature / top-k / top-p** | How adventurous the next-word choice is | How freely a chef improvises on the recipe |
| **Map-reduce** | Summarize pieces, then summarize the summaries | Friends each write chapter notes; one writes the final minutes |
| **Fakes in tests** | Stand-ins that answer predictably | Crash-test dummies |

## 5. Why this tech stack

| Choice | Options considered | Our pick and why |
|---|---|---|
| Speech-to-text | `transformers` Whisper / `faster-whisper` / `openai-whisper` | **`transformers`** (same as the original; the API you will meet for many other models). Trade-off: heavy install (PyTorch). |
| LLM | Ollama `gemma3:4b` / Claude API | **Ollama gemma3:4b**: free, private (meetings are sensitive), offline. |
| Embeddings | `nomic-embed-text` via Ollama | Same local librarian; used in Step 3 and in the later search/RAG labs. |
| LLM glue | LangChain / raw `ollama` client | **LangChain**: prompt templates and the pipe chain are what this lab teaches. |
| UI | Gradio / React + FastAPI | **Gradio**: a working page in ~60 lines; React+FastAPI belongs in the production guide. |
| Packages | `uv` with **latest** versions (`>=`), lock file | Newest releases as you asked; `uv.lock` makes it repeatable. The original pinned old versions (`transformers==4.35.2`, `torch==2.1.1`). |
| Database / Docker | none | No data is stored; Ollama on a Mac does not use the GPU inside Docker. |

> **Differences from the original (on purpose):** no IBM watsonx / Granite (Ollama `gemma3:4b` instead); `LLMChain` and `langchain.prompts` no longer exist in LangChain 1.x, so we use `langchain_core` and the `|` pipe; `chain.invoke(text)` gets the transcript text itself (the original passed a dictionary, which would paste `{'context': ...}` into the prompt); curly quotes are converted to plain ones before non-ASCII characters are dropped; port **7860** instead of 5000 (macOS AirPlay Receiver already owns 5000).

## 6. Set up your Mac (once)

```bash
cd 10-ai-meeting-assistant

# 1. Python: list what pyenv has installed and pick the NEWEST 3.14.x (or higher).
pyenv versions                  # e.g.  3.13.5  3.14.1  -> choose 3.14.1 (do NOT install a new one)

# 2. Audio tool (replaces `sudo apt update` + `sudo apt install ffmpeg -y`)
brew update && brew install ffmpeg

# 3. Libraries with uv (replaces virtualenv + pip). Takes several minutes: PyTorch is ~1 GB.
uv sync --python "$(pyenv prefix 3.14.1)/bin/python"      # <- put YOUR chosen version here

# 4. Ollama + the models
ollama serve                    # skip if the Ollama menu-bar app is already running
ollama pull gemma3:4b           # the LLM
ollama pull nomic-embed-text    # embeddings (Step 3, later labs)
```

**Tips from the original lab, adapted for your Mac**
- No manual "activate the virtual environment" step: `uv run python <file>` always uses the lab's `.venv`.
- Always run commands from the lab folder (`10-ai-meeting-assistant`), otherwise `data/...` paths break.
- A web app only works **while its terminal command is running**. Start it first, then open the browser at http://127.0.0.1:7860. Stop it with **Ctrl+C**.
- If the page shows an error after you click, refresh it, check Ollama is running, and try again (or try another file).
- No API keys or project ids are needed anywhere.

## 7. Do the lab (step by step)

| # | Do this | You should see |
|---|---|---|
| 0 | `uv run python step0_hello_gradio.py` -> http://127.0.0.1:7860, type your name | "Hello <name>!" |
| 1 | `uv run python step1_simple_speech2text.py` (downloads the sample audio; offline? run `bash data/make_sample_audio.sh` first) | a transcript printed in the terminal |
| 2 | **Exercise:** fill the 2 TODOs in `starter/step2_speech2text_app.py`, run it, upload an MP3/WAV, press Submit. Compare with `step2_speech2text_app.py` | transcript in a text box |
| 3 | `uv run python step3_simple_llm.py` | gemma answers "How to read a book effectively?", then similarity numbers for 3 sentences |
| 4 | `bash data/make_sample_audio.sh`, then read `meeting_assistant.py` | two WAV files in `data/` |
| 5 | **Exercise (whole flow in one file):** fill the 4 TODOs in `starter/speech_analyzer.py`, run it, upload `data/sample-earnings-call.wav`. Compare with `starter/speech_analyzer_solution.py` | minutes + task list + a download file |
| 6 | `uv run python app.py` -> upload the wav -> **Create meeting minutes** | minutes, tasks, a downloadable `meeting_minutes_and_tasks.txt`, and the intermediate results under "Behind the scenes" |
| 7 | **Exercise - different LLM:** `ollama pull llama3.2`, then type `llama3.2` in the model box (or `OLLAMA_MODEL=llama3.2 uv run python app.py`). Compare | different wording, same facts (hopefully) |
| 8 | **Exercise - parameters:** move the temperature slider, or edit `LLM_PARAMS` (e.g. `num_predict` 1024, `temperature` 0.1) | tone and length change |
| T | `uv run pytest -v` | 27 passed, 1 skipped (28 passed with Ollama running) |

The first run of Step 5/6 downloads Whisper-medium (~1.5 GB). In a hurry? `WHISPER_MODEL=openai/whisper-small uv run python app.py`.

**Expected for the earnings-call sample:** the clean-up assistant turns "four zero one k" into "401(k) (Retirement Savings Plan)", "five two nine" into "529 (Education Savings Plan)", "R O A" into "Return on Assets (ROA)", picks *Loan to Value* for the mortgage "LTV" and *Lifetime Value* for the customer "LTV". Tasks: Maria (forecast, Friday), James (investor calls, Tuesday), Priya (benefits guide, end of month). A 4B model answers a little differently each run; the facts should match.

**Stretch ideas**
- Replace the finance prompt in `CLEANUP_PROMPT` with your own domain (medical terms, your product names).
- Add a "key points only" or "email to the team" prompt next to `MINUTES_PROMPT`.
- Record yourself with the microphone box.
- `WHISPER_DEVICE=mps` tries the Mac GPU.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ffmpeg was not found` | `brew install ffmpeg` |
| `Connection refused ... 11434` | Ollama is not running: open the app or `ollama serve` |
| `model "gemma3:4b" not found` | `ollama pull gemma3:4b` |
| First run seems stuck | Whisper-medium (~1.5 GB) and PyTorch are downloading; wait |
| `uv sync` says no matching Python | Use the `--python` path of a pyenv 3.14.x+ install (Section 6) |
| Notes miss the end of a long meeting | Raise `num_ctx` in `LLM_PARAMS` or lower `CHUNK_CHARS` |
| Invented names or tasks | Small models do that; lower `temperature`, or try a larger model |
| Clean-up output has no "CHANGED WORDS" list | Small model ignored the format; the code still works (see `split_cleanup_output`) |

## 9. Taking this to production

| Prototype (this lab) | Production |
|---|---|
| Gradio page | React front end + **FastAPI** back end (upload, status, results endpoints) |
| One blocking call | **Job queue** (Celery/RQ/Arq): a 1-hour recording must not hold a web request open |
| Files on your disk | Object storage (S3/GCS) + **SQLite -> Postgres** for meetings, notes, users |
| Whisper on CPU | `whisper-large-v3` / `faster-whisper` on a **GPU** worker, or a hosted speech API |
| Plain transcript | **Speaker diarization** ("who said it"), e.g. `pyannote.audio` |
| gemma3:4b | Larger model or Claude API for accuracy; keep Ollama/vLLM when data must stay private |
| One meeting at a time | **ChromaDB** + `nomic-embed-text`: "what did we decide about the database across all meetings?" |
| `python app.py` | **Docker** images (worker, API, UI) + compose / Kubernetes |

**Challenges you will meet when scaling**
1. **Latency and cost**: Whisper and LLMs are GPU-hungry; batch, autoscale workers, cache results.
2. **Long meetings**: context limits; chunking can split a sentence or lose cross-chunk context (add overlap, hierarchical summaries).
3. **Accuracy**: accents, jargon, cross-talk, noise; add custom vocabularies and a human review step.
4. **Hallucination**: the LLM can invent an owner or deadline. Use structured (JSON) output and show the source sentence.
5. **Domain prompts**: the finance clean-up prompt will damage a medical meeting; make the domain configurable per team.
6. **Privacy and compliance**: recordings hold secrets/PII; consent laws, encryption, retention and deletion policies.
7. **Observability and evaluation**: log latency and failures; measure Whisper word-error-rate; score notes against a small "golden" set of meetings.
8. **Concurrency**: many uploads need queues, timeouts, retries, rate limits.
9. **Audio zoo**: formats, sample rates, huge files; validate and normalize with ffmpeg first.
10. **Model upgrades**: pin versions in production and re-run the golden set before switching models.

## 10. Conclusion

You built the whole diagram on your own Mac: **hear** (Whisper) -> **tidy** (LLM clean-up assistant) -> **digest** (minutes + task list chain) -> **serve** (Gradio with a downloadable file), then experimented with other models and parameters. Habits to keep: one clear prompt per job, chunk long input, keep AI logic separate from the UI, and test with fakes. Next labs can add search across past meetings (Chroma) or an agent that emails the action items.

---
*Original idea: IBM Skills Network guided project "Build an AI Meeting Assistant" (Apache 2.0). Re-implemented here with Ollama `gemma3:4b` / `nomic-embed-text`, latest packages and no IBM models.*
