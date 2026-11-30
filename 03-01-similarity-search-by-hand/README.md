# Lab 05 - Similarity Search by Hand: L2, Dot Product and Cosine

**Time:** 45-60 minutes | **Level:** beginner | **Builds on:** none (Lab 04 uses these ideas inside RAG)
**Based on:** the IBM Skills Network notebook *"Similarity Search by Hand"*, rebuilt as a runnable project with tests.

**Verification status (2026-11-29, Python 3.10, numpy 2.2.6):** `pytest` (39 tests) passes, including tests of the Ollama client against a fake Ollama server. Steps 1-2, the exercises, `--offline` Steps 3-5 and the "Ollama not running" error message all ran. **Not run in the authoring sandbox:** a real Ollama (it can't reach your machine's Ollama), so Steps 3-5 against real `nomic-embed-text` and `gemma3:4b`, and `docker build`. Please run Steps 3-5 once for real and report anything that differs.

---

## 1. Problem statement

Search engines used to match **words**. Search for *"fixing others' mistakes"* and you only find pages containing those exact words - the document about *"the lead developer squashing the intern's bugs"* is invisible.

Modern search (RAG, recommendations, "find similar") matches **meaning**. An embedding model turns each text into a list of numbers (a **vector**). Texts with similar meaning get similar vectors. But then one question remains, and it is the subject of this lab:

> **Given two vectors, how do we put a number on "how similar are they"?**

There are several answers (L2 distance, dot product, cosine similarity). They are not interchangeable. Pick the wrong one and your search quietly returns worse results. Today you will compute each one **by hand**, so that vector databases (like ChromaDB in Lab 04) stop being a black box.

## 2. What you will learn

1. What an embedding vector is, and why direction carries meaning.
2. Compute **L2 distance**, **dot product** and **cosine similarity** with plain Python loops, then with numpy.
3. Tell **similarity** (bigger = closer) from **distance** (smaller = closer), and convert between them.
4. **Normalise** vectors and explain why that makes cosine = dot product.
5. Run a real similarity search: embed a question, score it against documents, rank them.
6. Choose a metric and justify the choice.

## 3. What we will build

```
step1_toy_vectors.py      2-D arrows you can draw on paper -> intuition, no libraries
        |
step2_manual_metrics.py   3 metrics by hand (loops) vs numpy -> prove they match
        |
step3_embed_documents.py  4 real sentences -> 768-number vectors -> all metrics side by side
        |
step4_query_search.py     a QUESTION -> best matching sentence (a mini search engine)
        |
step5_ask_gemma.py        retrieve the best sentences, let gemma3:4b write the answer (RAG)

similarity/metrics.py     <- the heart of the lab; every formula, heavily commented
similarity/embedder.py    text -> vectors (nomic-embed-text via Ollama, or --offline stand-in)
similarity/ollama_client.py  tiny HTTP client for your local Ollama (embed + chat)
exercises/  solutions/    3 coding exercises with self-checks
tests/                    39 pytest tests (no Ollama needed)
```

### Why this tech stack

| Choice | Why | Alternatives |
|---|---|---|
| **numpy** (only core dependency) | The language of vector maths; every ML library speaks it | PyTorch tensors (same maths, heavier) |
| **Ollama** + `nomic-embed-text` (embeddings, 768 dims) | Already running on your machine, free, private, no PyTorch download | `sentence-transformers` (the original notebook's route, big install), OpenAI/Voyage embeddings (paid, remote) |
| **Ollama** + `gemma3:4b` (answers, Step 5) | Already on your machine; small enough for a laptop | Larger local models (slower, better), Claude API (remote, strongest) |
| **Plain `urllib` HTTP** to Ollama | No extra dependency, and you can see the exact JSON sent | `ollama` Python package (same thing, nicer wrapper) |
| **uv** | One fast tool for Python versions, venvs and locking (course standard) | pip + venv |
| **pytest + scipy (dev only)** | scipy is a trusted second opinion to check our maths | - |
| **No FastAPI / React / DB** | This lab is about the *maths*. Adding a UI would hide the lesson. Lab 04 shows the full app. | - |

My pick is Ollama for both jobs: nothing new to install, and everything stays on your computer. The original notebook used the `paraphrase-MiniLM-L6-v2` model (384 dims); a different model gives different numbers, so results here will not match the notebook digit for digit - that is itself a lesson (see section 8).

## 4. Concepts and analogies

**Embedding = a map reference.** An embedding model is a translator from words to map coordinates. Sentences about the same thing land in the same neighbourhood. Searching = "which pins are nearest to my pin?"

**A vector is an arrow.** Draw each vector from the origin. Two properties matter: **direction** (what it is *about*) and **length** (how *strong* or *large* the numbers are).

| Metric | Formula | Analogy | Direction? | Length? | Range |
|---|---|---|---|---|---|
| **L2 distance** | `sqrt(sum((a-b)^2))` | Length of string joining the two arrow **tips** | yes | **yes** | 0 .. inf (smaller = closer) |
| **Dot product** | `sum(a*b)` | "Same way **and** big" - two people pushing a car in the same direction add up their force | yes | **yes** | -inf .. inf (bigger = closer) |
| **Cosine similarity** | `dot(a,b) / (len(a)*len(b))` | Two compass needles: only the **angle** counts, not how long the needles are | yes | **no** | -1 .. +1 (bigger = closer) |

**Similarity vs distance.** Similarity: bigger = more alike. Distance: smaller = more alike. To flip a similarity into a distance: `-dot` (dot distance) or `1 - cosine` (cosine distance). Many tools only understand distances, so you will see this flip often.

**Normalising = giving every arrow the same length (1).** Once all arrows are length 1:
`cosine similarity = dot product`, and L2 distance ranks results in the same order as cosine. So many systems **normalise once when storing** and then use the fast dot product forever.

**The trap the sample data sets.** All four sentences start with "Bugs":

| # | Sentence | Meaning |
|---|---|---|
| 0 | Bugs introduced by the intern had to be squashed by the lead developer. | software |
| 1 | Bugs found by the quality assurance engineer were difficult to debug. | software |
| 2 | Bugs are common throughout the warm summer months, according to the entomologist. | insects |
| 3 | Bugs, in particular spiders, are extensively studied by arachnologists. | insects |

A word-matching search sees four near-identical sentences. A good embedding model should pair 0 with 1 and 2 with 3.

## 5. Setup

You need `uv` ([install](https://docs.astral.sh/uv/)) and, ideally, `pyenv`.

```bash
# 1. Use the NEWEST Python you already have installed (don't download a new one)
pyenv versions                 # look at the list, note the highest, e.g. 3.13.x
uv python pin 3.13             # replace with your highest installed minor version

# 2. Python dependencies (numpy + test tools) - small, takes seconds
uv sync

# 3. Check Ollama is running and has both models (pull whichever is missing)
ollama list                    # should show nomic-embed-text and gemma3:4b
ollama pull nomic-embed-text   # only if missing
ollama pull gemma3:4b          # only if missing
```

> Keep `.venv` out of OneDrive/Dropbox folders if you can - it contains thousands of files. Set `UV_PROJECT_ENVIRONMENT=~/venvs/lab05` before `uv sync` to put it elsewhere.

Different models or a remote Ollama? Set environment variables, no code changes: `EMBED_MODEL`, `CHAT_MODEL`, `OLLAMA_HOST` (defaults: `nomic-embed-text`, `gemma3:4b`, `http://localhost:11434`). Ollama not available at all? Add `--offline` to Steps 3-5 (retrieval only; see what changes).

## 6. Run the lab

Do these **in order**. For each step: read the code first (the comments are the lesson), predict the output, then run it.

### Step 1 - Intuition with 2-D arrows (5 min)
```bash
uv run python step1_toy_vectors.py
```
Three arrows: A=(1,0), B=(3,0) (same direction, 3x longer), C=(0,3) (at right angles). Notice A vs B: L2 says "2.0 apart", cosine says "1.0 = identical direction". **Try:** change B to `[30.0, 0.0]` and re-run - which numbers change, which don't?

### Step 2 - The metrics by hand (10 min)
```bash
uv run python step2_manual_metrics.py
```
Open `similarity/metrics.py` side by side. You will see the slow loop version and the fast numpy version produce identical tables, and that normalise + dot = cosine.

### Exercise 1 - Halve the work (10 min)
Edit `exercises/exercise1_efficient_l2.py`, then run it; it checks your answer.
```bash
uv run python exercises/exercise1_efficient_l2.py
```

### Exercise 2 - Prove normalisation (5 min)
```bash
uv run python exercises/exercise2_verify_normalized.py
```

### Step 3 - Real embeddings, all metrics (10 min)
```bash
uv run python step3_embed_documents.py              # real embeddings from Ollama
uv run python step3_embed_documents.py --offline    # no Ollama; FAIL verdicts are expected
```
You should see three 4x4 tables and a PASS/FAIL line per metric. The expectation is that each metric pairs sentence 0 with 1 and 2 with 3; the original notebook (a different embedding model) reports exactly that. **Check what YOUR run says** - if a metric FAILs, that is a finding, not a bug: write down which one and why you think so. With `--offline` they FAIL, because counting words cannot see meaning.

### Step 4 - Your first search engine (10 min)
```bash
uv run python step4_query_search.py
uv run python step4_query_search.py --query "Which creatures live in webs?"
```
The question *"Who is responsible for a coding project and fixing others' mistakes?"* shares almost no words with sentence 0, yet we expect it to rank first (the notebook's model did). Try your own queries; also compare the rankings from cosine, dot and L2.

### Exercise 3 - Write the search function yourself (10 min)
```bash
uv run python exercises/exercise3_query_search.py            # tiny self-check
uv run python exercises/exercise3_query_search.py --real     # on the real sentences
```

### Step 5 - Let gemma3:4b answer (10 min)
```bash
uv run python step5_ask_gemma.py                    # retrieve top-2 sentences, then ask gemma3:4b
uv run python step5_ask_gemma.py --prompt-only      # just show the prompt (instant)
uv run python step5_ask_gemma.py --query "What is the capital of France?"
```
Analogy: an **open-book exam**. Your similarity search finds the right textbook page; gemma3:4b reads it and writes the answer. Read the printed prompt: the retrieved text is pasted in, and the instruction *"If the context does not contain the answer, reply exactly: I don't know"* is what stops the model from making things up. Work through the "THINGS TO TRY" list printed at the end. A 4B model on CPU may take 10-60 seconds per answer.

### Run the tests
```bash
uv run pytest -v
```
Tests use tiny hand-made vectors, so they need no model, and the Ollama client is tested against a fake local server, so they finish in a few seconds. Read `tests/test_metrics.py` - the last test, `test_dot_product_is_fooled_by_length_but_cosine_is_not`, is the whole lesson in 6 lines.

### Optional: Docker
```bash
docker build -t lab05-similarity .
docker run --rm lab05-similarity            # runs the tests
```

## 7. Reading the results - what should you expect?

* **Same direction, different length** (Step 1, A vs B): cosine = 1.0, L2 > 0, dot grows with length.
* **Diagonal of the tables:** L2 diagonal = 0 (distance to self); dot diagonal is *not* 0 (it is the squared length); cosine diagonal = 1.
* **Tables are symmetric:** score(a, b) = score(b, a). That is why Exercise 1 can skip half the work.
* **Ties in `--offline` mode:** when every score is 0, which document "wins" is arbitrary (Step 4 and Exercise 3 can disagree). That is a warning sign in real systems too.

## 8. Which metric should I use? (options, pick, reason)

| Option | Use when | Watch out |
|---|---|---|
| **Cosine similarity** | Text embeddings, "same topic" matching | Ignores length - fine for text, wrong if length carries meaning |
| Dot product | Vectors already normalised (then identical to cosine, and fastest), or recommenders where "magnitude = popularity" is intended | A long vector can beat a better-aligned short one |
| L2 distance | Image/geometric data where absolute position matters | Sensitive to vector length; equals cosine ranking only if normalised |

**My pick: cosine** (or dot product on pre-normalised vectors) for text. Use the metric your **embedding model was trained with** - the model's documentation says which. Mixing them is a silent quality bug.

## 9. Challenges (stretch)

1. Add a fifth sentence ("The sysadmin patched the memory leak on Friday.") - which sentence is its nearest neighbour?
2. Swap the embedding model (`EMBED_MODEL=mxbai-embed-large uv run python step3_embed_documents.py`, after `ollama pull`). Do rankings change? Do dimensions?
3. Implement **Manhattan (L1) distance** in `metrics.py` and add a test comparing it with `scipy.spatial.distance.cdist(..., "cityblock")`.
4. Remove the `search_document:` / `search_query:` prefixes in `embedder.py` and compare scores. How much do they matter?
5. Measure speed: time the loop vs numpy version on 1,000 random 768-d vectors. By how much does numpy win?

## 10. Common errors

| Symptom | Cause / fix |
|---|---|
| `Cannot reach Ollama at http://localhost:11434` | Start Ollama (open the app or `ollama serve`), or add `--offline` |
| `model "..." not found, try pulling it first` | `ollama pull nomic-embed-text` (or `gemma3:4b`) |
| Step 5 takes very long | Normal for a 4B model on CPU; use `--prompt-only` to skip the model call |
| Running inside Docker can't find Ollama | Use `-e OLLAMA_HOST=http://host.docker.internal:11434` |
| `ModuleNotFoundError: similarity` | Run commands from the lab's top folder |
| `ValueError: cannot normalise a zero vector` | A vector of all zeros has no direction; check your input |
| Exercise says `NotImplementedError` | That is the placeholder - replace it with your code |

## 11. Going to production

See [PRODUCTION.md](PRODUCTION.md) for the production guide and the challenges teams hit when scaling similarity search.

## 12. Conclusion

* An embedding is a point (arrow) in space; **similar meaning = nearby / same direction**.
* **L2** measures how far apart the tips are, **dot product** rewards direction *and* length, **cosine** measures direction only.
* **Normalise once** and cosine becomes a cheap dot product - which is how real vector databases work.
* The metric is a design decision, not a detail: test it on your own data.
* You now know what a vector database computes under the hood. Lab 04 puts it to work inside a RAG app.

**Self-check questions:** (1) Why is `dot(a, a)` never 0 but `L2(a, a)` always 0? (2) A and B point the same way, B is 10x longer - what are cosine(A,B) and the dot-product ranking effect? (3) Why does the lab negate the dot product to make a "distance"? (4) Why must the query and documents be embedded by the *same* model?
