# Lab 11 - AI Nutrition Coach: From Meal Photo to Calories
### gemma3:4b (vision) + nomic-embed-text + ChromaDB + FastAPI, all running on your Mac

**Time:** 45-60 min | **Level:** beginner | **Needs:** a Mac terminal, [pyenv](https://github.com/pyenv/pyenv) with Python 3.14+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) running locally. No API key, no cloud, no Docker.

**Verified:** 30 offline tests pass (fake model + fake embeddings; Python 3.14.6, `chromadb 1.5.9`, `ollama 0.6.5`; 1 real-model test auto-skips). **Not yet confirmed** (the authoring sandbox had no Mac and no Ollama): real `gemma3:4b` answers on real photos, and the real `nomic-embed-text` distances, so the `MAX_DISTANCE = 0.45` limit is a starting guess. Run Section 7, and if good matches get rejected, raise it (Exercise 3).

---

## 1. Problem statement

You want to know how many calories are on your plate, but typing every food into a tracker app is slow, so people stop doing it. What if you could **take a photo and get the numbers**?

Photo-to-calories is harder than it looks. A small AI model can *recognise* "fries", but it is only so-so at *calories*: it will confidently say 230 one time and 410 the next. So we build it the way a careful human would: **the AI looks, a reference table does the maths.**

## 2. Objectives - what you will learn

1. Send an **image** to a local multimodal LLM (`gemma3:4b`) using **Ollama**.
2. Force a model to answer in **valid JSON** (structured output with a pydantic schema).
3. Turn text into **embeddings** (`nomic-embed-text`) and search **by meaning** with **ChromaDB**.
4. **Ground** an AI answer in trusted data, and fall back honestly when the data has no answer.
5. Build a small **web app** with **FastAPI** + an HTML template.
6. **Test AI code without AI**, using fakes.

## 3. The solution we build

```
 meal.jpg
    | Stage 1  prepare_image      shrink + convert to JPEG (Pillow)
    v
 clean JPEG  --base64-->  text
    | Stage 2  detect_foods       gemma3:4b LOOKS at the photo, replies in JSON
    v
 [{"name":"fries","portion_grams":120,"estimated_calories":370}, ...]
    | Stage 3  build_report       nomic-embed-text + ChromaDB find "fries" ~ "french fries" in the
    |                             nutrition table; calories = kcal_per_100g x grams / 100
    |                             (no match? keep the AI's guess and FLAG it)
    v
 report: items + totals (kcal, protein, carbs, fat)
    | Stage 4  coach_advice       gemma3:4b writes 2-3 tips for YOUR goal
    v
 app.py (FastAPI page)  <-- calls -->  nutrition_coach.analyze_meal()
```

| File | Role |
|---|---|
| `setup_mac.sh` | One-time setup: picks your newest pyenv Python 3.14+, pulls the models, runs `uv sync` and the tests. |
| `step1_see_food.py` | **Step 1.** One photo to gemma3:4b, print the raw answer. |
| `starter/step2_nutrition_search.py` | **Exercise**: 2 TODO blanks to finish. |
| `step2_nutrition_search.py` | **Step 2.** The finished exercise: search the nutrition table by meaning. |
| `nutrition_coach.py` | **The brain** (Stages 1-4, steps 3-4). Read this one slowly. Also runs from the terminal. |
| `app.py` | **Step 5.** The web page. No AI logic inside. |
| `templates/index.html`, `static/style.css` | The page and its look (heavily commented). |
| `data/nutrition_db.csv` | 58 common foods: calories, protein, carbs, fat, fibre per 100 g. |
| `data/photos/` | Put your own meal photos here (git-ignored). |
| `tests/` | 31 tests (30 run offline, 1 needs real Ollama). |
| `pyproject.toml` | Dependencies, managed by **uv** (never `pip`). |

> **Nutrition values are rounded teaching figures** (based on commonly published food-composition data such as USDA FoodData Central, typed in by hand). Good enough to learn with; do not use them for medical decisions.

## 4. Concepts (with analogies)

| Concept | Plain meaning | Analogy |
|---|---|---|
| **Multimodal LLM** | A model that reads text *and* images | A doctor who reads the chart *and* looks at the X-ray |
| **gemma3:4b** | Google's open 4-billion-parameter model with vision | A quick junior assistant with good eyes, so-so arithmetic |
| **Ollama** | Runs models on your laptop, serves them at `localhost:11434` | A private librarian living in your Mac |
| **Base64** | Binary data written as plain letters so it can travel in JSON | Dictating a photograph over the phone, letter by letter |
| **Structured output** | You hand the model a JSON "form"; it must fill the boxes | A tax form instead of a blank sheet of paper |
| **Embedding** | A list of 768 numbers that captures a text's *meaning* | GPS coordinates for ideas: "fries" and "french fries" are neighbours |
| **Vector database (Chroma)** | Finds stored items whose coordinates are closest to the query | A library shelved by topic, not by spelling |
| **Cosine distance** | 0 = same meaning, bigger = less alike | The angle between two compass needles |
| **Grounding** | Using trusted data instead of the model's memory | The waiter looks calories up on the printed menu, not from memory |
| **Fallback** | A safe second choice when the first has no answer | Spare tyre, clearly marked "not for long trips" (the `AI guess` tag) |
| **Temperature** | Randomness of the answer (0 = steady) | How adventurous a chef is with the recipe |
| **FastAPI route** | A Python function wired to a web address | A reception desk: each desk (address) handles one kind of request |
| **Template (Jinja2)** | HTML with `{{ blanks }}` filled in by Python | A form letter: "Dear {name}" |
| **Fake in tests** | A stand-in that answers predictably | Crash-test dummy |

## 5. Why this tech stack

| Choice | Options considered | Our pick and why |
|---|---|---|
| Vision + chat model | `gemma3:4b` / `llama3.2-vision` / Claude API | **gemma3:4b**: you chose it; free, private (meal photos are personal), one model for both looking and chatting, works offline. Trade-off: a 4B model is weaker than cloud models on portion sizes. |
| Embeddings | `nomic-embed-text` / `sentence-transformers` | **nomic-embed-text**: you chose it; already inside Ollama, so nothing extra to install. |
| Vector DB | ChromaDB / plain NumPy / SQLite | **ChromaDB**: it is the open-source standard you meet in RAG projects. Honest note: for 58 rows, NumPy would also work (see lab 05); we use Chroma to learn the tool. In memory, no files to manage. |
| Web framework | FastAPI / Flask (the original) | **FastAPI**: your team default; automatic input validation, and the same skills carry to the production APIs you will build. Flask would also be fine here. |
| UI | Jinja2 template / React | **Jinja2 template**: one HTML file, no build step. React belongs in the production guide. |
| Rendering AI text | build HTML from the model's text / show structured data | **Structured data + template**: the original lab used regexes plus `\|safe`, which lets a model (or a prompt-injected photo!) inject HTML. Ours escapes everything. Tested. |
| Package manager | uv / pip | **uv**: faster, reproducible via `uv.lock`. |
| Database | none | Nothing needs to be saved between visits, so SQLite would be clutter. |
| Docker | skipped | Ollama on a Mac cannot use the GPU inside Docker, so local is faster for learning. |

> **Not used on purpose:** the original IBM lab used `ibm-watsonx-ai` with Llama 4 Maverick, Flask and `apt` commands. This lab uses **no IBM services or models**, and all package versions are "latest" (`>=`), not pinned.

## 6. Prerequisites (Mac)

```bash
# Check what you have (nothing here installs Python for you)
pyenv versions            # you need some 3.14.x (or newer) in the list
uv --version
ollama --version
```
Missing something? `brew install pyenv uv` and `brew install --cask ollama` (open the Ollama app once so the server starts).

## 7. Let's build it - step by step

**Step 0 - Setup (once).** From this folder:
```bash
bash setup_mac.sh
```
It finds your newest installed Python 3.14+, pulls `gemma3:4b` (~3.3 GB) and `nomic-embed-text` (~270 MB), runs `uv sync`, then runs the offline tests. All green = ready. Prefer doing it by hand? Open the script: it is 6 commands with comments.

Take a photo of a meal with your phone, AirDrop it, and save it as `data/photos/lunch.jpg`.

**Step 1 - Make the model *see*.**
```bash
uv run python step1_see_food.py data/photos/lunch.jpg
```
Read the answer. Run it twice: the wording changes. Free text is hard for a program to use, which is why Stage 2 asks for JSON.

**Step 2 - Search by meaning (exercise).** Open `starter/step2_nutrition_search.py`, fill the two `TODO` blanks (about 8 lines), then run:
```bash
uv run python starter/step2_nutrition_search.py
```
Stuck? Compare with `step2_nutrition_search.py`. Notice the distance for `"a bowl of rocks"` versus `"spaghetti"`: that gap is how the app knows a food is *not* in the table.

**Step 3 - Read the brain.** Open `nutrition_coach.py` and read top to bottom; every stage has comments. Then run the whole pipeline in the terminal:
```bash
uv run python nutrition_coach.py data/photos/lunch.jpg weight_loss
```
Look at the `[table: ...]` / `[AI guess ...]` tag on each line.

**Step 4 - Run the tests.**
```bash
uv run pytest -v
```
They use fakes, so they finish in about a second. Read `tests/conftest.py` to see how `FakeOllama` pretends to be the model.

**Step 5 - Launch the web app.**
```bash
uv run uvicorn app:app --reload
```
Open <http://127.0.0.1:8000>, upload your photo, pick a goal, press **Analyse my meal**. The first request is slower (it loads the model and builds the table); later ones are faster. Stop the server with `Ctrl+C`.

**Step 6 - (optional) Test the real models.**
```bash
uv run pytest -m model -v
```

## 8. Exercises

1. **Swap the model.** In `nutrition_coach.py` change `VISION_MODEL` to another vision model you have pulled (e.g. a larger `gemma3` size if your Mac has enough memory, or `llama3.2-vision`). Compare speed and portion-size accuracy on the same photo. Note it needs `ollama pull` first.
2. **Tune the parameters.** Change `temperature` in `detect_foods` (0 vs 0.8). Run the same photo 3 times each. What changes?
3. **Tune the trust limit.** Set `MAX_DISTANCE` to 0.2, then 0.7. Which foods flip between `table` and `AI guess`? Which setting gives *wrong* matches?
4. **Grow the table.** Add 5 foods you eat at home to `data/nutrition_db.csv` (keep the same columns). Photograph them.
5. **Use the portion hint.** The table has `typical_serving_g`. When the model's `portion_grams` is 0, fall back to it. Add a test first.

## 9. Taking it to production

**What changes** (this lab is deliberately *not* production grade):

| Lab shortcut | Production version |
|---|---|
| Table embedded in memory on first request | Persistent Chroma (or pgvector), built once offline in a deploy job |
| 58-row CSV | A licensed, versioned food database (USDA FoodData Central, branded-food data), with units and allergens |
| Local gemma3:4b on one Mac | A GPU inference server (vLLM / hosted API) behind a queue; the web app never waits on the model inside a request |
| Page reload for results | React front end calling a JSON API (`POST /api/analyze`), progress states, retries |
| No users, nothing saved | Auth, a database (SQLite -> Postgres), meal history, per-user goals |
| `print` and tracebacks | Structured logs, metrics (latency, error rate, % "AI guess" items), alerts |
| No uploads policy | Size/type limits (we have 8 MB), virus scan, delete photos after processing, privacy notice |

**Challenges you will meet when you scale:**

1. **Latency.** A 4B model takes 10-60 s on a laptop. Fix: smaller images, GPU serving, background jobs with a "processing..." status, caching by image hash.
2. **Throughput.** One local model handles one request at a time. 100 users = 100 waiting. Fix: queue + worker pool + autoscaling.
3. **Accuracy.** Vision models misjudge portion size and hidden ingredients (oil, sugar, sauce). Fix: ask for a reference object, let users correct the list, measure error against labelled meals, show a range instead of one number.
4. **Hallucination and drift.** A model update can silently change answers. Fix: pin model versions, keep a regression set of photos with expected ranges, run it in CI.
5. **Matching quality.** Embeddings can match "chocolate milk" to "milk". Fix: add re-ranking or a confirmation step, log low-confidence matches, review them weekly.
6. **Privacy and safety.** Meal photos and health goals are sensitive data. Diet advice can harm people with eating disorders or medical conditions. Fix: encryption, retention limits, clear disclaimers (we show one), and review of advice prompts with a qualified professional.
7. **Cost.** Per-request GPU or API cost grows linearly. Fix: cache, batch, right-size the model, measure cost per analysis.
8. **Security.** Uploaded images can carry hidden text that tries to steer the model (prompt injection). We never render AI output as raw HTML and never let it trigger actions; keep it that way.

## 10. Conclusion

You built a complete AI application: a vision model that **looks**, an embedding search that **finds the right entry in trusted data**, simple maths that **computes**, and a second model call that **explains**. The big lesson is architectural: **don't ask one model to do everything**. Give each job to the tool that is best at it, and tell the user honestly when you had to guess.

Where to go next: meal history in SQLite, user corrections that improve matching, a React front end, or turning the nutrition search into a full RAG chatbot (lab 08).

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot reach Ollama` | Open the Ollama app, or run `ollama serve` in another terminal. |
| `Missing Ollama model(s)` | `ollama pull gemma3:4b` and `ollama pull nomic-embed-text`. |
| First request takes minutes | The model is loading into memory; later requests are faster. Close memory-hungry apps. |
| Every food shows `AI guess` | `MAX_DISTANCE` is too strict for your embeddings, or the food is not in the table. Print the `distance` values (Exercise 3). |
| `setup_mac.sh`: no Python 3.14 | Run `pyenv versions`. Install one yourself with `pyenv install 3.14`, then re-run. |
| Weird answers on a blurry photo | Retake it from above, in good light, closer to the plate. |

## 12. Original lab differences (for your reference)

| Original IBM lab | This lab |
|---|---|
| `ibm-watsonx-ai`, Llama 4 Maverick (cloud) | Ollama `gemma3:4b`, local |
| Model guesses all calories | Table-grounded calories, model guess as a flagged fallback |
| Flask + regex-to-HTML + `\|safe` | FastAPI + structured data + auto-escaping template |
| `apt` / Ubuntu / Cloud IDE | Mac, pyenv, uv, Homebrew |
| Pinned package versions | Latest versions, locked in `uv.lock` |
| No tests | 31 tests |
