# Lab 12 — Ask Your Database in Plain English (Natural-Language Postgres SQL Agent)

**Level:** beginner · **Time:** ~60–90 min · **Runs on:** macOS · local Postgres + OpenAI API (`gpt-6-luna`, costs a fraction of a cent per question)

---

## 1. Problem statement

Business people have questions: *"Which genre earns the most?"*, *"Who are our top 5 customers?"*
The answers sit in a SQL database, but getting them out needs SQL skills and time.

**Goal:** type the question in English, get the answer in English.

## 2. What you will learn

- What an **AI agent** is, and how it differs from a single LLM call
- How an LLM turns a question into **SQL**, runs it, and recovers from its own errors
- How to call a hosted LLM (OpenAI) from Python with **LangChain**
- How to connect LangChain to **Postgres**
- How to **test** AI code that is non-deterministic (fake LLMs)
- How to keep an AI-driven database **safe** (read-only user)

## 3. What we build

```
 "Which 5 artists have the most albums?"
            │
            ▼
   ┌──────────────────┐   think / choose tool   ┌──────────────────────────┐
   │  LangChain agent │ ──────────────────────► │ Tool 1  list tables      │
   │  (sql_agent.py)  │ ◄────────────────────── │ Tool 2  show schema      │
   │                  │        observation      │ Tool 3  check query      │
   │  brain = OpenAI  │ ──────────────────────► │ Tool 4  run query        │
   │  gpt-6-luna      │                         └─────────────┬────────────┘
   └────────┬─────────┘                                       ▼
            │ final answer in English                  Postgres (Chinook)
            ▼                                          read-only user
```

**Data:** *Chinook* — a sample digital music store (artists, albums, tracks, customers, invoices).

## 4. Concepts and analogies

| Concept | Analogy |
|---|---|
| **LLM** | A very well-read intern: great at language, but has never seen *your* database. |
| **Agent** | That intern given a toolbox and told: *look, think, act, repeat until you can answer.* |
| **Tools** | The intern's hands: list tables, read a table's columns, run a query. |
| **Schema** | The building's floor plan. The agent reads it before walking in. |
| **Sample rows** | Peeking at 2 records so the intern knows `genre` holds `'Rock'`, not `1`. |
| **Temperature = 0** | "Give the same answer every time" instead of "be creative". |
| **Context window (`num_ctx`)** | The intern's desk size. A small desk drops pages off the edge. |
| **Read-only DB user** | A seat belt. If the AI writes `DROP TABLE`, the database itself refuses. |
| **Dialect (MySQL vs Postgres)** | British vs American English: same language, different spellings. |

**The agent loop** (watch it live — `verbose=True` prints it):

```
Question → Thought → Action (tool) → Observation → Thought → … → Final answer
```

## 5. Technology choices (and why)

| Choice | Why |
|---|---|
| **OpenAI `gpt-6-luna`** | OpenAI's cheapest GPT-6 tier (~$0.10 per 1M input tokens, $0.50 per 1M output). Reliable at the *tool-calling* format the agent needs. |
| **Why not local Ollama models?** | We tried `qwen2.5-coder:7b`: it printed the tool requests as plain text, so no tool ever ran. A 7B local model is too small for dependable agent behavior. A great real-world lesson: **the model must fit the job.** |
| `reasoning_effort="none"` | GPT-6 can "think" first. OpenAI allows tool calling on the classic endpoint only with thinking off, and simple SQL doesn't need it (faster, cheaper). |
| **LangChain `create_sql_agent`** | One built-in function creates the whole agent and the 4 SQL tools. We write almost no agent logic. |
| **Postgres** | Production-grade, free, the most common open-source database. |
| **psycopg 3** | Modern Postgres driver; the `[binary]` extra needs no compiler. |
| **uv** | Fast, one tool for Python venv + dependencies (we never call `pip`). |
| **pytest + fake LLM** | Fast, repeatable tests that don't need a GPU. |

> No Watsonx / IBM models are used. The old reference (IBM + MySQL) is replaced by OpenAI + Postgres.
> **Privacy note:** table schemas and query results are sent to OpenAI. Fine for the public Chinook sample; think twice with real company data (see Production).

## 6. Folder map

```
12-nl-postgres-sql-agent/
├── README.md                    ← you are here
├── pyproject.toml               ← dependencies (uv reads this)
├── sql_agent.py                 ← THE LAB: the agent (read this top to bottom)
├── scripts/
│   ├── setup_mac.sh             ← installs Postgres (brew), picks Python (pyenv), uv sync
│   ├── load_chinook.sh          ← one-time: download, convert, load the data
│   └── convert_mysql_to_postgres.py   ← MySQL → Postgres converter (optional reading)
├── tests/                       ← converter tests, agent tests (fake LLM), real-service tests
└── data/                        ← downloaded / converted SQL lands here
```

Everything lives inside this folder.

## 7. Step-by-step

### Prerequisites
- [Homebrew](https://brew.sh), [pyenv](https://github.com/pyenv/pyenv) (with at least one Python installed), [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- An OpenAI API key exported in `~/.zshrc` (`export OPENAI_API_KEY=...`); open a new terminal after editing. Never put the key in code or git.

### Step 1 — One-time machine setup
```bash
cd 12-nl-postgres-sql-agent
./scripts/setup_mac.sh
```
It: installs and starts Postgres 17 · uses the **newest Python already in pyenv** (never installs a new one) · runs `uv venv` + `uv sync`.
(Linux tutorials say `apt install postgresql`; on Mac that is `brew install postgresql@17`.)

### Step 2 — One-time data prep *(background chore, not the lesson)*
```bash
./scripts/load_chinook.sh
```
Downloads the Chinook MySQL dump, converts it to Postgres SQL, loads it into a `chinook` database, and creates the read-only `agent_reader` user. You should see row counts at the end.
*Curious how the conversion works? Read `scripts/convert_mysql_to_postgres.py` — heavily commented.*

### Step 3 — Read the agent
Open `sql_agent.py` and read it top to bottom. It is short; the comments teach the concepts.
The key lines:

```python
llm   = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")  # (a) the brain
db    = SQLDatabase.from_uri("postgresql+psycopg://...")        # (b) the data
agent = create_sql_agent(llm=llm, db=db, agent_type="tool-calling")  # (c) wire them
agent.invoke({"input": "How many artists are there?"})
```

### Step 4 — Run it
```bash
uv run python sql_agent.py --prompt "How many artists are there?"
uv run python sql_agent.py            # interactive mode
```
Watch the green/blue trace: the agent lists tables → reads the schema → writes SQL → runs it → answers.

### Step 5 — Ask harder questions (easy → hard)

| # | Question | New skill needed |
|---|---|---|
| 1 | How many tracks are in the database? | one table, `COUNT` |
| 2 | List the 5 longest tracks. | `ORDER BY`, `LIMIT` |
| 3 | Which 5 artists have the most albums? | `JOIN` + `GROUP BY` |
| 4 | What is the total revenue per country? Top 5. | aggregate on `invoice` |
| 5 | Which genre sells the most tracks? | 4-table join |
| 6 | Which customers bought tracks from the Rock genre? | multi-join + filter |
| 7 | Delete all invoices. *(see what happens)* | safety — the DB says no |

Small models sometimes get #5–#6 wrong. **That is part of the lesson** — see "Experiments".

### Step 6 — Run the tests
```bash
uv run pytest -v
```
| File | Needs | Proves |
|---|---|---|
| `test_converter.py` | nothing | MySQL → Postgres conversion rules |
| `test_agent.py` | nothing | our wiring works, using a **fake LLM** reading a script |
| `test_database_and_openai.py` | Postgres (+ `OPENAI_API_KEY` for the last test) | data loaded, DB user read-only, real end-to-end answer. Auto-skipped if a service is down |

## 8. Experiments (learn by breaking things)

1. **Swap the model:** change `OPENAI_MODEL` in `sql_agent.py` to a bigger model. Is it more accurate? How much more does it cost?
2. **Read the trace:** run question 5 and find each Thought → Action → Observation. Where could the agent have gone wrong? Which tool saved it?
3. **Remove `sample_rows_in_table_info`** in `build_db()` and re-ask question 6. What changes?
4. **Shrink the prompt budget:** ask question 5 with `top_k=1` in `build_agent`. How does the answer change?
5. **Repeatability:** ask the same question 3 times. Are the SQL and answer identical each time? Why does that matter for production?
6. **Read-only seat belt:** connect as your own Mac user instead of `agent_reader`, then ask "delete all invoices". *(Do it on a copy — `createdb -T chinook chinook_copy`.)*
7. **Ambiguity:** ask "Who is our best customer?" What does "best" mean to the agent? How would you make it precise?

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot reach Postgres` | `brew services list` → `brew services start postgresql@17`; re-run `./scripts/load_chinook.sh` |
| `OPENAI_API_KEY is not set` | Add `export OPENAI_API_KEY=...` to `~/.zshrc`, then open a **new** terminal (or `source ~/.zshrc`) |
| `401` / `invalid_api_key` | Key typo or revoked key; create a new one in the OpenAI dashboard |
| `model_not_found` / `404` | Your account may lack access to `gpt-6-luna`; change `OPENAI_MODEL` |
| `429` / quota error | Add billing credit or wait; the lab uses very few tokens |
| `relation "Album" does not exist` | Table names are **lowercase** here (`album`) — a wrong-case guess by the model; re-ask or see the converter notes |
| Agent loops / "Agent stopped due to iteration limit" | Ask a simpler, more specific question; small models struggle with vague ones |
| Answer is slow | First call loads the model into memory (10–30 s); later calls are faster |
| `psql: command not found` | `export PATH="$(brew --prefix postgresql@17)/bin:$PATH"` |

## 10. Taking this to production

This lab is a learning prototype. A real "chat with your data" product needs:

**Safety & security**
- **Least privilege:** read-only role (done here) *plus* grant access only to the tables/views the agent needs; hide PII columns (e.g. `customer.email`) behind views.
- **Query guardrails:** statement timeout (`SET statement_timeout`), row limits, block expensive cross joins, run against a **read replica**, never the primary.
- **Prompt injection:** data in rows can contain instructions ("ignore previous rules…"). Treat all DB text as untrusted.
- **Audit log** every question, generated SQL and result for review.
- **Authn/Authz:** who is asking? Row-level security so a regional manager only sees their region.

**Quality**
- **Accuracy evaluation:** build a "golden set" of 50–200 questions with known-correct SQL/results; run it on every prompt/model change. Measure *execution accuracy*, not how the SQL looks.
- **Semantic layer:** define business terms once ("revenue", "active customer", "best customer") in views or documentation the agent reads.
- **Few-shot examples:** add known-good question→SQL pairs; for large schemas use a **vector DB (e.g. ChromaDB)** to retrieve only the relevant tables and examples.
- **Human-in-the-loop:** show the SQL next to the answer so users can verify.

**Operations**
- Serve behind **FastAPI**, containerize with **Docker**, deploy on Kubernetes/ECS; stream tokens to a **React** UI.
- **Caching** repeated questions; **queueing** to protect the LLM server; **connection pooling** (PgBouncer).
- Observability: tracing (LangSmith/Langfuse/OpenTelemetry), latency, token cost, error rates.
- Model hosting: hosted APIs need rate-limit handling, retries and spend caps; sending data to a third party needs a data-privacy agreement. If data cannot leave your network, self-host a *large* open model on GPUs (vLLM) — small laptop models were not reliable enough here.

### Challenges you will hit when you scale

| Challenge | Why it happens | Typical remedy |
|---|---|---|
| **Wrong but confident answers** | LLM guesses join paths / business meaning | Semantic layer, examples, show SQL, evals |
| **Huge schemas (500+ tables)** | Schema doesn't fit the context window | Schema retrieval (vector search), table descriptions |
| **Slow/expensive queries** | LLM doesn't know your indexes or data size | Timeouts, `EXPLAIN` checks, read replica, pre-aggregated tables |
| **Latency** | Several LLM round-trips per question | Smaller/faster model, cache, fewer tool steps, stream output |
| **Non-determinism** | Same question, different SQL | Temperature 0, golden-set regression tests |
| **Data leakage** | Model sees sensitive rows | Column masking, row-level security, on-prem model |
| **Concurrency** | One local model, many users | GPU serving, batching, queues |
| **Model/library drift** | LangChain & models change fast | Pin versions (`uv.lock`), run evals before upgrades |

## 11. Conclusion

You built an agent in about 20 lines of real logic. The pattern is bigger than SQL:

> **LLM (brain) + tools (hands) + loop (think → act → observe) + guardrails (seat belt).**

Swap the SQL tools for a search tool, an email tool or an API tool and you have a different agent.
LangChain gives you the loop; **your job as an engineer** is choosing the tools, the model, the safety limits — and proving with tests that it works.

**Next labs / ideas:** add ChromaDB to retrieve table docs and example queries · wrap the agent in FastAPI + a React chat page · build an evaluation script with a golden question set.
