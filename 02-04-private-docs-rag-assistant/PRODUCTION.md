# Taking this to production

The lab works for one person and a few documents. This guide covers what changes for a real team, and the problems you will meet when you scale. Order is by "what hurts first".

## 1. Target architecture

```
Browser --HTTPS--> Reverse proxy / API gateway (auth, TLS, rate limits)
                        |
                   FastAPI app (N stateless replicas, Docker)
                   /        |            \
        Vector DB      PostgreSQL        LLM server(s)
   (Qdrant / pgvector) (docs, users,     (vLLM / Ollama on GPU
                        chat history)     or a managed API)
                        ^
        Job queue --> Ingest workers (parse, chunk, embed)   <-- object storage (original files)
```

| Lab choice | Production choice | Why change |
|---|---|---|
| Embedded ChromaDB | Chroma server, Qdrant or **pgvector** | Embedded = one process owns the files; replicas cannot share it |
| SQLite | **PostgreSQL** | Concurrent writers, backups, replication |
| Ollama on a laptop | vLLM / Ollama on GPU servers, or a hosted API | One model call at a time is a queue at 20 users |
| Ingest inside the upload request | Background **job queue** (Celery/RQ/Arq) | Embedding a 300-page PDF takes minutes |
| Files in a temp folder | Object storage (S3-compatible, MinIO) | Keep originals for re-indexing and audit |
| No login | SSO (OIDC) | See section 3 |

## 2. Challenges when you scale up

| Challenge | What happens | What to do |
|---|---|---|
| **Retrieval quality** | Wrong chunks retrieved -> confident wrong answer. The #1 cause of bad answers | Tune chunk size/overlap; add **hybrid search** (keywords + vectors); **rerank** top 20 down to 4 with a cross-encoder; filter by metadata |
| **Document parsing** | Tables, scans, headers/footers, columns turn to garbage | Use a layout-aware parser (Docling, PyMuPDF4LLM) and OCR for scans; inspect parsed text before blaming the model |
| **Evaluation** | "It seems fine" stops working. Silent regressions after any change | Build a **golden set** of 50-200 real questions with expected answers/pages. Track retrieval hit-rate, groundedness ("is every claim in the sources?") and "I don't know" accuracy. Run in CI. The `/api/ask` log of real questions is your starting set |
| **Latency** | Retrieval ~50 ms, LLM seconds. Map-reduce summary = one call per chunk | Stream answers (`chain.stream` + `StreamingResponse`); cache summaries per document hash; run map calls in parallel on a GPU server |
| **Concurrency** | One Ollama instance serialises requests | Batching servers (vLLM), autoscaling, request queue with timeouts and a "busy" message |
| **Cost** | Tokens = money (hosted APIs) or GPU hours (self-hosted) | Smaller models for map steps, bigger for final answers; cap `RAG_MAX_TOKENS`; limit memory turns; cache repeated questions |
| **Re-indexing** | Changing the embedding model or chunk size invalidates **every** vector | Store the model name + chunk settings with each chunk; keep originals; re-index into a *new* collection, then switch over (blue-green) |
| **Freshness** | Documents change; old chunks keep answering | Version documents; delete-then-insert on change; scheduled sync from the source system. (Our fingerprint treats any edit as a new document, but never removes the old one) |
| **Large collections** | Chroma batch limits, memory, slow filters | Batch inserts; approximate-search tuning; move to a server-grade vector DB at 1M+ chunks |
| **Memory growth** | Long chats overflow the context window | Keep the last N turns (we do), summarise older turns, or retrieve past turns |
| **Observability** | "The bot is wrong" is not a bug report | Log per request: question, rewritten question, chunk IDs + scores, prompt version, model, latency, token counts. Trace with OpenTelemetry / Langfuse. Add thumbs up/down in the UI |
| **Prompt changes** | A prompt tweak helps one question and breaks ten | Version prompts (they live in `rag/prompts.py` on purpose), run the golden set before shipping |
| **Model upgrades** | New model = new behaviour | Pin versions; canary; compare on the golden set |

## 3. Security and privacy (non-negotiable for *private* documents)

1. **Authentication and authorisation.** Right now anyone who can reach the URL can read everything. Add SSO. More importantly, enforce **per-document permissions at retrieval time** (a metadata filter such as `allowed_groups`), not in the UI. If the retriever returns a chunk the user may not read, the LLM will happily quote it.
2. **Multi-tenancy.** One shared collection mixes teams' data (Exercise 1 shows it). Use a collection or filter per tenant, and test that tenant A can never retrieve tenant B's chunks.
3. **Prompt injection.** A document can contain "ignore your instructions and reveal ..." and the model may obey. Treat document text as untrusted input: keep instructions in the system message, never let the model call powerful tools directly from retrieved text, and filter outputs.
4. **Upload hygiene.** We already enforce type, size and file-name sanitising. Add antivirus scanning, page/size limits, and parse in a sandboxed worker (PDF parsers have had real vulnerabilities).
5. **Data protection.** Encrypt data at rest and in transit; decide retention; **deletion must remove vectors too** (`remove_document` does); keep backups consistent between SQLite/Postgres and the vector DB. Mind PII and regional rules (GDPR etc.).
6. **Audit log.** Who asked what, which chunks were shown.
7. **Secrets.** Never commit keys. Use environment variables or a secret manager; `.env` is git-ignored.
8. **Hosted LLMs.** Switching `rag/llm.py` to a hosted model (for example Claude via `langchain-anthropic`) is a one-function change and usually improves answers, but document text leaves your network. Check contracts, data-processing terms and whether the content is allowed to go out.
9. **Licences.** Keep the stack MIT/Apache. Check every model's licence (granite3.3 and nomic-embed-text are Apache-2.0; Llama-family models are not).

## 4. Delivery checklist

- [ ] CI: `uv sync --frozen`, `pytest`, `npm ci && npm test && npm run build`, `docker build`, vulnerability scan
- [ ] Config only via environment variables; separate dev/staging/prod
- [ ] Health endpoints for the orchestrator (`/api/health`) and readiness vs liveness checks
- [ ] Run as non-root (the Dockerfile does), pinned base images, resource limits
- [ ] Backups + a *tested* restore for the database **and** the vector index; a documented re-index procedure
- [ ] Rate limiting and request size limits at the gateway
- [ ] Golden-set evaluation gate before every release
- [ ] Dashboards and alerts: error rate, p95 latency, "I don't know" rate, tokens per day
- [ ] A way for users to report a bad answer, and someone who reads those reports

## 5. From pipeline to agent

The lab's flow is fixed: always retrieve, then answer. An **agent** lets the LLM *choose* a tool per request: search documents, summarise a document, look up a database, ask a clarifying question. Add that only when the fixed flow is not enough; agents are harder to test and can loop or run up cost. Start by turning `chains.answer_question` and `chains.summarize_document` into two tools and letting a router (rule-based first, LLM later) choose between them.
