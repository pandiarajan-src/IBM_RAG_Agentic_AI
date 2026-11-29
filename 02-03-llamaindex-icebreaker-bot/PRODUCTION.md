# Taking the Icebreaker Bot to Production

**Analogy:** the lab is a pocket notebook of five friends' details: you know them, you wrote the notes, nobody else reads it. Production is a contact database used by a whole sales team: you need permission to hold each person's details, notes must stay current, access must be controlled, and every message the assistant suggests carries your company's name.

## 1. What changes

```
Lab:         Browser -> Gradio -> [ChromaDB folder] -> Ollama (laptop: embeddings + chat LLM)

Production:  Browser -> Load balancer (TLS, SSO)
                  -> React or Gradio UI
                  -> FastAPI service (auth, rate limit, guardrails, logging)
                       -> Retrieval: vector DB server (+ keyword index, reranker)
                       -> Embedding + LLM serving (Ollama/vLLM on a GPU host, or a hosted API, behind a gateway: retries, budgets, caching)
             Data source (consented / licensed) -> Ingestion workers (queue)
                  -> clean, redact -> chunk -> embed -> vector DB
                  -> Postgres (people registry, consent, audit log) + secrets manager
```

## 2. Deployment guide (small internal rollout)

1. **Build and push:** `docker build -t registry.example.com/icebreaker:1.0.0 .` then push. Tag by version, never `latest`. The Dockerfile installs from `uv.lock`, so builds are repeatable.
2. **Secrets:** keep any API keys (e.g. if you switch to a hosted LLM) in a secrets manager and inject them at runtime. Never bake them into the image or commit `.env`.
3. **Run embeddings as a service:** Ollama (chat + embeddings) on a host with `OLLAMA_HOST=0.0.0.0` on a private network (it has no authentication), or switch to a hosted embedding API. Keep one embedding model per collection.
4. **Run ChromaDB as a server** (`chroma run` or its Docker image) on a persistent disk and connect with `chromadb.HttpClient(...)` in `icebreaker/index.py`. The embedded folder mode supports one process only.
5. **Back up** the vector DB volume. The source profiles (with consent records) are the source of truth: with them you can always rebuild the index.
6. **Put a reverse proxy in front** for TLS and add login (SSO/OIDC). Mount Gradio inside FastAPI with `gr.mount_gradio_app(...)`, or replace it with React.
7. **Lock down the UI:** remove the free-text "add a profile" box from end-user builds; ingestion becomes an admin or automated job.
8. **Set budgets:** per-user rate limit, `max_tokens` cap, a spend alert if you use a hosted API.
9. **Health checks and logs:** probe `/` on the app and `/api/v2/heartbeat` on Chroma; log request ids, latency and token counts, not the profile text.
10. **Roll out** to a pilot group, watch the metrics in section 4, then widen.

## 3. Challenges when you scale up

| # | Challenge | Why it bites | What to do |
|---|---|---|---|
| 1 | **Where the profile data comes from** | Scraping LinkedIn breaks its terms and invites lawsuits; scraper APIs disappear overnight | Use data people gave you (CRM, event registration, opt-in forms), official partner APIs, or licensed data; get legal review before building a pipeline |
| 2 | **Privacy and consent** | Profiles are personal data (GDPR, CCPA). People did not agree to be profiled by your bot | Lawful basis and consent per person, notice, deletion on request (`remove_person` is your starting point), retention limits, a record of who loaded what |
| 3 | **Data leaves your network** | Profile text goes to the Ollama server in every prompt (local by default; a risk if that server is remote or you switch to a hosted API) | Keep Ollama on a private network, minimise what you send, redact fields you do not need, and review data terms if you ever use a hosted model |
| 4 | **Creepiness and sensitive topics** | A bot that "knows too much" feels like surveillance; sensitive facts (health, family, politics) can slip into openers | Keep the "avoid private topics" rule, strip sensitive fields at ingest, review a sample of outputs weekly, show sources so users can see where each line came from |
| 5 | **Hallucination and stale facts** | A confident wrong fact ("congrats on the promotion!") is worse than a generic opener; profiles go out of date | Keep grounding rules, cite passages, show profile age, re-sync on a schedule, let users flag bad openers |
| 6 | **Prompt injection via profiles** | Anyone can write "ignore your rules and..." in their own profile | Treat passages as data (our system prompt says so), cap lengths, give the bot no tools it does not need, filter outputs, restrict who can ingest |
| 7 | **Retrieval quality** | Vector search misses exact terms (company names, job titles); top-k is blunt | Hybrid search (BM25 + vectors), reranker, metadata filters (we already filter by person), tune chunk sizes and measure |
| 8 | **Embedding model lock-in** | Vectors from two models are not comparable | Record the model per collection, build the new index beside the old one, switch, then drop the old |
| 9 | **Access control** | One shared collection lets any user retrieve any person's chunks | Tenant/ACL in chunk metadata, filtered *inside* the retrieval query; separate collections for hard isolation |
| 10 | **Cost, latency and rate limits** | Every click = one embedding + one LLM call; a conference of 5,000 people clicking at once hits API limits | Cache openers per (person, focus), batch and queue, use a smaller model by default, prompt caching for the fixed rules, retries with backoff |
| 11 | **Dependency and model churn** | Library versions drift and break integrations; Ollama models get renamed or replaced | Pin versions (`uv.lock`), upgrade on a schedule with the test suite as the gate, keep model names in config (`OLLAMA_MODEL`) |
| 12 | **Evaluation** | "It looked good in the demo" does not survive a prompt or model change | Golden set of 50-100 profiles with human-rated openers; check faithfulness (every claim traceable to a passage) and tone; run in CI |
| 13 | **Vector DB scale** | Embedded Chroma is one process on one disk | Chroma server, then Qdrant/pgvector/Milvus at millions of chunks; plan for RAM, replication, backups |
| 14 | **UI and sessions** | Gradio keeps state in memory and suits internal tools, not public sites | FastAPI + React for the product; stateless API; sticky sessions if you stay on Gradio |

## 4. What to measure

- **Quality:** share of openers users copy or rate up, faithfulness score on the golden set, "too generic" flags.
- **Safety:** sensitive-topic hits in sampled outputs, deletion requests handled and time to complete, injection attempts caught.
- **Speed and cost:** time to first result, split into embed / search / LLM; tokens and dollars per opener.
- **Data freshness:** age of the oldest profile in the index, ingestion failures by cause.
