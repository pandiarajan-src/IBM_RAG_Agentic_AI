# Taking similarity search to production

This lab is brute force on 4 sentences. Real systems have millions of vectors and live users. What changes:

## 1. Don't compare against everything
Brute force costs `N documents x d dimensions` per query. 1 million docs x 768 dims = ~768 million multiplications per search.
**Fix:** an **ANN (approximate nearest neighbour)** index such as HNSW or IVF. Analogy: instead of reading every book in the library, use the floor map and only check the right shelves. Trade-off: it may miss the true best match (recall < 100%) in exchange for 100-1000x speed.

| Option | Good for | Pick? |
|---|---|---|
| numpy brute force (this lab) | < ~50k vectors, prototypes | prototypes only |
| ChromaDB / SQLite-vec / pgvector | Small-to-mid apps, simple ops (course standard: ChromaDB) | **start here** |
| FAISS / Qdrant / Milvus | Millions to billions of vectors, tuning control | when you outgrow the above |

## 2. Normalise once, at write time
Store unit-length vectors, then use the dot product (fastest). Don't recompute norms on every query.

## 3. Match the metric to the model
The metric configured in your vector DB must be the one your embedding model was trained for. A mismatch gives plausible-looking but worse results, with no error.

## 4. Typical scaling challenges
| Challenge | What happens | Mitigation |
|---|---|---|
| **Memory** | 1M x 768 float32 = ~3 GB (plus index overhead) | float16 / int8 quantisation, disk-based indexes |
| **Model change** | New model = new vector space; old vectors become useless | Version the model name with every vector; re-embed everything in the background, switch atomically |
| **Dimension mismatch** | Query from model A, docs from model B -> crash or garbage | Assert dimensions on write and query |
| **Stale data** | Documents edited, vectors not updated | Store a content hash; re-embed on change; delete vectors of deleted docs |
| **Chunking** | One vector for a 50-page document washes out the meaning | Split into passages (Lab 04) |
| **Keyword misses** | Embeddings miss exact IDs, names, error codes | Hybrid search: keyword (BM25) + vectors, then merge |
| **Quality is invisible** | Nobody notices a bad ranking | Build a small labelled test set; track recall@k and MRR on every change |
| **Latency** | Embedding the query costs 10-100 ms+ on CPU | Cache frequent queries, batch, use a GPU or hosted embedding service |
| **Cold start** | Model load takes seconds | Load once at service start (as `embedder.py` caches), health-check before traffic |
| **Privacy** | Embeddings can leak the source text | Treat vectors as sensitive as the documents; encrypt, control access |
| **Ties and zero vectors** | Empty text gives a zero vector -> cosine undefined | Validate input, reject or special-case empty strings |

## 5. Minimal production checklist
- [ ] ANN index (HNSW) with tuned `ef` / `M`; measure recall against brute force
- [ ] Vectors stored normalised; metric documented next to the model name
- [ ] Embedding model + version stored with each vector
- [ ] Batch ingestion pipeline with retries; incremental updates
- [ ] Offline evaluation set and a dashboard for recall@k
- [ ] Monitoring: p95 latency, index size, empty-result rate
- [ ] Backups of the vector store (or a reproducible rebuild from source documents)
