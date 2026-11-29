# Exercises

The three exercises from the original notebook, redone for this lab. Try each yourself first;
solutions are in `solutions/` (peek only after you have tried). Run everything from the lab root folder.

## Exercise 1 - Work on your own document (10 min)

The notebook asked you to load a second document and have the LLM read it.

1. Practice file: `exercises/data/remote_work_and_security_guide.txt` (or any `.txt`, `.md`, `.pdf` of your own - **only non-confidential ones unless you keep Ollama local, which this lab does**).
2. Load it: either use the web app's **Upload** button, or write a 5-line script that calls `rag.ingest.ingest_file(path)`.
3. Ask: *"How many days can I work remotely?"*, *"What must I do if my laptop is stolen?"*, and one question the guide does **not** answer.
4. Click **Summarise** on the new document in the web app.

Think about: did the answer ever mix up facts from the *two* documents? Why might that happen with one shared collection? (Hint: PRODUCTION.md, "multi-tenancy".)

Solution: `solutions/ex1_own_document.py`

## Exercise 2 - Return the source from the document (15 min)

Sometimes you want not just an answer but the **exact text** it came from, so a human can verify it.
The notebook did this with `return_source_documents=True`.

1. The web app and `chains.answer_question()` already return `sources`. Find where (`source_dicts` in `rag/chains.py`) and open a **Sources** box in the UI.
2. The harder part: `chains.build_rag_chain()` returns only a string. Change it (in a copy!) so that it returns **both** the answer and the retrieved chunks, using LangChain's `RunnableParallel` and `.assign(...)`.
3. Print the first source chunk (the notebook printed `results['source_documents'][0]`).

Solution: `solutions/ex2_return_sources.py`

## Exercise 3 - Use another LLM (10 min)

The notebook swapped IBM Granite for Mistral by changing `model_id`.

1. See what you have: `ollama list`. Pull another one, e.g. `ollama pull qwen2.5:7b` (check its licence first: the README's tech-stack table explains what we look for).
2. Change the default without touching code: `OLLAMA_MODEL=qwen2.5:7b uv run python step6_summarize.py`.
3. In the web app, use the **Model** dropdown to switch per question.
4. Compare quality and speed side by side: `uv run python exercises/solutions/ex3_compare_models.py`.

Think about: which model said "I don't know" for the question that is not in the document? Which was fastest? Which would you pay for in production?

Solution: `solutions/ex3_compare_models.py`

## Stretch goals

- **Chunk-size experiment:** change `RAG_CHUNK_SIZE` to 300, then 2000. Re-ingest (delete the document in the UI first - same file means "already loaded"). Does answer quality change?
- **Top-k experiment:** set `RAG_TOP_K=1`, then `8`. Ask a two-part question: *"Can I smoke in a company vehicle and what is the notice period?"*
- **Filter by document:** add a `doc_id` filter to `store.get_retriever` (`search_kwargs={"k": k, "filter": {"doc_id": ...}}`) and let the UI scope questions to one document.
- **Streaming:** use `chain.stream(...)` in a FastAPI `StreamingResponse` so the answer appears word by word.
