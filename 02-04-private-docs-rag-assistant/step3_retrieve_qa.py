"""STEP 3 - Retrieve chunks and answer with the LLM (the basic RAG chain).      (Needs Ollama)

Notebook sections covered: "LLM model construction" and "Integrating LangChain"
(RetrievalQA with chain_type="stuff", the "mobile policy" question and the failed summary).

Run:   uv run python step3_retrieve_qa.py
       uv run python step3_retrieve_qa.py "What is the termination notice period?"
Needs: ollama pull gemma3:4b  and  ollama pull nomic-embed-text

What you will see
  A. RETRIEVAL ONLY - which chunks the "librarian" brings back, with distances.
  B. The full RAG chain answering a normal question well.
  C. The same chain failing at "summarise the document" - and WHY.
"""
import sys

from rag import chains, config, db, ingest, llm, store

question = sys.argv[1] if len(sys.argv) > 1 else "what is mobile policy?"


def main() -> None:
    # Make sure the sample is loaded (does nothing if it already is).
    ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")
    total_chunks = db.list_documents()[0]["chunks"]

    # ---- A. Retrieval only ---------------------------------------------------------------
    print(f"A. Question: {question!r}\n   Top {config.top_k()} of {total_chunks} chunks (distance: 0 = same meaning, 1 = unrelated)")
    for doc, distance in store.search_with_scores(question):
        print(f"   - chunk {doc.metadata['chunk']:>2}  distance {distance:.3f}  {doc.page_content[:60]!r}...")
    print("   Note: a retriever ALWAYS returns k chunks, relevant or not. Distance tells you how relevant.\n")

    # ---- B. The full RAG chain -----------------------------------------------------------
    # build_rag_chain = retriever | format_docs | prompt | llm | parser   (read it in rag/chains.py)
    print(f"B. Model: {config.chat_model()}")
    rag_chain = chains.build_rag_chain()
    print("   Answer:", rag_chain.invoke(question).strip(), "\n")

    # ---- C. Why "summarise the document" fails -------------------------------------------
    summary_question = "Can you summarize the document for me?"
    print(f"C. Question: {summary_question!r}")
    print(f"   The retriever can only pass {config.top_k()} of {total_chunks} chunks to the LLM:")
    for doc, _ in store.search_with_scores(summary_question):
        print(f"   - chunk {doc.metadata['chunk']:>2}: {doc.page_content[:60]!r}...")
    print("   Answer:", rag_chain.invoke(summary_question).strip())
    print("\n   The 'summary' covers only those chunks - the rest of the document was never seen.")
    print("   Fix: Step 6 (map-reduce summarising reads EVERY chunk).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
