"""rag - the reusable engine behind Lab 04.

Read the modules in this order (it is the order data flows through the system):

    config.py    settings read from environment variables
    prompts.py   every instruction we send to the LLM, in one place
    loader.py    file  -> LangChain Documents          (notebook: "Load the document")
    splitter.py  Documents -> small chunks              (notebook: "Splitting the document")
    db.py        SQLite: document registry + chat memory
    store.py     chunks -> embeddings -> ChromaDB       (notebook: "Embedding and storing")
    ingest.py    loader + splitter + store + db in one call
    llm.py       the LLM objects                        (notebook: "LLM model construction")
    chains.py    retrieval + prompt + LLM, memory, summarising
                                                        (notebook: "Integrating LangChain", "Dive deeper")

Nothing in here knows about FastAPI or React, so the same code powers the web
app (main.py), the step scripts (step1..step7) and the tests.
"""
