"""Step 3b-6 - the "brains": retrieval + prompt + LLM, conversation memory, summarising.

Notebook equivalents:
    RetrievalQA.from_chain_type(llm, chain_type="stuff", retriever=...)  -> build_rag_chain / answer_question
    PromptTemplate(...)                                                 -> prompts.py (GROUNDED_PROMPT)
    ConversationalRetrievalChain + ConversationBufferMemory             -> condense_question + chat
    "Can you summarize the document?"                                   -> summarize_document (map-reduce)

LangChain's old `RetrievalQA` / `ConversationalRetrievalChain` classes are legacy.
The modern style is LCEL (LangChain Expression Language): small steps joined with
the `|` symbol, exactly like a Unix pipe or an assembly line:

        prompt | llm | parser
        (fill the blanks)  (think)  (turn the reply object into a plain string)

Because each station has the same interface (a "Runnable"), you can swap, add or
test any station on its own.
"""
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough

from . import config, db, store
from .llm import get_llm
from .prompts import CONDENSE_PROMPT, GROUNDED_PROMPT, MAP_PROMPT, NAIVE_PROMPT, NOT_LOADED, REDUCE_PROMPT

# Largest batch of partial summaries we hand to the reduce step. ~6000 characters is
# about 1500 tokens: it fits comfortably in a 4096-token context with room for the answer.
REDUCE_LIMIT_CHARS = 6000


# =====================================================================================
# Formatting helpers
# =====================================================================================
def format_docs(docs: list[Document]) -> str:
    """Turn retrieved chunks into the {context} text of the prompt.

    Numbering each passage ([1], [2] ...) lets the model cite what it used.
    """
    return "\n\n".join(
        f"[{i}] ({d.metadata.get('source', '?')}, chunk {d.metadata.get('chunk', '?')})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


def source_dicts(docs: list[Document]) -> list[dict]:
    """The same chunks as plain dicts (JSON-friendly) - this is how we RETURN THE SOURCE (Exercise 2)."""
    return [
        {
            "n": i,
            "source": d.metadata.get("source", "?"),
            "page": d.metadata.get("page"),
            "chunk": d.metadata.get("chunk"),
            "text": d.page_content,
        }
        for i, d in enumerate(docs, start=1)
    ]


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{'Human' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in history)


# =====================================================================================
# Step 3 - the basic RAG chain  (notebook: RetrievalQA with chain_type="stuff")
# =====================================================================================
def build_answer_chain(model: str | None = None, grounded: bool = True) -> Runnable:
    """prompt | llm | parser.   Input: {"context": str, "question": str}   Output: str

    "stuff" simply means: STUFF all retrieved chunks into one prompt.
    """
    prompt = GROUNDED_PROMPT if grounded else NAIVE_PROMPT
    return prompt | get_llm(model) | StrOutputParser()


def build_rag_chain(k: int | None = None, model: str | None = None, grounded: bool = True) -> Runnable:
    """The whole pipeline as ONE expression.  Input: the question string.  Output: the answer string.

    The dict at the start runs both entries on the same input:
        "context"  : question -> retriever -> top-k chunks -> format_docs -> one string
        "question" : question passed through untouched
    Their results feed the prompt, which feeds the LLM.
    """
    return (
        {"context": store.get_retriever(k) | format_docs, "question": RunnablePassthrough()}
        | build_answer_chain(model, grounded)
    )


# =====================================================================================
# Step 5 - conversation memory  (notebook: ConversationBufferMemory)
# =====================================================================================
def condense_question(question: str, history: list[dict], model: str | None = None) -> str:
    """Rewrite a follow-up ("What can't I do in it?") into a standalone question.

    Why? The retriever only sees the text we give it. "it" means nothing to a
    vector search; "What can't I do in company vehicles?" finds the right chunk.
    No history -> nothing to fix -> return the question unchanged (and save an LLM call).
    """
    if not history:
        return question
    chain = CONDENSE_PROMPT | get_llm(model) | StrOutputParser()
    rewritten = chain.invoke({"history": format_history(history), "question": question}).strip()
    return rewritten or question  # if the model returns nothing, fall back to the original


def answer_question(
    question: str,
    history: list[dict] | None = None,
    model: str | None = None,
    grounded: bool = True,
    k: int | None = None,
) -> dict:
    """Question -> {answer, sources, standalone_question}.   No database writes; pure logic.

    Pipeline:  condense (if history) -> retrieve -> prompt -> LLM
    """
    standalone = condense_question(question, history or [], model)
    docs = store.get_retriever(k).invoke(standalone)
    if not docs:
        return {"answer": NOT_LOADED, "sources": [], "standalone_question": standalone}
    answer = build_answer_chain(model, grounded).invoke({"context": format_docs(docs), "question": standalone})
    return {"answer": answer.strip(), "sources": source_dicts(docs), "standalone_question": standalone}


def chat(session_id: str, question: str, model: str | None = None, grounded: bool = True, k: int | None = None) -> dict:
    """answer_question + memory. History is loaded from, and saved to, SQLite.

    Analogy: a receptionist with a notepad. Before answering, they glance at the last
    few lines of the notepad; after answering, they add the new exchange.
    Only the last MAX_HISTORY_TURNS pairs are replayed - memory is not free, every
    remembered line makes the prompt longer, slower and more expensive.
    """
    history = db.get_messages(session_id, limit=config.MAX_HISTORY_TURNS * 2)
    result = answer_question(question, history, model, grounded, k)
    db.add_message(session_id, "user", question)
    db.add_message(session_id, "assistant", result["answer"], result["sources"])
    return result


# =====================================================================================
# Step 6 - summarising a WHOLE document  (notebook: "Can you summarize the document?")
# =====================================================================================
def _group_by_size(texts: list[str], limit: int) -> list[list[str]]:
    """Pack texts into groups whose combined length stays under `limit` characters."""
    groups, current, size = [], [], 0
    for text in texts:
        if current and size + len(text) > limit:
            groups.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        groups.append(current)
    return groups


def summarize_document(doc_id: str, model: str | None = None) -> dict:
    """Map-reduce summary of one document.

    WHY not just ask the RAG chain "summarise the document"?
    Retrieval returns only the top-k chunks that look like the QUESTION. The words
    "summarise the document" resemble no particular chunk, so the model summarises 4
    random-ish chunks and the rest of the document is silently ignored. (This is
    exactly why the notebook's FLAN model "could not summarise".)

    Map-reduce reads EVERY chunk:
        MAP    : summarise each chunk separately          (can run in parallel)
        REDUCE : merge the mini summaries into one         (repeat if they are still too long)

    Cost: one LLM call per chunk + one or more to merge. A 10-chunk document = ~11 calls.
    """
    chunks = store.get_doc_chunks(doc_id)
    if not chunks:
        raise KeyError(doc_id)

    llm = get_llm(model)
    map_chain = MAP_PROMPT | llm | StrOutputParser()
    reduce_chain = REDUCE_PROMPT | llm | StrOutputParser()

    # MAP: .batch() runs many inputs through one chain. max_concurrency=2 is polite to a laptop.
    partials = map_chain.batch([{"text": c.page_content} for c in chunks], config={"max_concurrency": 2})
    partials = [p.strip() for p in partials]
    mini_summaries = len(partials)

    # REDUCE, round by round: while the notes do not fit one prompt, merge them in groups.
    while len(partials) > 1 and len("\n\n".join(partials)) > REDUCE_LIMIT_CHARS:
        groups = _group_by_size(partials, REDUCE_LIMIT_CHARS)
        if len(groups) == len(partials):  # nothing could be grouped -> stop, avoid an endless loop
            break
        partials = [reduce_chain.invoke({"summaries": "\n\n".join(g)}).strip() for g in groups]

    # Final merge (skipped when the document was a single chunk: nothing to merge).
    summary = partials[0] if len(partials) == 1 else reduce_chain.invoke({"summaries": "\n\n".join(partials)}).strip()
    return {"summary": summary, "chunks_used": len(chunks), "mini_summaries": mini_summaries}
