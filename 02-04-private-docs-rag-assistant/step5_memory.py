"""STEP 5 - Give the conversation a memory.      (Needs Ollama)

Notebook section covered: "Make the conversation have memory"
(ConversationBufferMemory + ConversationalRetrievalChain).

Run:   uv run python step5_memory.py

Problem: the follow-up "Where can I do it?" means nothing on its own. A vector search
for those words finds garbage, because "it" (smoking) is not in the question.

Solution (condense-then-retrieve):
    chat history + follow-up  --LLM-->  standalone question  --> retrieve --> answer

Analogy: a receptionist with a notepad. Asked "and where can I do it?", they glance at
the notepad (we were talking about smoking), then answer the full question.
"""
import sys
import uuid

from rag import chains, config, db, ingest, llm

FIRST = "Tell me about the smoking policy."
FOLLOW_UP = "Where can I do it?"


def main() -> None:
    ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")

    # ---- Without memory: every question is a stranger --------------------------------------
    print(f"WITHOUT memory -> {FOLLOW_UP!r}")
    print("  ", chains.answer_question(FOLLOW_UP)["answer"], "\n")

    # ---- With memory (in a Python list, like the notebook's `history`) ------------------------
    history: list[dict] = []
    first = chains.answer_question(FIRST, history)
    history += [{"role": "user", "content": FIRST}, {"role": "assistant", "content": first["answer"]}]
    print(f"Q1: {FIRST}\nA1: {first['answer']}\n")

    second = chains.answer_question(FOLLOW_UP, history)
    print(f"Q2: {FOLLOW_UP}")
    print(f"    rewritten by the LLM as -> {second['standalone_question']!r}   <- the 'it' is resolved")
    print(f"A2: {second['answer']}\n")

    # ---- With memory that SURVIVES restarts: chat() stores history in SQLite ----------------------
    session = f"demo-{uuid.uuid4().hex[:6]}"
    chains.chat(session, FIRST)
    chains.chat(session, FOLLOW_UP)
    saved = db.get_messages(session)
    print(f"chat() saved {len(saved)} messages for session {session!r} in SQLite (data/rag.db).")
    print("The web app does exactly this, one session id per browser conversation.")
    print(f"\nOnly the last {config.MAX_HISTORY_TURNS} exchanges are replayed: memory costs tokens (time and money).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
