"""STEP 7 - Wrap it all up as a chat agent in your terminal.      (Needs Ollama)

Notebook section covered: "Wrap up and make it an agent" - the `qa()` function with its
`while True` loop. Ours reuses everything you built: retrieval, grounded prompt, memory.

Run:   uv run python step7_agent.py
Type 'quit', 'exit' or 'bye' to stop.     Try:  "What is the smoking policy?"  then  "Can you list all points of it?"

Commands inside the chat:
    /sources   show the chunks used for the last answer   (Exercise 2 - returning the source)
    /summary   summarise the whole document               (Step 6)
    /new       forget this conversation

Why "agent"?  It loops: read input -> decide (retrieve? summarise?) -> act -> reply, remembering
context. A fuller agent would let the LLM choose tools itself - see PRODUCTION.md.
"""
import sys
import uuid

from rag import chains, config, db, ingest, llm


def main() -> None:
    ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")
    session = uuid.uuid4().hex
    last: dict = {}
    print(f"Innovatech policy assistant ({config.chat_model()}). Ask a question, or type 'bye' to leave.\n")

    while True:
        query = input("Question: ").strip()
        if not query:
            continue
        if query.lower() in ("quit", "exit", "bye"):
            print("Answer: Goodbye!")
            break
        if query == "/new":
            db.clear_session(session)
            session, last = uuid.uuid4().hex, {}
            print("Answer: Starting a fresh conversation.\n")
            continue
        if query == "/sources":
            for s in last.get("sources", []):
                print(f"  [{s['n']}] {s['source']} chunk {s['chunk']}: {s['text'][:200]!r}...")
            print()
            continue
        if query == "/summary":
            document = db.list_documents()[0]
            print("Answer:", chains.summarize_document(document["id"])["summary"], "\n")
            continue

        try:
            last = chains.chat(session, query)  # retrieval + memory + grounded prompt
        except Exception as exc:  # noqa: BLE001 - keep the loop alive if Ollama hiccups
            print(f"Problem: {llm.explain_error(exc)}\n")
            continue
        print("Answer:", last["answer"], "\n")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
