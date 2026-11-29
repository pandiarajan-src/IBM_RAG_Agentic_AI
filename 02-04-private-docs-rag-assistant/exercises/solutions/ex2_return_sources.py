"""Exercise 2 - SOLUTION: make the chain return the exact source text it used.

Run:   uv run python exercises/solutions/ex2_return_sources.py "Can I smoke in company vehicles?"

The notebook's trick was `return_source_documents=True`. LCEL has no such flag - but
it does not need one. A chain is just data flowing through steps, so we keep the
retrieved documents in the data instead of throwing them away:

    {"docs": retriever, "question": passthrough}      <- keep the chunks under the name "docs"
        .assign(answer = format -> prompt -> llm)    <- add an "answer" next to them

Output: {"docs": [...], "question": "...", "answer": "..."}
Analogy: a receipt. The shop gives you the goods (answer) AND the paper showing what you paid for (sources).
"""
import sys
from pathlib import Path

# This file lives two folders below the lab root, so Python cannot find `rag` by itself.
# Adding the lab root to the import path fixes that.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from rag import config, ingest, llm, store
from rag.chains import format_docs
from rag.prompts import GROUNDED_PROMPT


def build_chain_with_sources():
    answer_part = (
        RunnableLambda(lambda x: {"context": format_docs(x["docs"]), "question": x["question"]})
        | GROUNDED_PROMPT
        | llm.get_llm()
        | StrOutputParser()
    )
    return RunnableParallel(docs=store.get_retriever(), question=RunnablePassthrough()).assign(answer=answer_part)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Can I smoke in company vehicles?"
    try:
        ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")
        result = build_chain_with_sources().invoke(question)
        print("Answer:", result["answer"].strip(), "\n")
        print("Source chunks the model saw:")
        for doc in result["docs"]:
            print(f"  - {doc.metadata['source']} chunk {doc.metadata['chunk']}: {doc.page_content[:120]!r}...")
        print("\nThe first source (the notebook printed ['source_documents'][0]):")
        print(result["docs"][0].page_content)
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
