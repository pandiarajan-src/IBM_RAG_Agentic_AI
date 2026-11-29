"""STEP 4 - Prompt templates: stop the model from making things up.      (Needs Ollama)

Notebook sections covered: "Dive deeper" and "Using prompt template"
(the "Can I eat in company vehicles?" example).

Run:   uv run python step4_prompt_grounding.py
       uv run python step4_prompt_grounding.py "Does Innovatech offer free lunch?"

The sample policies say NOTHING about eating in vehicles. A good assistant must
admit that. We ask the same question twice with two different prompts:

    NAIVE    - "use the context to answer"              (no escape hatch)
    GROUNDED - "use ONLY the context, else say you don't know"

Analogy: an exam. Without the rule "leave blank if you don't know", students guess.
"""
import sys

from rag import chains, config, ingest, llm
from rag.prompts import GROUNDED_PROMPT, NAIVE_PROMPT

question = sys.argv[1] if len(sys.argv) > 1 else "Can I eat in company vehicles?"


def main() -> None:
    ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")

    print("Prompt templates (the {placeholders} are filled in at run time):\n")
    for name, prompt in (("NAIVE", NAIVE_PROMPT), ("GROUNDED", GROUNDED_PROMPT)):
        print(f"[{name}] system message:\n  {prompt.messages[0].prompt.template}\n")

    for grounded in (False, True):
        label = "GROUNDED" if grounded else "NAIVE   "
        result = chains.answer_question(question, grounded=grounded)
        print(f"{label} answer: {result['answer']}\n")

    print("Look at the NAIVE answer: is it supported by the document? Small models often sound confident")
    print("and wrong. The GROUNDED prompt gives them a safe way out. It is not a guarantee - always")
    print("measure (see PRODUCTION.md, 'Evaluating answer quality').")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Problem: {llm.explain_error(exc)}")
