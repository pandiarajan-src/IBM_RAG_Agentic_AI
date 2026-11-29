"""Exercise 3 - SOLUTION: run the same questions through several LLMs and compare.

Run:   uv run python exercises/solutions/ex3_compare_models.py
       uv run python exercises/solutions/ex3_compare_models.py gemma3:4b qwen2.5:7b mistral

With no arguments it uses every chat model you have installed (`ollama list`).
Install more first, e.g.   ollama pull qwen2.5:7b      (check the licence! see README)

The notebook swapped granite for another model by editing `model_id` and re-running cells.
Our code takes the model as a parameter, so one loop compares them all.

What to look for
  * Does it say "I don't know" for the question that is NOT in the document?
  * Does it stay faithful to the document or add extra "facts"?
  * Time: bigger models are usually better and slower. Pick the smallest one that passes YOUR questions.
"""
import sys
from pathlib import Path

# This file lives two folders below the lab root, so Python cannot find `rag` by itself.
# Adding the lab root to the import path fixes that.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import time

from rag import chains, config, ingest, llm

QUESTIONS = [
    "What is the mobile phone policy?",             # answer is in the document
    "How long is the notice period after 3 years?",  # needs careful reading
    "Can I eat in company vehicles?",                # NOT in the document -> should say "I don't know"
]

try:
    ingest.ingest_file(config.BASE_DIR / "samples" / "innovatech_company_policies.txt")
    models = sys.argv[1:] or llm.list_models()
    for model in models:
        print(f"\n===== {model} =====")
        for question in QUESTIONS:
            started = time.perf_counter()
            answer = chains.answer_question(question, model=model)["answer"]
            print(f"Q: {question}\nA: {answer}\n   ({time.perf_counter() - started:.1f}s)")
except Exception as exc:  # noqa: BLE001
    sys.exit(f"Problem: {llm.explain_error(exc)}")
