"""
Lab 05 - BONUS: from similarity search to RAG
=============================================
Run:  uv run python rag_next_step.py "What can I put on my toast?"

RAG = Retrieval-Augmented Generation. Analogy: an OPEN-BOOK EXAM.
  * Retrieval  -> the librarian (Chroma) fetches the 3 most relevant pages
  * Augmented  -> we paste those pages into the question
  * Generation -> the student (an LLM) writes the answer using ONLY those pages

You already built the librarian in this lab. This file adds the student.
The prompt is always printed, so you can SEE what the LLM is given. If Ollama
is not running, the script still works and just stops after printing the prompt.

To run the student locally:  ollama pull gemma3:4b   (you already have it; keep Ollama running)
"""

import json
import sys
import urllib.request

from solution import build_collection, similarity_search

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "gemma3:4b"


def build_prompt(question, hits):
    """Glue the retrieved texts and the question into one prompt."""
    context = "\n".join(f"- {h['text']}" for h in hits)
    return (
        "Answer using ONLY the store items below. "
        "If they do not help, say you don't know.\n\n"
        f"Store items:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def ask_ollama(prompt):
    """Send the prompt to a local Ollama model; return its answer text."""
    body = json.dumps({"model": LLM_MODEL, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())["response"].strip()


def main():
    question = " ".join(sys.argv[1:]) or "What can I put on my toast?"
    collection = build_collection()
    hits = similarity_search(collection, question, n_results=3)  # R: retrieve
    prompt = build_prompt(question, hits)                        # A: augment
    print("----- PROMPT SENT TO THE LLM -----")
    print(prompt)
    print("----------------------------------")
    try:
        print("ANSWER:", ask_ollama(prompt))                     # G: generate
    except OSError:
        print("(Ollama is not running - start it and `ollama pull gemma3:4b` to see the answer.)")


if __name__ == "__main__":
    main()
