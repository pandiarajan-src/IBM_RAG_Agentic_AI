"""
Lab 07 - rag_chatbot.py : a RAG food-recommendation CHATBOT
===========================================================

Run it:   ollama pull gemma3:4b      (once)
          uv run python rag_chatbot.py

WHAT IS RAG?  Retrieval-Augmented Generation.
---------------------------------------------
A language model (LLM) like gemma3 is a brilliant student who has never seen YOUR
food menu. If you ask "what vegetarian dish under 300 calories do you have?" it will
happily invent dishes. RAG fixes that in two moves:

    R - RETRIEVE   look up the most relevant foods in ChromaDB (our "open-book")
    A - AUGMENT    paste those foods into the prompt as "the only facts you may use"
    G - GENERATE   the LLM writes a friendly answer based on that book

Analogy: an exam where the student may bring ONE page of notes - and the page is chosen
for them by a very fast librarian (Chroma). Less guessing, more grounded answers.

The flow for every message you type:

    your question
        |  1. parse_query()   pull out "Italian" / "under 300 calories" hints
        |  2. retrieve()      Chroma finds the 3 closest foods (with those filters)
        |  3. build_messages()  system rules + chat history + foods + your question
        |  4. ask_llm()       Ollama (gemma3:4b) writes the answer
        v
    reply (and we ALSO print the raw search hits, so you can compare "plain search"
    with the "AI-enhanced answer" - one of this lab's learning goals)
"""

import re

import food_core as core

# The local chat model: "gemma3", the 4-billion-parameter version.
# Small enough for a laptop. Change to another model you have pulled, e.g. "llama3.2".
LLM_MODEL = "gemma3:4b"

# How many foods we hand to the LLM. More = more context but slower and more distracting.
TOP_K = 3

# How many previous chat turns we remember (1 turn = your message + the bot's reply).
MAX_HISTORY_TURNS = 4

# The "job description" given to the LLM before every conversation. Clear rules reduce
# hallucination (making things up). This is a tiny example of PROMPT ENGINEERING.
SYSTEM_PROMPT = (
    "You are a friendly food recommendation assistant.\n"
    "Rules:\n"
    "1. Recommend ONLY foods listed in the CONTEXT of the user's message.\n"
    "2. If the CONTEXT has nothing suitable, say so honestly - never invent a dish.\n"
    "3. Mention the calories, and one reason (taste, ingredients or health benefit).\n"
    "4. Keep answers short: at most 5 sentences."
)


# ---------------------------------------------------------------------------
# 1. UNDERSTAND the question (simple rules, no AI needed)
# ---------------------------------------------------------------------------
def parse_query(question, cuisines):
    """Spot filter hints inside natural language.

    "Italian dishes under 400 calories"  ->  cuisine="Italian", max_calories=400

    WHY rules and not the LLM? They are fast, free, predictable and easy to test.
    Real systems often let the LLM do this step ("query understanding"); the trade-off
    is cost and unpredictability. See the README exercises.
    """
    lowered = question.lower()

    # Cuisine: does any known cuisine name appear in the sentence?
    cuisine = next((c for c in cuisines if c.lower() in lowered), None)

    # Calories: look for "under 300", "below 300", "less than 300", "max 300",
    # "300 calories or less", optionally followed by the word calories/kcal.
    max_calories = None
    match = re.search(r"(?:under|below|less than|max(?:imum)?|at most|up to)\s+(\d+)", lowered)
    if not match:
        match = re.search(r"(\d+)\s*(?:calories|kcal|cals?)\s+or\s+(?:less|fewer|under)", lowered)
    if match:
        max_calories = int(match.group(1))

    return cuisine, max_calories


# ---------------------------------------------------------------------------
# 2. RETRIEVE (the R in RAG)
# ---------------------------------------------------------------------------
def retrieve(collection, question, n_results=TOP_K):
    """Return (hits, filters_used) - the foods most relevant to the question."""
    cuisine, max_calories = parse_query(question, core.known_cuisines(collection))
    hits = core.search_foods(
        collection, question, n_results=n_results, cuisine=cuisine, max_calories=max_calories
    )
    return hits, {"cuisine": cuisine, "max_calories": max_calories}


# ---------------------------------------------------------------------------
# 3. AUGMENT (the A in RAG): build the prompt
# ---------------------------------------------------------------------------
def format_context(hits):
    """Turn search hits into a plain-text 'page of notes' for the LLM."""
    if not hits:
        return "(no matching foods found)"
    lines = []
    for hit in hits:
        meta = hit["metadata"]
        lines.append(
            f"- {hit['name']} ({hit['cuisine']}, {hit['cooking_method']}, "
            f"{hit['calories']} kcal; protein {meta['protein_g']:g} g, "
            f"carbs {meta['carbs_g']:g} g, fat {meta['fat_g']:g} g). {hit['document']}"
        )
    return "\n".join(lines)


def build_messages(question, hits, history):
    """Assemble the list of chat messages sent to the model.

    Chat models take a list of {"role": ..., "content": ...}:
      system    = the rules (job description)
      user      = what the person said        assistant = what the bot said earlier
    We replay recent history so follow-ups like "and a cheaper one?" make sense.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-MAX_HISTORY_TURNS * 2:]  # *2 because 1 turn = 2 messages
    messages.append(
        {
            "role": "user",
            "content": f"CONTEXT:\n{format_context(hits)}\n\nQUESTION: {question}",
        }
    )
    return messages


# ---------------------------------------------------------------------------
# 4. GENERATE (the G in RAG): call the local LLM
# ---------------------------------------------------------------------------
def ask_llm(messages, model=LLM_MODEL):
    """Send the messages to Ollama and return the reply text.

    Ollama is a program on YOUR computer that runs open-source models - no API key, no
    cloud, no cost. The `ollama` Python package just talks to it over localhost.
    Imported here (not at the top) so the rest of the lab works even without it.
    """
    import ollama

    response = ollama.chat(model=model, messages=messages)
    return response["message"]["content"]


def llm_is_ready(model=LLM_MODEL):
    """True if Ollama is running AND the chat model is downloaded."""
    return core.model_available(model)


# ---------------------------------------------------------------------------
# One full turn of conversation
# ---------------------------------------------------------------------------
def chat_once(collection, question, history, llm=ask_llm):
    """Retrieve -> build prompt -> generate. Returns (reply, hits, filters).

    `llm` is a parameter so tests can pass a fake function instead of the real model.
    This trick (injecting a dependency) makes AI code testable without AI.
    """
    hits, filters = retrieve(collection, question)
    reply = llm(build_messages(question, hits, history))
    # Remember this turn for follow-up questions.
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})
    return reply, hits, filters


def print_raw_hits(hits, filters):
    """Show what PLAIN search returns - the 'before AI' view."""
    active = {k: v for k, v in filters.items() if v}
    print(f"\n  [Plain search] top {len(hits)} matches" + (f", filters: {active}" if active else ""))
    for hit in hits:
        print(f"    {hit['similarity']:.2f}  {hit['name']} ({hit['cuisine']}, {hit['calories']} kcal)")


def main():
    core.require_embedding_model()  # friendly message if Ollama / nomic-embed-text missing
    print("Loading food data ...")
    collection = core.build_collection(core.load_foods())

    ready = llm_is_ready()
    if not ready:
        print(
            f"\n  Ollama model '{LLM_MODEL}' is not available. Start Ollama and run:\n"
            f"      ollama pull {LLM_MODEL}\n"
            "  Continuing in SEARCH-ONLY mode (you will see plain search hits, no AI answer).\n"
        )

    print("\nAsk me about food! Examples:")
    print("  'a light vegetarian lunch'   'Italian dishes under 500 calories'")
    print("  'high protein dinner'        'something sweet for dessert'")
    print("Type 'quit' to leave, 'reset' to forget the conversation.\n")

    history = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        if question.lower() == "reset":
            history.clear()
            print("Bot: Fresh start - what would you like to eat?")
            continue

        if ready:
            reply, hits, filters = chat_once(collection, question, history)
            print_raw_hits(hits, filters)
            print(f"\nBot: {reply}\n")
        else:
            hits, filters = retrieve(collection, question)
            print_raw_hits(hits, filters)
            print()


if __name__ == "__main__":
    main()
