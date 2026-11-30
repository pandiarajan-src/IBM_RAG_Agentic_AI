"""Tests for rag_chatbot.py - using a FAKE LLM so no Ollama is needed.

Idea: the chatbot has 4 steps (parse, retrieve, build prompt, generate). We test the
first three for real and replace the last one (the AI) with a function that just
returns a fixed sentence. Analogy: rehearsing a play with a stand-in actor.
"""

import food_core as core
import rag_chatbot as bot

CUISINES = ["American", "Indian", "Italian", "Japanese"]


# ---------------- understanding the question ----------------
def test_parse_cuisine_and_calories():
    assert bot.parse_query("Italian dishes under 400 calories", CUISINES) == ("Italian", 400)


def test_parse_variants():
    assert bot.parse_query("something with less than 250 calories", CUISINES) == (None, 250)
    assert bot.parse_query("300 calories or less please", CUISINES) == (None, 300)


def test_parse_nothing_to_extract():
    assert bot.parse_query("surprise me", CUISINES) == (None, None)


# ---------------- retrieve ----------------
def test_retrieve_applies_detected_filters(collection):
    hits, filters = bot.retrieve(collection, "Indian food under 400 calories")
    assert filters == {"cuisine": "Indian", "max_calories": 400}
    assert hits and all(h["cuisine"] == "Indian" and h["calories"] <= 400 for h in hits)


# ---------------- augment ----------------
def test_prompt_contains_rules_context_and_question(collection):
    hits, _ = bot.retrieve(collection, "pizza")
    messages = bot.build_messages("pizza", hits, history=[])
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    assert "CONTEXT:" in messages[-1]["content"] and "QUESTION: pizza" in messages[-1]["content"]
    assert hits[0]["name"] in messages[-1]["content"]


def test_history_is_trimmed():
    history = [{"role": "user", "content": str(i)} for i in range(40)]
    messages = bot.build_messages("q", [], history)
    # 1 system + last 8 history messages + 1 new user message
    assert len(messages) == 1 + bot.MAX_HISTORY_TURNS * 2 + 1


def test_empty_context_is_explicit():
    assert "no matching foods" in bot.format_context([])


# ---------------- generate (fake LLM) ----------------
def test_chat_once_with_fake_llm_and_memory(collection):
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return "Try the Margherita Pizza!"

    history = []
    reply, hits, _ = bot.chat_once(collection, "pizza please", history, llm=fake_llm)
    assert reply == "Try the Margherita Pizza!"
    assert hits
    # the turn was remembered ...
    assert [m["role"] for m in history] == ["user", "assistant"]
    # ... and replayed on the next question
    bot.chat_once(collection, "and dessert?", history, llm=fake_llm)
    assert any(m["content"] == "pizza please" for m in seen["messages"])


def test_model_available_false_when_ollama_is_down(monkeypatch):
    import ollama

    def boom():
        raise ConnectionError("no server")

    monkeypatch.setattr(ollama, "list", boom)
    assert core.model_available("gemma3:4b") is False
