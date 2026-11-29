"""Steps 3-6 tests: RAG chain, prompts, memory and summarising (against the fake Ollama)."""
import pytest
from conftest import chat_requests

from rag import chains, db
from rag.prompts import NOT_LOADED


def test_answer_comes_from_the_right_passage_and_lists_sources(loaded):
    result = chains.answer_question("Can I smoke in company vehicles?")
    assert "not permitted in company vehicles" in result["answer"]
    assert result["sources"] and result["sources"][0]["n"] == 1
    assert {"source", "chunk", "text", "page"} <= set(result["sources"][0])
    assert any("Smoking Policy" in s["text"] for s in result["sources"])  # Exercise 2: exact source text


def test_rag_chain_lcel_returns_a_string(loaded):
    answer = chains.build_rag_chain(k=4).invoke("What is the mobile phone policy?")
    assert isinstance(answer, str) and answer.strip()


def test_grounded_prompt_admits_ignorance_but_naive_prompt_invents(loaded):
    question = "Can I eat in company vehicles?"  # NOT in the document
    grounded = chains.answer_question(question, grounded=True)["answer"]
    naive = chains.answer_question(question, grounded=False)["answer"]
    assert grounded.startswith("I don't know")
    assert not naive.startswith("I don't know")
    systems = [r["messages"][0]["content"] for r in chat_requests()]
    assert any("Use ONLY" in s for s in systems) and any("Use ONLY" not in s for s in systems)


def test_no_documents_gives_a_helpful_message():
    result = chains.answer_question("anything?")
    assert result["answer"] == NOT_LOADED and result["sources"] == []


def test_model_and_token_limit_are_passed_to_ollama(loaded, monkeypatch):
    monkeypatch.setenv("RAG_MAX_TOKENS", "99")
    chains.answer_question("mobile phone policy?", model="qwen2.5:7b")
    request = chat_requests()[-1]
    assert request["model"] == "qwen2.5:7b"
    assert request["options"]["num_predict"] == 99
    assert request["options"]["temperature"] == 0


def test_condense_skips_the_llm_without_history(loaded):
    assert chains.condense_question("What is the smoking policy?", []) == "What is the smoking policy?"
    assert chat_requests() == []


def test_follow_up_is_rewritten_using_history(loaded):
    history = [
        {"role": "user", "content": "Tell me about the smoking policy."},
        {"role": "assistant", "content": "Smoking is only allowed outside."},
    ]
    standalone = chains.condense_question("Where can I do it?", history)
    assert "smoking policy" in standalone and "Where can I do it?" in standalone


def test_follow_up_with_memory_retrieves_the_right_chunk(loaded):
    follow_up = "Where can I do it?"
    history = [{"role": "user", "content": "Tell me about the smoking policy."}, {"role": "assistant", "content": "ok"}]
    with_memory = chains.answer_question(follow_up, history)
    assert with_memory["standalone_question"] != follow_up
    assert any("Smoking Policy" in s["text"] for s in with_memory["sources"])


def test_chat_persists_both_sides_of_the_conversation(loaded):
    chains.chat("s1", "Tell me about the smoking policy.")
    second = chains.chat("s1", "Where can I do it?")
    messages = db.get_messages("s1")
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[3]["sources"], "assistant messages keep their sources"
    assert "smoking policy" in second["standalone_question"]


def test_memory_is_limited_to_recent_turns(loaded, monkeypatch):
    monkeypatch.setattr("rag.config.MAX_HISTORY_TURNS", 1)
    for i in range(3):
        chains.chat("s2", f"Question number {i} about the mobile phone policy?")
    last_request = [r for r in chat_requests() if "standalone question" in r["messages"][0]["content"]][-1]
    prompt = last_request["messages"][-1]["content"]
    assert "Question number 1" in prompt and "Question number 0" not in prompt


def test_summary_reads_every_chunk_then_merges(loaded):
    result = chains.summarize_document(loaded["id"])
    assert result["chunks_used"] == loaded["chunks"]
    assert len(chat_requests()) == loaded["chunks"] + 1   # one MAP call per chunk + one REDUCE
    assert result["summary"].startswith("Overview.")


def test_summary_of_single_chunk_document_needs_no_merge(tmp_path):
    from rag import ingest

    tiny = tmp_path / "tiny.txt"
    tiny.write_text("Parking is free for employees on weekends.", encoding="utf-8")
    result = chains.summarize_document(ingest.ingest_file(tiny)["id"])
    assert len(chat_requests()) == 1 and result["summary"].startswith("-")


def test_summary_merges_in_several_rounds_when_notes_are_long(loaded, monkeypatch):
    monkeypatch.setattr(chains, "REDUCE_LIMIT_CHARS", 500)
    chains.summarize_document(loaded["id"])
    assert len(chat_requests()) > loaded["chunks"] + 1   # extra intermediate merge calls


def test_summary_of_unknown_document():
    with pytest.raises(KeyError):
        chains.summarize_document("nope")


def test_group_by_size_packs_without_exceeding_limit():
    groups = chains._group_by_size(["a" * 40, "b" * 40, "c" * 40], 100)
    assert [len(g) for g in groups] == [2, 1]
