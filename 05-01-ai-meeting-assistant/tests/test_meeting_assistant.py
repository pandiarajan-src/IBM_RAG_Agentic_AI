"""
Tests for meeting_assistant.py, app.py and the starter files. Run:  uv run pytest -v
Offline tests need no model, no internet, finish in about a second.
"""
import ast
from pathlib import Path

import pytest

import meeting_assistant as ma
from conftest import needs_ollama

LAB = Path(__file__).resolve().parent.parent
DATA = LAB / "data"


# ---- remove_non_ascii -----------------------------------------------------
def test_remove_non_ascii_keeps_plain_text():
    assert ma.remove_non_ascii("Hello, World 123!") == "Hello, World 123!"


def test_remove_non_ascii_deletes_emoji_and_accents():
    assert ma.remove_non_ascii("José \U0001F600 ok") == "Jos  ok"


def test_remove_non_ascii_swaps_curly_quotes_instead_of_gluing_words():
    assert ma.remove_non_ascii("you’ll see “hi” — ok") == "you'll see \"hi\" - ok"


# ---- chunking -------------------------------------------------------------
def test_chunk_text_short_text_is_one_chunk():
    assert ma.chunk_text("hello world", 100) == ["hello world"]


def test_chunk_text_respects_size_limit_and_loses_no_words():
    text = " ".join(f"w{i}" for i in range(800))
    chunks = ma.chunk_text(text, 300)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)
    assert " ".join(chunks).split() == text.split()


# ---- the clean-up assistant ----------------------------------------------
def test_split_cleanup_output_normal_format():
    text, changed = ma.split_cleanup_output("ADJUSTED TRANSCRIPT:\nHello.\nCHANGED WORDS:\na -> b")
    assert (text, changed) == ("Hello.", "a -> b")


def test_split_cleanup_output_survives_missing_markers():
    assert ma.split_cleanup_output("Just text.") == ("Just text.", "")
    assert ma.split_cleanup_output("only head\nchanged words: x") == ("only head", "x")


def test_cleanup_prompt_teaches_the_notebook_examples():
    p = ma.CLEANUP_PROMPT.format(text="T")
    for needle in ("401(k)", "five two nine", "LTV", "Health Savings Account (HSA)"):
        assert needle in p


def test_product_assistant_returns_text_and_changes(fake_llm):
    text, changed = ma.product_assistant("four zero one k", fake_llm)
    assert text == "CLEANED." and "401(k)" in changed
    assert "four zero one k" in fake_llm.calls.prompts[0]


def test_clean_transcript_one_call_per_chunk_and_deduplicates_changes(fake_llm):
    raw = "word " * 1000                                  # 5000 chars -> several 2000-char chunks
    cleaned, changed = ma.clean_transcript(raw, fake_llm)
    n = len(ma.chunk_text(raw))
    assert n > 1 and cleaned.count("CLEANED.") == n and len(fake_llm.calls.prompts) == n
    assert changed.count("401(k)") == 1                    # same change reported once, not n times


# ---- the minutes chain ----------------------------------------------------
def test_minutes_prompt_has_context_blank_and_required_sections():
    assert ma.MINUTES_PROMPT.input_variables == ["context"]
    for needle in ("concise summary", "Decisions that were made", "task list"):
        assert needle in ma.MINUTES_TEMPLATE


def test_minutes_chain_puts_plain_transcript_in_prompt(fake_llm):
    out = ma.build_minutes_chain(fake_llm).invoke("sam fixes the bug")
    assert out == "MINUTES"
    sent = fake_llm.calls.prompts[0]
    assert "sam fixes the bug" in sent and "{'context'" not in sent   # text, not a dict repr


def test_generate_minutes_short_text_is_one_call(fake_llm):
    assert ma.generate_minutes("a short meeting", fake_llm) == "MINUTES"
    assert len(fake_llm.calls.prompts) == 1


def test_generate_minutes_long_text_uses_map_reduce(fake_llm):
    long_text = "word " * 4000                            # 20000 chars > limit
    ma.generate_minutes(long_text, fake_llm)
    pieces = len(ma.chunk_text(long_text, ma.MINUTES_DIRECT_LIMIT))
    assert len(fake_llm.calls.prompts) == pieces + 1       # one per piece + the final reduce


def test_empty_text_never_calls_llm(fake_llm):
    assert ma.clean_transcript("   ", fake_llm) == ("", "")
    assert ma.generate_minutes("", fake_llm) == ""
    assert ma.translate("", "Spanish", fake_llm) == ""
    assert fake_llm.calls.prompts == []


def test_translate_fills_language(fake_llm):
    assert ma.translate("hello", "Spanish", fake_llm) == "TRADUCIDO"
    assert "Spanish" in fake_llm.calls.prompts[0]


# ---- the downloadable file + the whole pipeline ---------------------------
def test_save_minutes_writes_file(tmp_path):
    path = Path(ma.save_minutes("M", "T", tmp_path))
    assert path.name == "meeting_minutes_and_tasks.txt"
    assert path.read_text() == "M\n\n===== TRANSLATION =====\n\nT"


def test_process_meeting_returns_every_part(fake_llm, fake_transcriber, tmp_path):
    r = ma.process_meeting("any.wav", llm=fake_llm, transcriber=fake_transcriber, output_dir=tmp_path)
    assert set(r) == {"raw", "cleaned", "changed_words", "minutes", "translation", "file"}
    assert r["raw"].startswith("good morning") and r["minutes"] == "MINUTES" and r["translation"] == ""
    assert Path(r["file"]).read_text() == "MINUTES"


def test_process_meeting_feeds_cleaned_text_to_minutes(fake_llm, fake_transcriber, tmp_path):
    ma.process_meeting("any.wav", llm=fake_llm, transcriber=fake_transcriber, output_dir=tmp_path)
    assert "CLEANED." in fake_llm.calls.prompts[-1]        # last prompt = minutes, built from the cleaned text


def test_process_meeting_removes_non_ascii_before_the_llm(fake_llm, tmp_path):
    ma.process_meeting("a.wav", llm=fake_llm, transcriber=lambda p: "café \U0001F600 ready", output_dir=tmp_path)
    assert "\U0001F600" not in fake_llm.calls.prompts[0]


def test_process_meeting_translation_when_requested(fake_llm, fake_transcriber, tmp_path):
    r = ma.process_meeting("any.wav", translate_to="Spanish", llm=fake_llm,
                           transcriber=fake_transcriber, output_dir=tmp_path)
    assert r["translation"] == "TRADUCIDO" and "TRANSLATION" in Path(r["file"]).read_text()


def test_process_meeting_silent_audio_raises(fake_llm, tmp_path):
    with pytest.raises(ValueError, match="No speech"):
        ma.process_meeting("s.wav", llm=fake_llm, transcriber=lambda p: "   ", output_dir=tmp_path)


# ---- sample data, UI, starter files --------------------------------------
def test_sample_files_exist_and_are_not_empty():
    for name in ("sample_meeting_script.txt", "sample_raw_transcript.txt", "sample_earnings_call_script.txt",
                 "sample_earnings_raw_transcript.txt", "make_sample_audio.sh"):
        assert (DATA / name).read_text().strip()


def test_workflow_image_is_in_the_readme():
    assert (LAB / "images" / "ai-meeting-assistant-workflow.png").stat().st_size > 1000
    assert "images/ai-meeting-assistant-workflow.png" in (LAB / "README.md").read_text()


def test_app_builds_and_handles_missing_audio():
    gr = pytest.importorskip("gradio")
    import app
    assert app.build_ui() is not None
    with pytest.raises(gr.Error):
        app.handle_click(None, "None", "gemma3:4b", 0.2)


def test_starter_has_four_todos_and_both_files_parse():
    starter = (LAB / "starter" / "speech_analyzer.py").read_text()
    solution = (LAB / "starter" / "speech_analyzer_solution.py").read_text()
    ast.parse(starter)
    ast.parse(solution)
    assert starter.count("# TODO") == 4 and "# TODO" not in solution
    assert "ChatOllama" in solution and "RunnablePassthrough()" in solution and "whisper-medium" in solution


def test_no_ibm_code_left():
    """Comments may MENTION IBM (we explain what changed) but no code may import or call it."""
    for f in list(LAB.glob("*.py")) + list((LAB / "starter").glob("*.py")):
        text = f.read_text()
        for banned in ("ibm_watsonx_ai", "langchain_ibm", "WatsonxLLM", "WatsonxEmbeddings", "granite-4"):
            assert banned not in text, f"{banned} found in {f.name}"


# ---- real model (auto-skipped when Ollama is not running) -----------------
@pytest.mark.model
@needs_ollama
def test_real_gemma_expands_spoken_401k():
    raw = (DATA / "sample_earnings_raw_transcript.txt").read_text()
    cleaned, _ = ma.clean_transcript(raw[:700])
    assert "401" in cleaned
