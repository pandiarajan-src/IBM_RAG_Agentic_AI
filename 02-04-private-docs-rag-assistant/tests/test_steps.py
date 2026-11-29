"""Smoke tests: every step script and exercise solution must actually run (against the fake Ollama).

Students learn by running these scripts, so a broken script is a broken lesson.
Each script runs in a SEPARATE Python process, exactly as a student would run it.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def run(script: str, *args: str, stdin: str = "") -> str:
    result = subprocess.run(
        [sys.executable, script, *args], cwd=ROOT, env=os.environ.copy(), input=stdin,
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, f"{script} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


def test_step1_load_split():
    out = run("step1_load_split.py")
    assert "character splitter" in out and "recursive splitter" in out


def test_step2_embed_store():
    out = run("step2_embed_store.py")
    assert "ingested" in out and "already_loaded" in out


def test_step3_retrieve_qa():
    out = run("step3_retrieve_qa.py")
    assert "Answer:" in out and "map-reduce" in out.lower()


def test_step4_prompt_grounding():
    out = run("step4_prompt_grounding.py")
    assert "GROUNDED answer: I don't know" in out


def test_step5_memory():
    out = run("step5_memory.py")
    assert "rewritten by the LLM" in out and "saved 4 messages" in out


def test_step6_summarize():
    assert "MAP-REDUCE" in run("step6_summarize.py")


def test_step7_agent_loop():
    out = run("step7_agent.py", stdin="What is the smoking policy?\nWhere can I do it?\n/sources\nbye\n")
    assert "Goodbye!" in out and "chunk" in out


def test_exercise1_own_document():
    out = run("exercises/solutions/ex1_own_document.py", "exercises/data/remote_work_and_security_guide.txt", "How many days can I work remotely?")
    assert "ingested" in out and "Summary:" in out


def test_exercise2_return_sources():
    out = run("exercises/solutions/ex2_return_sources.py", "Can I smoke in company vehicles?")
    assert "Source chunks the model saw" in out


def test_exercise3_compare_models():
    out = run("exercises/solutions/ex3_compare_models.py", "gemma3:4b", "qwen2.5:7b")
    assert "===== qwen2.5:7b =====" in out
