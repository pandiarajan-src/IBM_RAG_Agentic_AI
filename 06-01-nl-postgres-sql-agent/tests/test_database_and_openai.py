"""
Tests that need the REAL services (Postgres with Chinook loaded, and an OpenAI key).

If a service is not running, the matching tests are SKIPPED, not failed, so
`uv run pytest` is always safe to run.

Run:  uv run pytest tests/test_database_and_openai.py -v
"""
import os
import re

import pytest

import sql_agent


def _postgres_ready() -> bool:
    try:
        sql_agent.build_db().run("SELECT COUNT(*) FROM artist")
        return True
    except Exception:
        return False


def _openai_ready() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


needs_postgres = pytest.mark.skipif(not _postgres_ready(), reason="Postgres/Chinook not loaded")
needs_openai = pytest.mark.skipif(not _openai_ready(), reason="OPENAI_API_KEY not set")


@needs_postgres
def test_chinook_tables_exist():
    tables = sql_agent.build_db().get_usable_table_names()
    for expected in ["album", "artist", "customer", "genre", "invoice", "invoiceline", "track"]:
        assert expected in tables


@needs_postgres
def test_chinook_has_data():
    rows = sql_agent.build_db().run("SELECT COUNT(*) FROM track")
    assert int(re.search(r"\d+", rows).group()) > 1000


@needs_postgres
def test_agent_database_user_is_read_only():
    """SAFETY: even if the LLM writes DROP TABLE, Postgres itself must refuse."""
    db = sql_agent.build_db()
    with pytest.raises(Exception):          # Postgres answers "read-only transaction"
        db.run("DROP TABLE artist")


@needs_postgres
@needs_openai
def test_real_agent_counts_artists():
    """End-to-end: real LLM + real database.  Slower, and answers can vary."""
    db = sql_agent.build_db()
    truth = re.search(r"\d+", db.run("SELECT COUNT(*) FROM artist")).group()
    agent = sql_agent.build_agent(sql_agent.build_llm(), db, verbose=False)
    answer = sql_agent.ask(agent, "How many artists are there?")
    assert truth in answer.replace(",", "")
