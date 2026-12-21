"""
Tests for sql_agent.py -- the agent WIRING, with a fake LLM.

Real LLMs are slow and give slightly different answers each run, so a unit
test must not depend on them.  Instead we use a *puppet* LLM that replays a
pre-written script, like an actor reading lines:

    step 1: "I will list the tables"          -> agent runs the real tool
    step 2: "I will run SELECT COUNT(*) ..."  -> agent runs the real query
    step 3: "The answer is 3"                 -> agent returns it

This proves that OUR code connects LLM + database + tools correctly.
The database is a throw-away SQLite file, so Postgres isn't needed either.

Run:  uv run pytest tests/test_agent.py -v
"""
import sqlite3

import pytest
from langchain_community.utilities import SQLDatabase
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage

import sql_agent


@pytest.fixture
def tiny_db(tmp_path):
    """A small SQLite database with 3 artists, created fresh for each test."""
    path = tmp_path / "tiny.db"
    # Build the data FIRST with plain sqlite3: SQLDatabase looks at the tables
    # once, when it is created, so the tables must already exist by then.
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE artist (artistid INTEGER PRIMARY KEY, name TEXT)")
    con.executemany("INSERT INTO artist VALUES (?, ?)", [(1, "AC/DC"), (2, "Accept"), (3, "Aerosmith")])
    con.commit()
    con.close()
    return SQLDatabase.from_uri(f"sqlite:///{path}")


def tool_results(agent, question: str) -> list[str]:
    """Run the agent and return what each tool printed (the 'Observations').

    The fake LLM's final words are pre-written, so asserting on them proves
    nothing.  The real proof is that the SQL tool really queried the database.
    """
    agent.return_intermediate_steps = True
    result = agent.invoke({"input": question})
    return [str(observation) for _action, observation in result["intermediate_steps"]]


class PuppetToolLLM(FakeMessagesListChatModel):
    """A fake chat model that replays `responses` in order and pretends to support tools."""

    def bind_tools(self, tools, **kwargs):  # the real model uses this to learn its tools
        return self


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    """Build the message a real model sends when it wants to use a tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_tool_calling_agent_answers_from_the_database(tiny_db):
    script = [
        tool_call("sql_db_list_tables", {"tool_input": ""}, "1"),
        tool_call("sql_db_query", {"query": "SELECT COUNT(*) FROM artist"}, "2"),
        AIMessage(content="There are 3 artists."),
    ]
    agent = sql_agent.build_agent(PuppetToolLLM(responses=script), tiny_db,
                                  agent_type="tool-calling", verbose=False)
    observations = tool_results(agent, "How many artists are there?")
    assert "artist" in observations[0]            # tool 1 listed the real tables
    assert "3" in observations[1]                 # tool 2 ran COUNT(*) and got 3


def test_react_agent_answers_from_the_database(tiny_db):
    # The "text" style of agent: the model writes Thought / Action / Final Answer.
    script = iter([
        AIMessage(content="Thought: look at tables\nAction: sql_db_list_tables\nAction Input: "),
        AIMessage(content="Thought: count them\nAction: sql_db_query\n"
                          "Action Input: SELECT COUNT(*) FROM artist"),
        AIMessage(content="Thought: I now know the final answer\nFinal Answer: There are 3 artists."),
    ])
    agent = sql_agent.build_agent(GenericFakeChatModel(messages=script), tiny_db,
                                  agent_type="zero-shot-react-description", verbose=False)
    observations = tool_results(agent, "How many artists are there?")
    assert "artist" in observations[0]            # tool 1 listed the real tables
    assert "3" in observations[1]                 # tool 2 ran COUNT(*) and got 3


def test_agent_has_the_four_sql_tools(tiny_db):
    agent = sql_agent.build_agent(PuppetToolLLM(responses=[AIMessage(content='hi')]), tiny_db,
                                  agent_type="tool-calling", verbose=False)
    names = {tool.name for tool in agent.tools}
    assert names == {"sql_db_query", "sql_db_schema", "sql_db_list_tables", "sql_db_query_checker"}


def test_config_uses_openai_luna_and_postgres():
    assert sql_agent.OPENAI_MODEL == "gpt-6-luna"
    assert sql_agent.AGENT_TYPE == "tool-calling"
    assert sql_agent.DB_URI.startswith("postgresql+psycopg://")


def test_llm_is_built_without_calling_the_network(monkeypatch):
    # A dummy key is enough to build the client; nothing is sent to OpenAI.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-for-tests")
    llm = sql_agent.build_llm()
    assert llm.model_name == "gpt-6-luna"
    assert llm.reasoning_effort == "none"
