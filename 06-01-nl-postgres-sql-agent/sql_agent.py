"""
sql_agent.py  --  Lab 12: a Natural-Language -> Postgres SQL agent
===================================================================

THE BIG IDEA (read this first)
------------------------------
Imagine a brand-new analyst who has never seen your database.  You ask:
"Which 5 artists have the most albums?"  A good analyst would:

    1. LOOK  at the list of tables                (what exists?)
    2. READ  the columns of the relevant tables   (how do they connect?)
    3. WRITE a SQL query
    4. RUN   it, and if it errors, FIX it and retry
    5. EXPLAIN the result in plain English

That "think -> use a tool -> look at the result -> think again" loop is what
an AI *agent* is.  Here the analyst's brain is an LLM (OpenAI's gpt-6-luna) and
the analyst's hands are four ready-made tools that LangChain gives us:

    sql_db_list_tables   -> lists the tables
    sql_db_schema        -> shows columns + a few sample rows of a table
    sql_db_query_checker -> asks the LLM to double-check a query
    sql_db_query         -> actually runs the query on Postgres

We write almost no logic ourselves.  LangChain's built-in `create_sql_agent`
wires the LLM + tools + loop together for us.  Our file only has 3 jobs:
    (a) create the LLM        -> build_llm()
    (b) connect the database  -> build_db()
    (c) hand both to LangChain -> build_agent()

HOW TO RUN
----------
    uv run python sql_agent.py --prompt "How many artists are there?"
    uv run python sql_agent.py                # interactive chat mode
"""
import argparse
import os
import sys
import warnings

# langchain-community prints a "this package is being sunset" notice on import.
# It is harmless for this lab, so we hide it to keep the output clean.
warnings.filterwarnings("ignore", category=DeprecationWarning)

# `create_sql_agent` is LangChain's built-in agent factory for SQL databases.
from langchain_community.agent_toolkits import create_sql_agent
# `SQLDatabase` wraps a database connection and knows how to describe it to an LLM.
from langchain_community.utilities import SQLDatabase
# `ChatOpenAI` is the LangChain adapter for OpenAI's chat models.
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# Which OpenAI model writes the SQL?
#   gpt-6-luna = OpenAI's cheapest GPT-6 tier ("Luna"), about $0.10 per million
#   input tokens.  One question costs a small fraction of a cent.
#   Why not a local model?  Small local models (7B) often could not follow the
#   agent's tool-calling format, so they printed JSON instead of running tools.
OPENAI_MODEL = "gpt-6-luna"

# The API key is NOT written in code (never put secrets in source files!).
# ChatOpenAI automatically reads it from the environment variable OPENAI_API_KEY,
# which you already export in ~/.zshrc.

# How does the agent talk to the model?
#   "tool-calling" = the model sends a structured "please run this tool" message.
#   Big hosted models do this reliably.
AGENT_TYPE = "tool-calling"

# Database address, written as a "connection URI":
#   dialect+driver://user:password@host:port/database
# We connect as `agent_reader`, a role that can only SELECT (see README, "Safety").
DB_URI = os.getenv(
    "DB_URI", "postgresql+psycopg://agent_reader:agent_reader@localhost:5432/chinook"
)


# ---------------------------------------------------------------------------
# (a) THE BRAIN: the LLM
# ---------------------------------------------------------------------------
def build_llm() -> ChatOpenAI:
    """Create the chat model that will think and write SQL."""
    return ChatOpenAI(
        model=OPENAI_MODEL,
        # GPT-6 models can "think" before answering (reasoning).  OpenAI only
        # allows tool calling on the classic Chat Completions endpoint when
        # reasoning is switched off, and for simple SQL we don't need it:
        # "none" is also the fastest and cheapest setting.
        reasoning_effort="none",
        # No `temperature` setting here: reasoning-family models manage their
        # own randomness, so OpenAI may reject that parameter.
    )


# ---------------------------------------------------------------------------
# (b) THE DATA: the database connection
# ---------------------------------------------------------------------------
def build_db() -> SQLDatabase:
    """Connect to Postgres and wrap it so the agent can inspect it."""
    return SQLDatabase.from_uri(
        DB_URI,
        # When the agent asks "show me the table", we also include 2 example
        # rows.  Seeing real values ('Rock', 'AC/DC') helps the LLM write
        # correct WHERE clauses, like a new hire glancing at a few records.
        sample_rows_in_table_info=2,
    )


# ---------------------------------------------------------------------------
# (c) THE AGENT: brain + data + tools, wired by LangChain
# ---------------------------------------------------------------------------
def build_agent(llm, db, agent_type: str = AGENT_TYPE, verbose: bool = True):
    """Build the SQL agent.

    `llm` and `db` are passed in (instead of created in here) so that our tests
    can plug in a fake LLM and a throw-away database.  Same code, safe testing.
    """
    return create_sql_agent(
        llm=llm,
        db=db,                    # create_sql_agent builds the 4 SQL tools from this
        agent_type=agent_type,    # how the LLM and tools talk to each other
        verbose=verbose,          # print every Thought / Action / Observation so you
                                  # can WATCH the agent work - the best way to learn!
        top_k=10,                 # tell the LLM: "return at most 10 rows unless asked"
        max_iterations=10,        # safety brake: stop after 10 think-act loops
        # If the LLM replies in a broken format, tell it to retry instead of crashing.
        agent_executor_kwargs={"handle_parsing_errors": True},
    )


def ask(agent, question: str) -> str:
    """Send one plain-English question to the agent and return its final answer."""
    # The agent expects a dict with the key "input" and returns a dict with "output".
    result = agent.invoke({"input": question})
    return result["output"]


# ---------------------------------------------------------------------------
# Friendly pre-flight checks: fail early with a helpful message, not a stack trace.
# ---------------------------------------------------------------------------
def check_services() -> SQLDatabase:
    """Make sure the API key is set and Postgres is reachable.

    Returns the connected database so main() can reuse it.
    """
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.\n"
                 "  -> Add  export OPENAI_API_KEY=...  to ~/.zshrc and open a new terminal.")
    try:
        db = build_db()          # connecting happens here, so a down server fails here
        db.run("SELECT 1")
    except Exception as err:
        sys.exit(f"Cannot reach Postgres ({err.__class__.__name__}).\n"
                 "  -> Is it running?   brew services start postgresql@17\n"
                 "  -> Did you load the data?   ./scripts/load_chinook.sh")
    return db


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Postgres questions in plain English.")
    parser.add_argument("--prompt", help="One question to ask. Omit it for interactive mode.")
    args = parser.parse_args()

    db = check_services()                 # (b) database  (with friendly error messages)
    agent = build_agent(build_llm(), db)  # (a) LLM + (c) agent

    if args.prompt:                       # one-shot mode
        print("\nANSWER:", ask(agent, args.prompt))
        return

    print(f"Chat with the Chinook music-store database (model: {OPENAI_MODEL}).")
    print("Type a question, or 'exit' to quit.\n")
    while True:                           # interactive mode
        question = input("You > ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            print("\nANSWER:", ask(agent, question), "\n")


if __name__ == "__main__":
    main()
