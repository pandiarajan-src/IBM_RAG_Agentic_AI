"""SQLite tests: document registry and chat memory."""
from rag import db


def test_document_round_trip():
    db.add_document("abc", "policies.txt", 9)
    assert db.get_document("abc")["chunks"] == 9
    assert [d["filename"] for d in db.list_documents()] == ["policies.txt"]
    assert db.delete_document("abc") is True
    assert db.delete_document("abc") is False
    assert db.get_document("abc") is None


def test_messages_keep_order_and_sources():
    db.add_message("s1", "user", "hi")
    db.add_message("s1", "assistant", "hello", [{"n": 1, "source": "a.txt"}])
    messages = db.get_messages("s1")
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["sources"][0]["source"] == "a.txt"
    assert messages[0]["sources"] == []


def test_limit_returns_most_recent_messages_oldest_first():
    for i in range(6):
        db.add_message("s2", "user", f"q{i}")
    assert [m["content"] for m in db.get_messages("s2", limit=2)] == ["q4", "q5"]


def test_sessions_are_isolated_and_clearable():
    db.add_message("a", "user", "one")
    db.add_message("b", "user", "two")
    assert db.clear_session("a") == 1
    assert db.get_messages("a") == []
    assert len(db.get_messages("b")) == 1


def test_sql_injection_text_is_just_text():
    nasty = "x'); DROP TABLE messages; --"
    db.add_message(nasty, "user", nasty)
    assert db.get_messages(nasty)[0]["content"] == nasty
