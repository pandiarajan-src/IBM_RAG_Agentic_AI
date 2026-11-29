"""Handlers directly, then end to end over HTTP like a browser."""
import gradio as gr
import pytest

import app


def test_load_samples_fills_the_index_and_the_dropdown():
    status, rows, dd = app.load_samples()
    assert "Priya Raman" in status
    assert [r[0] for r in rows][0] == "Elena Vasquez"
    assert dd.value == "Elena Vasquez" and len(dd.choices) == 5


def test_generate_returns_openers_and_sources(loaded):
    openers, sources = app.generate("Marcus Okafor", "marathon", "I run too", 3)
    assert openers.startswith("1. ")
    assert "[1] Marcus Okafor" in sources


def test_generate_without_a_person_is_an_error():
    with pytest.raises(gr.Error, match="Pick a person"):
        app.generate(None, "", "", 4)


def test_add_profile_from_pasted_text():
    status, rows, dd = app.add_profile("Sam Lee", "Interests:\nChess, teaching kids on Saturdays.")
    assert "Added **Sam Lee**" in status
    assert rows == [["Sam Lee"]] and dd.value == "Sam Lee"


def test_add_profile_without_a_name_is_an_error():
    with pytest.raises(gr.Error, match="Add a name"):
        app.add_profile("", "Loves chess.")


def test_end_to_end_over_http():
    from gradio_client import Client

    _, url, _ = app.demo.launch(prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        status, table, _ = client.predict(api_name="/load_samples")
        assert "Tom Nguyen" in status
        openers, sources = client.predict("Tom Nguyen", "beehives", "", 3, api_name="/generate")
        assert "beehives" in openers.lower() or "beehives" in sources.lower()
        assert "[1] Tom Nguyen" in sources
    finally:
        app.demo.close()
