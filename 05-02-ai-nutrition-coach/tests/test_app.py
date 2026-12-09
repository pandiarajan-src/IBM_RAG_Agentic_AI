"""Tests for app.py - the web layer. The AI is replaced by a fake, so these are instant."""

import pytest
from fastapi.testclient import TestClient

import app as webapp
import nutrition_coach as coach


@pytest.fixture
def client(monkeypatch):
    """A test browser + a fake 'collection' so no Ollama is touched."""
    monkeypatch.setattr(webapp, "get_collection", lambda: object())
    return TestClient(webapp.app)


def fake_report(name="french fries"):
    return {
        "items": [{"seen_as": name, "matched_to": "french fries", "grams": 120, "calories": 374,
                   "protein_g": 4.1, "carbs_g": 49.2, "fat_g": 18.0, "fiber_g": 4.6, "source": "database", "distance": 0.1}],
        "totals": {"calories": 374, "protein_g": 4.1, "carbs_g": 49.2, "fat_g": 18.0, "fiber_g": 4.6},
        "guessed_count": 0,
        "advice": "Swap the fries for a side salad.",
        "image_jpeg": b"\xff\xd8\xff fake",
    }


def test_home_page_shows_the_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "AI Nutrition Coach" in response.text
    assert 'type="file"' in response.text
    assert "lose weight" in response.text  # the goal dropdown is filled from coach.GOALS


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_shows_the_report(client, monkeypatch, png_bytes):
    monkeypatch.setattr(coach, "analyze_meal", lambda raw, **kw: fake_report())

    response = client.post("/analyze", files={"file": ("lunch.png", png_bytes, "image/png")}, data={"goal": "weight_loss"})

    assert response.status_code == 200
    assert "374 kcal" in response.text
    assert "Swap the fries for a side salad." in response.text
    assert "data:image/jpeg;base64," in response.text  # the analysed photo is shown back


def test_analyze_passes_form_values_to_the_pipeline(client, monkeypatch, png_bytes):
    seen = {}

    def spy(raw, goal, question, collection):
        seen.update(goal=goal, question=question, size=len(raw))
        return fake_report()

    monkeypatch.setattr(coach, "analyze_meal", spy)
    client.post("/analyze", files={"file": ("a.png", png_bytes, "image/png")}, data={"goal": "muscle_gain", "question": "  Enough protein?  "})

    assert seen == {"goal": "muscle_gain", "question": "Enough protein?", "size": len(png_bytes)}


def test_html_in_ai_output_is_escaped_not_executed(client, monkeypatch, png_bytes):
    report = fake_report(name="<script>alert(1)</script>")
    report["advice"] = "<img src=x onerror=alert(2)>"
    monkeypatch.setattr(coach, "analyze_meal", lambda raw, **kw: report)

    html = client.post("/analyze", files={"file": ("a.png", png_bytes, "image/png")}).text

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "<img src=x" not in html  # the user's own page template has a different <img>


def test_empty_upload_is_a_friendly_400(client):
    response = client.post("/analyze", files={"file": ("empty.png", b"", "image/png")})
    assert response.status_code == 400 and "choose a photo" in response.text


def test_missing_file_is_rejected(client):
    assert client.post("/analyze", data={"goal": "balanced"}).status_code == 422  # FastAPI validation


def test_too_big_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(webapp, "MAX_UPLOAD_BYTES", 10)
    response = client.post("/analyze", files={"file": ("big.png", b"x" * 100, "image/png")})
    assert response.status_code == 413 and "too big" in response.text


def test_coach_errors_become_a_message_on_the_page(client, monkeypatch, png_bytes):
    def boom(raw, **kw):
        raise coach.CoachError("Cannot reach Ollama. Open the Ollama app.")

    monkeypatch.setattr(coach, "analyze_meal", boom)
    response = client.post("/analyze", files={"file": ("a.png", png_bytes, "image/png")})
    assert response.status_code == 400 and "Cannot reach Ollama" in response.text


def test_not_an_image_gets_the_real_error(client, png_bytes):
    # No monkeypatching of analyze_meal: the real prepare_image rejects the text file.
    # (Stage 1 fails before any model is called, so no Ollama is needed.)
    response = client.post("/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400 and "not a readable image" in response.text
