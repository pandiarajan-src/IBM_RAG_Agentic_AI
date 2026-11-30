"""Tests for the employee similarity search lab.

Read the test names top to bottom: they are a checklist of what the lab must do.
Each test is small on purpose - copy the style when you write your own.
"""

import pytest

from employee_data import employees


# ---------- Step 1: preparing the text ----------

def test_employee_to_text_uses_the_chosen_fields(lab):
    text = lab.employee_to_text(employees[0])  # John Doe
    assert "Software Engineer" in text
    assert "Engineering" in text
    assert "5 years" in text
    assert "Python, JavaScript, React" in text
    assert "New York" in text
    assert "Full-time" in text


def test_employee_to_text_leaves_out_the_name(lab):
    assert "John" not in lab.employee_to_text(employees[0])


# ---------- Steps 2-3: collection + storing (PLUMBING, fake embedder) ----------

def test_all_employees_are_stored(fake_collection):
    assert fake_collection.count() == len(employees) == 15


def test_ids_come_from_the_data(fake_collection):
    ids = fake_collection.get()["ids"]
    assert set(ids) == {f"employee_{n}" for n in range(1, 16)}


def test_metadata_is_attached_and_experience_stays_a_number(fake_collection):
    item = fake_collection.get(ids=["employee_4"])
    meta = item["metadatas"][0]
    assert meta["name"] == "Michael Brown"
    assert meta["department"] == "Engineering"
    assert meta["experience"] == 12 and isinstance(meta["experience"], int)


def test_collection_uses_cosine_distance(fake_collection):
    assert fake_collection.configuration["hnsw"]["space"] == "cosine"


# ---------- Step 4: searching (PLUMBING, fake embedder) ----------

def test_search_returns_requested_number_sorted_closest_first(lab, fake_collection):
    hits = lab.similarity_search(fake_collection, "Python React", n_results=4)
    assert len(hits) == 4
    distances = [h["distance"] for h in hits]
    assert distances == sorted(distances), "closest must come first"
    assert set(hits[0]) == {"id", "text", "distance", "metadata"}


def test_a_stored_text_is_its_own_nearest_neighbour(lab, fake_collection):
    exact = lab.employee_to_text(employees[11])  # Kevin Martinez, DevOps
    hit = lab.similarity_search(fake_collection, exact, n_results=1)[0]
    assert hit["id"] == "employee_12"
    assert hit["distance"] == pytest.approx(0.0, abs=1e-5)


def test_shared_words_find_the_right_people(lab, fake_collection):
    """The fake model only matches WORDS - enough to prove the plumbing works."""
    ids = [h["id"] for h in lab.similarity_search(fake_collection, "Docker Kubernetes AWS", 1)]
    assert ids == ["employee_12"]


def test_asking_for_more_than_exists_does_not_crash(lab, fake_collection):
    assert len(lab.similarity_search(fake_collection, "engineer", n_results=100)) == 15


# ---------- Bonus: metadata filters ----------

def test_filter_by_department(lab, fake_collection):
    hits = lab.similarity_search(fake_collection, "anything", 10, where={"department": "Marketing"})
    assert len(hits) == 4  # Jane, Emily, Jessica, Rachel
    assert {h["metadata"]["department"] for h in hits} == {"Marketing"}


def test_filter_by_experience_number(lab, fake_collection):
    hits = lab.similarity_search(fake_collection, "anything", 15, where={"experience": {"$gte": 15}})
    assert sorted(h["metadata"]["name"] for h in hits) == ["Alex Rodriguez", "Chris Evans", "David Lee"]


# ---------- Step 0 + 6: Ollama check and the LLM recommendation (FAKE chat client) ----------

class FakeChatClient:
    """Pretends to be ollama.Client: remembers what we sent, returns a canned answer."""

    def __init__(self):
        self.calls = []

    def chat(self, model, messages, options=None):
        self.calls.append({"model": model, "messages": messages, "options": options})
        return {"message": {"content": "  Kevin Martinez is the best fit.  "}}


def test_check_ollama_reports_unreachable_server_in_plain_words(lab):
    if not hasattr(lab, "check_ollama"):
        pytest.skip("check_ollama is only in solution.py")
    problems = lab.check_ollama(url="http://127.0.0.1:9")  # nothing listens on port 9
    assert problems and "Cannot reach Ollama" in problems[0]


def test_recommendation_prompt_contains_the_matches_and_the_question(lab, fake_collection):
    hits = lab.similarity_search(fake_collection, "Docker Kubernetes AWS", n_results=3)
    client = FakeChatClient()
    answer = lab.recommend_with_llm("Docker Kubernetes AWS", hits, client=client)

    assert answer == "Kevin Martinez is the best fit."  # stripped
    prompt = client.calls[0]["messages"][0]["content"]
    assert "Docker Kubernetes AWS" in prompt
    for hit in hits:
        assert hit["metadata"]["name"] in prompt
    assert "ONLY" in prompt, "the prompt must tell the model to stay inside the given facts"
    assert client.calls[0]["model"] == lab.CHAT_MODEL == "gemma3:4b"


def test_recommendation_with_no_hits_skips_the_model(lab):
    client = FakeChatClient()
    assert lab.recommend_with_llm("anything", [], client=client) == "No candidates to recommend."
    assert client.calls == []


# ---------- Step 5: printing ----------

def test_print_hits_handles_empty(lab, capsys):
    lab.print_hits("zzz", [])
    assert 'No employees found similar to "zzz"' in capsys.readouterr().out


def test_print_hits_shows_name_and_distance(lab, fake_collection, capsys):
    lab.print_hits("Python", lab.similarity_search(fake_collection, "Python", 2))
    out = capsys.readouterr().out
    assert "Top 2 employees" in out and "distance:" in out


# ---------- MEANING tests (real nomic-embed-text via Ollama; skipped if not running) ----------

@pytest.mark.ollama
def test_python_react_query_finds_software_engineers(lab, real_collection):
    ids = [h["id"] for h in lab.similarity_search(real_collection, "software engineers with Python and React skills", 3)]
    assert "employee_1" in ids or "employee_10" in ids


@pytest.mark.ollama
def test_devops_query_finds_the_devops_engineer(lab, real_collection):
    assert lab.similarity_search(real_collection, "run cloud servers and deployment pipelines with containers", 3)[0]["id"] in {"employee_12", "employee_4"}


@pytest.mark.ollama
def test_leadership_query_finds_a_leader(lab, real_collection):
    ids = [h["id"] for h in lab.similarity_search(real_collection, "who can lead a team and mentor others", 3)]
    assert "employee_6" in ids


@pytest.mark.ollama
def test_marketing_query_finds_marketing(lab, real_collection):
    top = lab.similarity_search(real_collection, "social media content and SEO", 1)[0]
    assert top["metadata"]["department"] == "Marketing"


@pytest.mark.ollama
def test_hr_query_finds_hr(lab, real_collection):
    top = lab.similarity_search(real_collection, "recruiting and employee relations", 1)[0]
    assert top["metadata"]["department"] == "HR"
