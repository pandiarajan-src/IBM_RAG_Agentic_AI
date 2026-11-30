import pytest


# ---------- PLUMBING tests (fake embedder, no download) ----------

def test_ids_follow_food_n_pattern(fake_collection):
    ids = fake_collection.get()["ids"]
    assert sorted(ids, key=lambda i: int(i.split("_")[1]))[:3] == ["food_1", "food_2", "food_3"]
    assert len(set(ids)) == len(ids), "ids must be unique"


def test_all_texts_are_stored(lab, fake_collection):
    assert fake_collection.count() == len(lab.TEXTS) == 14


def test_metadata_is_attached(fake_collection):
    metadatas = fake_collection.get()["metadatas"]
    assert all(m == {"source": "grocery_store", "category": "food"} for m in metadatas)


def test_collection_uses_cosine_distance(fake_collection):
    assert fake_collection.configuration["hnsw"]["space"] == "cosine"


def test_search_returns_requested_number_sorted(lab, fake_collection):
    hits = lab.similarity_search(fake_collection, "apple", n_results=3)
    assert len(hits) == 3
    distances = [h["distance"] for h in hits]
    assert distances == sorted(distances), "closest must come first"
    assert set(hits[0]) == {"id", "text", "distance"}


def test_exact_text_is_its_own_nearest_neighbour(lab, fake_collection):
    hits = lab.similarity_search(fake_collection, "pure honey", n_results=1)
    assert hits[0]["text"] == "pure honey"
    assert hits[0]["distance"] == pytest.approx(0.0, abs=1e-5)


def test_asking_for_more_than_exists_does_not_crash(lab, fake_collection):
    assert len(lab.similarity_search(fake_collection, "apple", n_results=100)) == 14


def test_print_hits_handles_empty(lab, capsys):
    lab.print_hits("zzz", [])
    assert 'No documents found similar to "zzz"' in capsys.readouterr().out


# ---------- MEANING tests (real nomic-embed-text via Ollama; skipped if unavailable) ----------

@pytest.mark.model
def test_apple_finds_apple_things(lab, real_collection):
    texts = [h["text"] for h in lab.similarity_search(real_collection, "apple", 3)]
    assert "golden apple" in texts
    assert "fresh red apples" in texts


@pytest.mark.model
def test_meaning_beats_spelling(lab, real_collection):
    """'red fruit' never contains the word 'apple' yet should rank above 'whole wheat bread'."""
    hits = lab.similarity_search(real_collection, "apple", 14)
    rank = {h["text"]: i for i, h in enumerate(hits)}
    assert rank["red fruit"] < rank["whole wheat bread"]


@pytest.mark.model
def test_morning_drink_finds_coffee(lab, real_collection):
    assert lab.similarity_search(real_collection, "morning drink", 1)[0]["text"] == "aromatic coffee beans"
