"""Tests for food_core.py (search, filters, CRUD) and cli_search.py.

Each test is a tiny story: ARRANGE (use the fixture), ACT (call one function),
ASSERT (check the result). Read them as documentation of how the code behaves.
"""

import pytest

import cli_search
import food_core as core


# ---------------- preparing data ----------------
def test_food_to_text_mentions_key_facts(foods):
    text = core.food_to_text(foods[0])  # Margherita Pizza
    assert "Margherita Pizza" in text
    assert "Italian" in text and "Mozzarella" in text


def test_metadata_holds_only_simple_types(foods):
    meta = core.food_to_metadata(foods[0])
    assert all(isinstance(v, (str, int, float, bool)) for v in meta.values())
    assert meta["calories"] == 800 and meta["cuisine_type"] == "Italian"


def test_first_number_handles_strings():
    assert core._first_number("45g") == 45
    assert core._first_number(300) == 300
    assert core._first_number("n/a", default=-1) == -1


def test_to_text_flattens_nested_values():
    assert core._to_text({"taste": "Sweet", "tags": ["a", "b"]}) == "taste: Sweet, tags: a, b"


# ---------------- storing ----------------
def test_collection_has_every_food(collection, foods):
    assert collection.count() == len(foods)


# ---------------- searching ----------------
def test_search_returns_requested_count_sorted_best_first(collection):
    hits = core.search_foods(collection, "grilled chicken", n_results=4)
    assert len(hits) == 4
    distances = [h["distance"] for h in hits]
    assert distances == sorted(distances)  # smaller distance = better = first


def test_similarity_is_one_minus_distance(collection):
    hit = core.search_foods(collection, "pizza", n_results=1)[0]
    assert hit["similarity"] == pytest.approx(1 - hit["distance"])


def test_cuisine_filter_is_case_insensitive(collection):
    hits = core.search_foods(collection, "tasty dinner", n_results=10, cuisine="italian")
    assert hits and {h["cuisine"] for h in hits} == {"Italian"}


def test_calorie_filter(collection):
    hits = core.search_foods(collection, "food", n_results=20, max_calories=200)
    assert hits and all(h["calories"] <= 200 for h in hits)


def test_ingredient_filter(collection):
    hits = core.search_foods(collection, "dinner", n_results=5, ingredient="Chicken")
    assert hits and all("chicken" in h["metadata"]["ingredients"] for h in hits)


def test_filters_combine(collection):
    hits = core.search_foods(collection, "food", n_results=10, cuisine="Indian", max_calories=300)
    assert hits and all(h["cuisine"] == "Indian" and h["calories"] <= 300 for h in hits)


def test_impossible_filters_return_nothing(collection):
    assert core.search_foods(collection, "food", max_calories=1) == []


def test_known_cuisines(collection):
    assert "Italian" in core.known_cuisines(collection)


# ---------------- CRUD ----------------
NEW_FOOD = {
    "food_name": "Dragonfruit Smoothie Bowl",
    "food_description": "Frozen dragonfruit blended thick, topped with granola.",
    "food_calories_per_serving": 210,
    "food_ingredients": ["Dragonfruit", "Granola"],
    "cuisine_type": "Fusion",
    "cooking_method": "Blending",
}


def test_add_then_search_finds_it_immediately(collection):
    saved = core.add_food(collection, NEW_FOOD)
    assert saved["food_id"] == 21  # next id after the 20 samples
    hits = core.search_foods(collection, "dragonfruit smoothie bowl", n_results=1)
    assert hits[0]["name"] == "Dragonfruit Smoothie Bowl"


def test_update_changes_filters_and_text(collection):
    core.update_food(collection, 1, {"food_calories_per_serving": 150})
    assert core.get_food(collection, 1)["food_calories_per_serving"] == 150
    hits = core.search_foods(collection, "margherita pizza", n_results=1, max_calories=200)
    assert hits and hits[0]["name"] == "Margherita Pizza"


def test_update_missing_returns_none(collection):
    assert core.update_food(collection, 999, {"cuisine_type": "X"}) is None


def test_delete_removes_from_search(collection):
    assert core.delete_food(collection, 1) is True
    assert collection.count() == 19
    names = [h["name"] for h in core.search_foods(collection, "margherita pizza", n_results=19)]
    assert "Margherita Pizza" not in names
    assert core.delete_food(collection, 1) is False  # already gone


# ---------------- numpy cross-check ----------------
def test_manual_cosine_matches_chroma(collection):
    by_chroma, by_hand = core.explain_similarity(collection, "spicy chicken curry", 8)
    assert by_chroma == pytest.approx(by_hand, abs=1e-4)


def test_cosine_similarity_basics():
    assert core.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert core.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


# ---------------- the CLI (typed answers are faked) ----------------
def run_cli(monkeypatch, capsys, collection, answers):
    """Feed `answers` to input() one by one, run the menu, return what was printed."""
    feed = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(feed))
    cli_search.main(collection)
    return capsys.readouterr().out


def test_cli_search_and_quit(monkeypatch, capsys, collection):
    out = run_cli(monkeypatch, capsys, collection, ["1", "pizza", "0"])
    assert "Margherita Pizza" in out and "Bye!" in out


def test_cli_add_and_delete(monkeypatch, capsys, collection):
    answers = ["4", "Test Toast", "crunchy toast", "French", "Toasting", "150", "bread, butter",
               "6", "21", "0"]
    out = run_cli(monkeypatch, capsys, collection, answers)
    assert "Added 'Test Toast' with id 21" in out and "Deleted food 21" in out


def test_cli_rejects_bad_menu_choice(monkeypatch, capsys, collection):
    out = run_cli(monkeypatch, capsys, collection, ["banana", "0"])
    assert "Please choose a number" in out


# ---------------- MEANING tests: real nomic-embed-text via Ollama ----------------
@pytest.mark.model
def test_real_model_sweet_finds_dessert(real_collection):
    hits = core.search_foods(real_collection, "something sweet to finish a meal", n_results=5)
    assert any(h["name"] in {"Tiramisu", "Apple Pie", "Gulab Jamun", "Fruit Salad"} for h in hits)


@pytest.mark.model
def test_real_model_vegan_protein(real_collection):
    hits = core.search_foods(real_collection, "plant-based chickpea curry", n_results=3)
    assert "Chana Masala" in [h["name"] for h in hits]
