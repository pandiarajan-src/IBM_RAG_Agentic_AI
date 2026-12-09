"""Tests for nutrition_coach.py - one test per stage of the pipeline, plus the whole thing."""

import base64
import io

import pytest
from PIL import Image

import nutrition_coach as coach
from tests.conftest import FakeOllama, fake_embed


# ---------------------------------------------------------------- Stage 1: the image
def test_prepare_image_shrinks_big_photos():
    buffer = io.BytesIO()
    Image.new("RGB", (4000, 3000)).save(buffer, format="PNG")  # a "12-megapixel" photo

    jpeg = coach.prepare_image(buffer.getvalue())

    result = Image.open(io.BytesIO(jpeg))
    assert result.format == "JPEG"
    assert max(result.size) == coach.MAX_IMAGE_SIDE  # longest side shrunk to the limit
    assert result.size == (1024, 768)  # aspect ratio (4:3) is kept


def test_prepare_image_handles_transparent_png():
    buffer = io.BytesIO()
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(buffer, format="PNG")  # has an alpha channel
    assert Image.open(io.BytesIO(coach.prepare_image(buffer.getvalue()))).mode == "RGB"


def test_prepare_image_rejects_non_images():
    with pytest.raises(coach.CoachError, match="not a readable image"):
        coach.prepare_image(b"this is just text, not a picture")


def test_encode_image_roundtrip():
    assert base64.b64decode(coach.encode_image(b"\x00\x01\x02hello")) == b"\x00\x01\x02hello"


# ---------------------------------------------------------------- Stage 2: the vision model
def test_detect_foods_parses_json_and_sends_the_image():
    fake = FakeOllama(detection={"foods": [{"name": "french fries", "portion_grams": 120, "estimated_calories": 370}]})

    detection = coach.detect_foods("BASE64DATA", client=fake)

    assert detection.foods[0].name == "french fries"
    sent = fake.calls[0]
    assert sent["model"] == coach.VISION_MODEL
    assert sent["messages"][0]["images"] == ["BASE64DATA"]  # the photo was attached
    assert sent["format"] == coach.MealDetection.model_json_schema()  # JSON shape was demanded
    assert sent["options"]["temperature"] == 0


def test_detect_foods_survives_garbage_with_a_friendly_error():
    fake = FakeOllama(raw_detection="Sure! Here is your meal: yummy")
    with pytest.raises(coach.CoachError, match="expected format"):
        coach.detect_foods("x", client=fake)


# ---------------------------------------------------------------- Stage 3: table + maths
def test_nutrition_table_loads_with_numbers():
    rows = coach.load_nutrition_rows()
    assert len(rows) >= 50
    assert all(isinstance(r["kcal_per_100g"], float) for r in rows)
    assert all(r["kcal_per_100g"] >= 0 and r["typical_serving_g"] > 0 for r in rows)


def test_collection_holds_every_row(collection):
    assert collection.count() == len(coach.load_nutrition_rows())


def test_lookup_finds_a_close_food(collection):
    row, distance = coach.lookup_food("french fries", collection, fake_embed)
    assert row["name"] == "french fries"
    assert distance < coach.MAX_DISTANCE  # close enough to be trusted


def test_lookup_rejects_a_food_that_is_not_in_the_table(collection):
    row, distance = coach.lookup_food("quantum xylophone", collection, fake_embed)
    assert row is None  # too far -> "not in the table"
    assert distance > coach.MAX_DISTANCE


def test_report_maths_for_a_table_food(collection):
    # Table says white rice = 130 kcal / 100 g, protein 2.7 g / 100 g.  200 g -> double.
    detection = coach.MealDetection(foods=[coach.DetectedFood(name="white rice (cooked)", portion_grams=200, estimated_calories=999)])

    report = coach.build_report(detection, collection, fake_embed)

    item = report["items"][0]
    assert item["source"] == "database"
    assert item["calories"] == 260  # 130 * 200 / 100  (NOT the model's wrong guess of 999)
    assert item["protein_g"] == 5.4  # 2.7 * 2
    assert report["totals"]["calories"] == 260
    assert report["guessed_count"] == 0


def test_report_falls_back_to_the_ai_guess_and_flags_it(collection):
    detection = coach.MealDetection(foods=[coach.DetectedFood(name="quantum xylophone", portion_grams=50, estimated_calories=123)])

    report = coach.build_report(detection, collection, fake_embed)

    item = report["items"][0]
    assert item["source"] == "ai_guess"
    assert item["calories"] == 123
    assert item["protein_g"] is None  # unknown, NOT zero
    assert report["guessed_count"] == 1
    assert report["totals"]["protein_g"] == 0  # unknown values are skipped in the sum


def test_report_ignores_negative_numbers_from_the_model(collection):
    detection = coach.MealDetection(foods=[coach.DetectedFood(name="banana", portion_grams=-50, estimated_calories=-10)])
    assert coach.build_report(detection, collection, fake_embed)["totals"]["calories"] == 0


def test_report_with_no_food(collection):
    report = coach.build_report(coach.MealDetection(foods=[]), collection, fake_embed)
    assert report["items"] == [] and report["totals"]["calories"] == 0


# ---------------------------------------------------------------- Stage 4: advice
def test_advice_prompt_contains_the_facts():
    report = {"items": [{"seen_as": "banana", "grams": 120, "calories": 107}],
              "totals": {"calories": 107, "protein_g": 1.3, "carbs_g": 27.6, "fat_g": 0.4, "fiber_g": 3.1}}
    prompt = coach.build_advice_prompt(report, "muscle_gain", "Is this enough?")
    assert "banana: 120 g, 107 kcal" in prompt
    assert "build muscle" in prompt  # the goal key was translated to a sentence
    assert "Is this enough?" in prompt


def test_advice_for_an_empty_meal_does_not_call_the_model():
    fake = FakeOllama()
    text = coach.coach_advice({"items": [], "totals": {}}, "balanced", "?", client=fake)
    assert "could not see any food" in text
    assert fake.calls == []  # no wasted AI call


# ---------------------------------------------------------------- Everything together
def test_analyze_meal_end_to_end(png_bytes, collection):
    fake = FakeOllama(
        detection={"foods": [
            {"name": "banana", "portion_grams": 120, "estimated_calories": 100},
            {"name": "quantum xylophone", "portion_grams": 30, "estimated_calories": 77},
        ]},
        advice="Nice snack.",
    )

    report = coach.analyze_meal(png_bytes, goal="weight_loss", collection=collection, embed_fn=fake_embed, client=fake)

    assert [i["source"] for i in report["items"]] == ["database", "ai_guess"]
    assert report["totals"]["calories"] == 107 + 77  # banana 89*1.2=106.8 -> 107, plus the guess
    assert report["advice"] == "Nice snack."
    assert report["image_jpeg"].startswith(b"\xff\xd8")  # a real JPEG for the preview
    assert len(fake.calls) == 2  # one vision call + one advice call


def test_goals_are_all_described():
    assert set(coach.GOALS) == {"balanced", "weight_loss", "muscle_gain"}


# ---------------------------------------------------------------- Models missing
def test_missing_models_reports_what_to_pull():
    class FakeList:
        def list(self):
            from types import SimpleNamespace as NS
            return NS(models=[NS(model="nomic-embed-text:latest")])  # only the embedder is installed

    assert coach.missing_models(FakeList()) == ["gemma3:4b"]


def test_require_models_explains_what_to_do_when_ollama_is_off():
    class Broken:
        def list(self):
            raise ConnectionError("refused")

    with pytest.raises(coach.CoachError, match="Cannot reach Ollama"):
        coach.missing_models(Broken())


# ---------------------------------------------------------------- REAL models (auto-skipped)
@pytest.mark.model
def test_real_embeddings_understand_synonyms():
    if _ollama_not_ready():
        pytest.skip("Ollama or the models are not available")
    embed = coach.make_embed_fn()
    table = coach.build_nutrition_collection(embed)
    for query, expected in [("fries", "french fries"), ("spaghetti", "pasta (cooked)"), ("salmon fillet", "grilled salmon")]:
        row, _ = coach.lookup_food(query, table, embed)
        assert row is not None and row["name"] == expected, f"{query!r} matched {row and row['name']!r}"


def _ollama_not_ready() -> bool:
    try:
        return bool(coach.missing_models())
    except coach.CoachError:
        return True
