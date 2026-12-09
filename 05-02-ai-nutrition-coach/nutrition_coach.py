"""nutrition_coach.py - THE BRAIN of the AI Nutrition Coach.  (Read this file slowly.)

What it does, in one sentence:
    photo of a meal  ->  list of foods + grams  ->  calories from a nutrition table  ->  coaching advice

The pipeline has FOUR stages. Each stage is one small function below:

    photo bytes
      |  Stage 1  prepare_image()       shrink + convert the photo (Pillow)
      |  Stage 2  detect_foods()        gemma3:4b LOOKS at the photo and answers in JSON
      |  Stage 3  build_report()        for every food, find the closest row in the nutrition
      |                                 table (nomic-embed-text + ChromaDB) and do the maths
      |  Stage 4  coach_advice()        gemma3:4b writes short, personal advice
      v
    a plain dictionary (the "report") that the web page just displays

WHY NOT LET THE MODEL DO EVERYTHING (like the original IBM lab did)?
    A vision model is good at "what is this?" but only so-so at "how many calories exactly?".
    So we split the job. The model is the EYES (it recognises food and guesses grams).
    The nutrition table is the BRAIN's reference book (it knows calories per 100 g).
    Analogy: a waiter who recognises every dish, but looks up the calories in the
    restaurant's printed menu instead of guessing them from memory.

Run it from the terminal (no web page needed):
    uv run python nutrition_coach.py data/photos/my_lunch.jpg weight_loss
"""

from __future__ import annotations  # lets us write type hints like  list[str]  freely

import base64
import csv
import io
import sys
from pathlib import Path
from typing import Callable

import chromadb
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ValidationError

# ==========================================================================
# SETTINGS - change these to experiment
# ==========================================================================

# The two local models. Both run inside YOUR Ollama - no API key, no cloud.
#   gemma3:4b         = a model that can READ TEXT *and* LOOK AT IMAGES (multimodal)
#   nomic-embed-text  = a model that turns a piece of text into 768 numbers ("embedding")
# One-time setup:  ollama pull gemma3:4b   &&   ollama pull nomic-embed-text
VISION_MODEL = "gemma3:4b"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434"  # Ollama's default address

# Our nutrition "reference book": one row per food, calories etc. per 100 g.
NUTRITION_CSV = Path(__file__).parent / "data" / "nutrition_db.csv"
COLLECTION_NAME = "nutrition_table"

# How far apart may a food name and a table row be and still count as "the same food"?
#   Chroma returns a cosine DISTANCE:  0.0 = identical meaning,  larger = less similar.
#   Above this limit we do NOT trust the table and fall back to the model's own guess.
#   If good matches get rejected, raise it; if wrong matches slip through, lower it.
MAX_DISTANCE = 0.50

# Photos are shrunk so that the longest side is at most this many pixels.
# Smaller picture = much faster answer from a small local model, with almost no loss
# of accuracy for recognising food.
MAX_IMAGE_SIDE = 1024

# nomic-embed-text was trained with a short "label" in front of each text. Using the right
# label gives better matches (the model's authors recommend it). Think of it as telling the
# model whether the text is a BOOK ON THE SHELF or a QUESTION ASKED AT THE DESK.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# The goals offered on the web page -> the sentence we give the coach.
GOALS = {
    "balanced": "eat a balanced, healthy diet",
    "weight_loss": "lose weight (a calorie deficit)",
    "muscle_gain": "build muscle (enough protein and calories)",
}

# A type alias: "an embedding function takes a list of texts and returns a list of vectors".
# We pass this around so the TESTS can plug in a fake one (no Ollama needed).
EmbedFn = Callable[[list[str]], list[list[float]]]


# ==========================================================================
# SHAPES OF DATA  (pydantic models)
# ==========================================================================
# A pydantic model is a "form with labelled boxes". We hand the form to Ollama and say:
# "answer ONLY in this shape". Ollama then forces the model to produce valid JSON.
# Without this, small models love to add chatty sentences around the JSON and break parsers.
class DetectedFood(BaseModel):
    name: str  # e.g. "french fries"
    portion_grams: float  # the model's guess of the portion weight, e.g. 120
    estimated_calories: float  # the model's OWN guess for that portion (our fallback)


class MealDetection(BaseModel):
    foods: list[DetectedFood]  # one entry per distinct food on the plate


class CoachError(Exception):
    """Our own error type for 'something a human can fix' (Ollama off, bad image...).
    The web page shows its message instead of a scary traceback."""


# ==========================================================================
# STEP 0: is Ollama ready?  (friendly error instead of a scary traceback)
# ==========================================================================
def get_client():
    """Create the object that talks to Ollama. (Imported here so tests don't need it.)"""
    import ollama

    return ollama.Client(host=OLLAMA_URL)


def missing_models(client=None) -> list[str]:
    """Return the models we need that Ollama does NOT have yet (empty list = all good).

    Raises CoachError if the Ollama server itself is not running.
    """
    client = client or get_client()
    try:
        # `ollama list` shows names like "gemma3:4b" or "nomic-embed-text:latest"
        installed = [m.model for m in client.list().models]
    except Exception as err:  # connection refused, etc.
        raise CoachError(
            "Cannot reach Ollama. Open the Ollama app (or run `ollama serve`) and try again."
        ) from err

    def have(wanted: str) -> bool:
        # No tag requested (e.g. "nomic-embed-text") -> accept any tag of that model.
        base = wanted.split(":")[0]
        return any(n == wanted or (":" not in wanted and n.split(":")[0] == base) for n in installed)

    return [m for m in (VISION_MODEL, EMBED_MODEL) if not have(m)]


def require_models(client=None) -> None:
    """Stop with a clear message if a model has not been pulled yet."""
    missing = missing_models(client)
    if missing:
        pulls = "  ".join(f"ollama pull {m}" for m in missing)
        raise CoachError(f"Missing Ollama model(s): {', '.join(missing)}.  Run:  {pulls}")


# ==========================================================================
# STAGE 1: PREPARE THE IMAGE  (bytes in -> clean JPEG bytes out)
# ==========================================================================
def prepare_image(raw: bytes) -> bytes:
    """Open the uploaded file, shrink it, and re-save it as a plain JPEG.

    Why bother?  Users upload anything: giant 12-megapixel phone photos, PNGs with
    transparency, even a PDF renamed to .jpg. Normalising first means the model always
    receives the same predictable, reasonably small input.
    Analogy: a kitchen that washes and chops vegetables before cooking.
    """
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()  # force Pillow to really decode it now (catches broken files early)
    except (UnidentifiedImageError, OSError) as err:
        raise CoachError("That file is not a readable image. Please upload a JPG or PNG photo.") from err

    image = image.convert("RGB")  # JPEG has no transparency; also fixes palette / CMYK images
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))  # shrinks IN PLACE, keeps aspect ratio

    buffer = io.BytesIO()  # an in-memory "file" so we never touch the disk
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def encode_image(jpeg_bytes: bytes) -> str:
    """Turn image bytes into a base64 TEXT string.

    JSON and HTTP carry text, not raw bytes. Base64 is the standard trick for smuggling
    binary data through a text channel (3 bytes -> 4 safe letters).
    Analogy: writing a photograph out as a very long telegram.
    """
    return base64.b64encode(jpeg_bytes).decode("utf-8")


# ==========================================================================
# STAGE 2: LOOK AT THE PHOTO  (image -> list of foods, as JSON)
# ==========================================================================
DETECT_PROMPT = """You are an expert nutritionist looking at a photo of a meal.
List every distinct food or drink you can see. For each one give:
- name: a short, common food name in English (for example "french fries", "grilled salmon")
- portion_grams: your best estimate of the portion weight in grams (drinks: 1 ml = 1 g)
- estimated_calories: your best estimate of the calories in that portion

Do not group different foods together. If the photo does not show food, return an empty list."""


def detect_foods(image_b64: str, client=None) -> MealDetection:
    """Ask gemma3:4b what is on the plate. Returns a MealDetection (validated, typed)."""
    client = client or get_client()

    response = client.chat(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": DETECT_PROMPT,
                "images": [image_b64],  # <- THIS is how you show a picture to the model
            }
        ],
        # `format` = "answer ONLY in this JSON shape" (Ollama's structured outputs feature)
        format=MealDetection.model_json_schema(),
        # temperature 0 = no creativity: the same photo should give (nearly) the same answer
        options={"temperature": 0},
    )

    raw_json = response.message.content
    try:
        return MealDetection.model_validate_json(raw_json)  # parse + check types in one go
    except ValidationError as err:
        # Even with a schema, a 4B model can occasionally return something odd. Say so kindly.
        raise CoachError("The model's answer was not in the expected format. Please try again.") from err


# ==========================================================================
# STAGE 3a: THE NUTRITION TABLE AS A VECTOR DATABASE
# ==========================================================================
def make_embed_fn(client=None) -> EmbedFn:
    """Return a function that turns texts into vectors using nomic-embed-text in Ollama.

    An EMBEDDING is a list of numbers (here 768) that captures MEANING. Texts with similar
    meaning get vectors pointing in similar directions - so "fries" lands next to
    "french fries" even though the spelling differs.
    Analogy: GPS coordinates for ideas. "fries" and "french fries" are neighbours in the
    city of meaning, while "fries" and "bank loan" live in different suburbs.
    """
    client = client or get_client()

    def embed(texts: list[str]) -> list[list[float]]:
        return client.embed(model=EMBED_MODEL, input=texts).embeddings  # one vector per text

    return embed


def load_nutrition_rows(csv_path: Path = NUTRITION_CSV) -> list[dict]:
    """Read the nutrition CSV into a list of dictionaries (numbers converted from text)."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):  # DictReader uses the first line as the keys
            for key in ("kcal_per_100g", "protein_g", "carbs_g", "fat_g", "fiber_g", "typical_serving_g"):
                row[key] = float(row[key])  # CSV gives text; we need numbers for maths
            rows.append(row)
    return rows


def build_nutrition_collection(embed_fn: EmbedFn, chroma_client=None, csv_path: Path = NUTRITION_CSV):
    """Embed every table row and store it in a Chroma collection. Returns the collection.

    Chroma is a database whose special power is "find the stored items closest in MEANING
    to this query". We keep it in memory (it is only ~60 rows, so rebuilding takes seconds).
    """
    rows = load_nutrition_rows(csv_path)

    chroma_client = chroma_client or chromadb.EphemeralClient()  # in-memory database
    try:  # EphemeralClient shares state inside one process, so start from a clean slate
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},  # "closeness" = angle between vectors
    )

    # What do we embed? The name PLUS the description, so "crispy potato chips side" can
    # also match the row "french fries". More descriptive text = better matching.
    documents = [f"{row['name']}: {row['description']}" for row in rows]

    collection.add(
        ids=[str(i) for i in range(len(rows))],  # Chroma wants string ids
        embeddings=embed_fn([DOC_PREFIX + doc for doc in documents]),  # we embed ourselves...
        documents=documents,
        metadatas=rows,  # ...and keep the full row (calories, protein...) as "sticky notes"
    )
    return collection


def lookup_food(food_name: str, collection, embed_fn: EmbedFn):
    """Find the nutrition-table row closest in meaning to `food_name`.

    Returns (row_dict, distance), or (None, distance) when even the best match is too far
    away (see MAX_DISTANCE) - which means "this food is not in our table".
    """
    query_vector = embed_fn([QUERY_PREFIX + food_name])
    result = collection.query(query_embeddings=query_vector, n_results=1)

    best_row = result["metadatas"][0][0]  # [0] = first (only) query, [0] = best hit
    distance = result["distances"][0][0]
    return (best_row if distance <= MAX_DISTANCE else None), distance


# ==========================================================================
# STAGE 3b: THE MATHS  (detected foods + table -> calories and macros)
# ==========================================================================
def build_report(detection: MealDetection, collection, embed_fn: EmbedFn) -> dict:
    """Combine what the model SAW with what the table KNOWS. Returns a plain dictionary.

    For each food:
      * table row found  -> calories = kcal_per_100g * grams / 100         (source: "database")
      * no row found     -> use the model's own calorie guess               (source: "ai_guess")
    Then add everything up.
    """
    items = []
    for food in detection.foods:
        row, distance = lookup_food(food.name, collection, embed_fn)
        grams = max(food.portion_grams, 0.0)  # a model might say -5; never trust blindly

        if row is not None:
            factor = grams / 100  # table values are "per 100 g", so scale them to this portion
            item = {
                "seen_as": food.name,  # what the model called it
                "matched_to": row["name"],  # which table row we used
                "grams": round(grams),
                "calories": round(row["kcal_per_100g"] * factor),
                "protein_g": round(row["protein_g"] * factor, 1),
                "carbs_g": round(row["carbs_g"] * factor, 1),
                "fat_g": round(row["fat_g"] * factor, 1),
                "fiber_g": round(row["fiber_g"] * factor, 1),
                "source": "database",
            }
        else:
            # Not in our table: keep the model's guess, but flag it so the user knows it is
            # less reliable, and we have no macros (None means "unknown", not zero!).
            item = {
                "seen_as": food.name,
                "matched_to": None,
                "grams": round(grams),
                "calories": round(max(food.estimated_calories, 0.0)),
                "protein_g": None,
                "carbs_g": None,
                "fat_g": None,
                "fiber_g": None,
                "source": "ai_guess",
            }
        item["distance"] = round(distance, 3)  # handy for learning: how close was the match?
        items.append(item)

    def total(key: str) -> float:
        # Sum only the items that HAVE a value (None = unknown, skip it).
        return round(sum(i[key] for i in items if i[key] is not None), 1)

    return {
        "items": items,
        "totals": {
            "calories": round(sum(i["calories"] for i in items)),
            "protein_g": total("protein_g"),
            "carbs_g": total("carbs_g"),
            "fat_g": total("fat_g"),
            "fiber_g": total("fiber_g"),
        },
        "guessed_count": sum(1 for i in items if i["source"] == "ai_guess"),
    }


# ==========================================================================
# STAGE 4: COACHING ADVICE  (numbers in -> friendly text out)
# ==========================================================================
def build_advice_prompt(report: dict, goal: str, question: str) -> str:
    """Write the prompt for the coach. A separate function so tests can inspect it."""
    t = report["totals"]
    meal_lines = "\n".join(f"- {i['seen_as']}: {i['grams']} g, {i['calories']} kcal" for i in report["items"])
    goal_text = GOALS.get(goal, GOALS["balanced"])  # unknown goal -> balanced

    return f"""You are a friendly, practical nutrition coach.
The user's goal: {goal_text}.
The user also asked: "{question}"

Their meal:
{meal_lines}

Totals: {t['calories']} kcal, protein {t['protein_g']} g, carbs {t['carbs_g']} g, fat {t['fat_g']} g, fiber {t['fiber_g']} g.

Reply in plain text (no markdown symbols), at most 5 short lines:
1. One sentence on how this meal fits their goal.
2. Two or three specific, easy tweaks (a swap, a side, a portion change).
Do not give medical advice. Do not invent numbers that are not above."""


def coach_advice(report: dict, goal: str, question: str, client=None) -> str:
    """Ask gemma3:4b (text only this time - no image) for personalised advice."""
    if not report["items"]:
        return "I could not see any food in this photo. Try a clearer, closer picture of your meal."

    client = client or get_client()
    response = client.chat(
        model=VISION_MODEL,  # the same model also does plain text chat
        messages=[{"role": "user", "content": build_advice_prompt(report, goal, question)}],
        options={"temperature": 0.4},  # a little warmth: advice may sound natural
    )
    return response.message.content.strip()


# ==========================================================================
# THE WHOLE PIPELINE IN ONE CALL
# ==========================================================================
def analyze_meal(
    raw_image: bytes,
    goal: str = "balanced",
    question: str = "How many calories are in this food?",
    collection=None,
    embed_fn: EmbedFn | None = None,
    client=None,
) -> dict:
    """Run Stage 1 -> 4 and return the final report (plus the cleaned JPEG for preview).

    `collection`, `embed_fn` and `client` are optional so that TESTS can pass fakes.
    When you run the lab normally, pass nothing and the real models are used.
    """
    client = client or get_client()
    embed_fn = embed_fn or make_embed_fn(client)
    if collection is None:
        collection = build_nutrition_collection(embed_fn)

    jpeg = prepare_image(raw_image)  # Stage 1
    detection = detect_foods(encode_image(jpeg), client)  # Stage 2
    report = build_report(detection, collection, embed_fn)  # Stage 3
    report["advice"] = coach_advice(report, goal, question, client)  # Stage 4
    report["image_jpeg"] = jpeg  # so the web page can show the photo that was analysed
    return report


# ==========================================================================
# COMMAND-LINE MODE:  uv run python nutrition_coach.py <photo> [goal]
# ==========================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: uv run python nutrition_coach.py <photo.jpg> [balanced|weight_loss|muscle_gain]")

    try:
        require_models()
        print("Building the nutrition table (embedding ~60 foods)...")
        result = analyze_meal(Path(sys.argv[1]).read_bytes(), goal=sys.argv[2] if len(sys.argv) > 2 else "balanced")
    except (CoachError, FileNotFoundError) as err:
        raise SystemExit(f"Problem: {err}") from err

    print("\n=== What I see ===")
    for item in result["items"]:
        where = f"table: {item['matched_to']}" if item["source"] == "database" else "AI guess (not in table)"
        print(f"  {item['seen_as']:<22} {item['grams']:>4} g  {item['calories']:>4} kcal   [{where}]")
    totals = result["totals"]
    print(f"\nTOTAL: {totals['calories']} kcal | protein {totals['protein_g']} g | "
          f"carbs {totals['carbs_g']} g | fat {totals['fat_g']} g")
    print("\n=== Coach says ===\n" + result["advice"])
    print("\n(Estimates only - not medical advice.)")
