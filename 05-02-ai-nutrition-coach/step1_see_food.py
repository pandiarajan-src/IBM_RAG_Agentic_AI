"""step1_see_food.py - STEP 1: show ONE photo to gemma3:4b and print what it says.

Goal: understand the smallest possible "vision" program. No web page, no database.
You will see three ideas:
    1. a photo must be turned into TEXT (base64) before it travels to the model
    2. the photo goes in the `images=[...]` field of a chat message
    3. the model answers in free text (messy!) - which is why Step 3 forces JSON instead

Run:   uv run python step1_see_food.py data/photos/my_lunch.jpg
"""

import base64
import sys
from pathlib import Path

import ollama

# --- 1. Which photo? --------------------------------------------------------
# sys.argv is the list of words typed after "python step1_see_food.py".
# sys.argv[0] is the script name, sys.argv[1] is the first extra word (the photo path).
if len(sys.argv) < 2:
    raise SystemExit("Usage: uv run python step1_see_food.py <photo.jpg>\n"
                     "Tip: take a photo of your lunch, drop it into data/photos/")
photo_path = Path(sys.argv[1])

# --- 2. Photo -> text (base64) ---------------------------------------------
# read_bytes() gives the raw bytes of the file. b64encode turns them into safe letters,
# and .decode() turns the result into a normal Python string.
image_b64 = base64.b64encode(photo_path.read_bytes()).decode("utf-8")
print(f"Loaded {photo_path.name}: {len(image_b64):,} characters of base64 text")

# --- 3. Ask the model -------------------------------------------------------
# ollama.chat talks to the Ollama server on your Mac (http://localhost:11434).
print("Asking gemma3:4b (the first call also loads the model into memory - be patient)...\n")
response = ollama.chat(
    model="gemma3:4b",
    messages=[
        {
            "role": "user",  # who is speaking: you
            "content": "List every food in this photo with an estimated portion size and calories.",
            "images": [image_b64],  # <- the photo rides along with the question
        }
    ],
)

# The answer lives at response.message.content
print(response.message.content)

# --- Things to try ----------------------------------------------------------
# * Run it twice on the same photo. Are the answers identical? (Models are a little random.)
# * Add  options={"temperature": 0}  to the chat() call. What changes?
# * Upload a photo with no food. Does the model admit it, or invent a meal?
