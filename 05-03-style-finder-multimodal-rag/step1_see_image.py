"""
Step 1 - Can the computer SEE?  Send one picture to gemma3:4b and read its description.

    uv run python step1_see_image.py
    uv run python step1_see_image.py examples/test-3.png      (try your own picture too)

What to notice:
  * The picture travels as base64 text inside the chat message ("images": [...]).
  * The model answers with plain TEXT.  That text is what we will turn into a vector later.
  * Run it twice: the wording changes a little each time. This is why we later compare
    descriptions by MEANING (vectors) and never by exact words.
"""

import sys

import config
from image_processor import ImageProcessor

image_path = sys.argv[1] if len(sys.argv) > 1 else config.EXAMPLES_DIR / "test-1.png"

processor = ImageProcessor()
print(f"Sending {image_path} to {config.LLM_MODEL} ... (first call loads the model, ~30 s)\n")

b64 = processor.image_to_base64(image_path)
print(f"The picture as base64 text is {len(b64):,} characters long. First 60: {b64[:60]}...\n")

print("gemma3:4b says:\n")
print(processor.describe_image(b64))
