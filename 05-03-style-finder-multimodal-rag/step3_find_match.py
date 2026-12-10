"""
Step 3 - Search the catalog and TUNE the threshold.

Run build_index.py first, then:
    uv run python step3_find_match.py

For each example picture we print the top-3 catalog outfits and their similarity scores.

  test-1 and test-2 are catalog outfits photographed differently -> should score HIGH.
  test-3 is an outfit that is NOT in the catalog                  -> should score LOWER.

Look at the gap between the two groups. config.SIMILARITY_THRESHOLD should sit in
that gap. If everything scores 0.9+, raise the threshold; if "exact" matches score
below 0.8, lower it. Tuning a threshold from real numbers is a core AI-engineering skill.
"""

import config
from catalog_store import get_collection
from image_processor import ImageProcessor

collection = get_collection()
if collection.count() == 0:
    raise SystemExit("Index is empty - run:  uv run python build_index.py")

processor = ImageProcessor()
for path in sorted(config.EXAMPLES_DIR.glob("test-*.png")):
    encoded = processor.encode_image(path)
    print(f"\n=== {path.name} ===\ncaption: {encoded['caption']}")
    for rank, (meta, score) in enumerate(processor.find_closest_matches(encoded["vector"], collection), start=1):
        verdict = "EXACT" if score >= config.SIMILARITY_THRESHOLD else "similar"
        print(f"  {rank}. {score:.3f}  {meta['outfit']:<40} -> {verdict}")
