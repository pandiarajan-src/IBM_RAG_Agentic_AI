"""
helpers.py - small utility functions that glue the bigger modules together.

They look simple, but each one removes a messy detail from app.py so that the
main workflow reads like a story.
"""

import logging
import re

logger = logging.getLogger(__name__)


def get_all_items_for_image(image_file, catalog):
    """Return every catalog item (jeans, shoes, bag ...) that belongs to ONE outfit picture.

    image_file: e.g. "outfit-03.png"
    catalog:    list of item dicts (from catalog_store.load_catalog)
    """
    related = [row for row in catalog if row["Image"] == image_file]
    logger.info("Found %d items for image %s", len(related), image_file)
    return related


def format_alternatives_response(response, alternatives, similarity_score, threshold=0.8,
                                 max_items=10):
    """Append a "More looks you may like" section built from the runner-up outfits.

    response:     the model's text so far
    alternatives: list of (outfit_name, [item dicts]) for the 2nd and 3rd best matches
    This is how the app offers "the same vibe at other price points".
    """
    # If the model refused or wrote nothing useful, replace it with a neutral header.
    refusal_phrases = ("I'm not able to provide", "I cannot", "I apologize, but", "I don't feel comfortable")
    if not response or any(p in response for p in refusal_phrases):
        response = "## Fashion Analysis Results\n\nHere are the items detected in your image:"

    intro = ("Here are other looks from our catalog:" if similarity_score >= threshold
             else "Here are more visually similar looks:")
    text = response + f"\n\n## More looks you may like\n\n{intro}\n"

    added = 0  # cap the total so the answer stays short
    for outfit_name, items in alternatives:
        text += f"\n### {outfit_name}\n"
        if not items:
            text += "- No items found.\n"
        for it in items:
            if added >= max_items:
                break
            text += f"- {it['Item Name']} for ${it['Price']:.2f} ([Buy it here]({it['Link']}))\n"
            added += 1
    return text


def process_response(response):
    """Clean up the model's text so Gradio shows it nicely (Markdown).

    1. Empty answer         -> friendly message.
    2. Model refused        -> keep only the item list (that part came from OUR data, so it is safe).
    3. Normal answer        -> turn "ITEM DETAILS:" into a heading, make bullets consistent,
                               make sure it starts with a title.
    """
    if not response:
        return "# Fashion Analysis\n\nNo detailed analysis was generated. Please try another image."

    refusal_phrases = ["I'm not able to provide", "I cannot provide", "I apologize, but I cannot",
                       "I don't feel comfortable", "violated our content policy"]
    if any(p in response for p in refusal_phrases):
        logger.warning("Model refused - extracting the item list only")
        for marker, title in (("ITEM DETAILS:", "## Item Details"), ("SIMILAR ITEMS:", "## Similar Items")):
            if marker in response:
                items = title + "\n\n" + response.split(marker)[1].strip()
                items = re.sub(r"^\* ", "- ", items, flags=re.MULTILINE)
                return "# Fashion Analysis\n\nHere are the items detected in your image:\n\n" + items
        return response  # no list to rescue: return as is

    processed = response.replace("ITEM DETAILS:", "## Item Details").replace("SIMILAR ITEMS:", "## Similar Items")
    if not processed.startswith("#"):
        processed = "# Fashion Analysis\n\n" + processed
    # LLMs mix "* item" and "- item"; make them all "- item"
    return re.sub(r"^\* ", "- ", processed, flags=re.MULTILINE)
