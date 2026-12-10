"""
llm_service.py - the "writer": turns a match + a picture into a catalog-style answer.

This is the G (Generation) in RAG:
    R = Retrieval   -> image_processor found the matching catalog outfit
    A = Augmented   -> we paste that outfit's real names/prices/links INTO the prompt
    G = Generation  -> gemma3:4b writes the answer, grounded in those facts

Why not let gemma just guess the prices?  A language model that has never seen
your shop will invent plausible-looking prices.  Giving it the real list in the
prompt is what makes the answer TRUE.  (That is the whole point of RAG.)
"""

import logging

import ollama

import config

logger = logging.getLogger(__name__)


class FashionLLM:
    """Wraps gemma3:4b with two methods: a generic one and a fashion-specific one."""

    def __init__(self, client=None):
        self.client = client or ollama.Client(host=config.OLLAMA_HOST)

    def generate_response(self, image_b64, prompt):
        """Send ONE message (text + picture) to gemma3:4b and return its text answer.

        Never raises: on error it returns a readable "Error ..." string, so one bad
        request cannot crash the whole web app.
        """
        try:
            logger.info("Sending request to the LLM (prompt length %d)", len(prompt))
            response = self.client.chat(
                model=config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt, "images": [image_b64]}],
                options={"temperature": config.LLM_TEMPERATURE, "top_p": config.LLM_TOP_P,
                         "num_predict": config.LLM_MAX_TOKENS},
            )
            content = response["message"]["content"]
            logger.info("Received %d characters", len(content))
            return content
        except Exception as e:
            logger.error("Error generating response: %s", e)
            return f"Error generating response: {e}"

    def generate_fashion_response(self, user_image_b64, all_items, similarity_score,
                                  threshold=config.SIMILARITY_THRESHOLD):
        """Write the catalog-style analysis for the user's picture.

        user_image_b64:   the user's picture (base64)
        all_items:        list of item dicts of the matched outfit (Item Name, Price, Link)
        similarity_score: how close the match is (0..1)
        threshold:        score needed to call it an EXACT match

        Two prompts, one decision: a high score means "this is the catalog outfit",
        a low score means "we only found similar looks" - and we must not lie about it.
        """
        # 1) Turn the list of items into a bullet list the model can read.
        items_description = "\n".join(
            f"- {it['Item Name']} (${it['Price']:.2f}): {it['Link']}" for it in all_items
        )

        exact = similarity_score >= threshold
        header = "ITEM DETAILS:" if exact else "SIMILAR ITEMS:"

        # 2) Choose the prompt. Notice the 4 prompt-engineering ingredients:
        #    ROLE ("you are a catalog writer"), FACTS (the item list), STEPS (1-3),
        #    and FORMAT (a fixed section header we can check for afterwards).
        if exact:
            task = ("1. Describe the clothing in the picture objectively (colors, patterns, materials).\n"
                    "2. Name the overall style (business, casual, sporty ...).\n"
                    f"3. End with the section '{header}' listing the items below exactly as given.\n")
        else:
            task = ("1. Say clearly that the catalog has SIMILAR looks, not this exact outfit.\n"
                    "2. Describe the clothing in the picture objectively (colors, patterns, materials).\n"
                    f"3. End with the section '{header}' listing the items below exactly as given.\n")

        prompt = (
            "You are a copywriter for an online clothing retailer.\n"
            "Write a short, factual catalog analysis of the outfit in the picture.\n"
            "Use ONLY the item list below for names, prices and links. Never invent items or prices.\n\n"
            f"{header}\n{items_description}\n\n"
            f"Please:\n{task}\n"
            "Keep it under 200 words. Use a formal, clear tone."
        )

        # 3) Ask the model.
        response = self.generate_response(user_image_b64, prompt)

        # 4) SAFETY NETS - small models sometimes ramble, refuse, or forget the list.
        #    Production AI code never trusts the model blindly; it checks and repairs.
        if len(response) < 100 or response.startswith("Error generating response"):
            logger.info("Response too short / failed - using a basic fallback answer")
            response = ("# Fashion Analysis\n\nWe could not generate a detailed description right now, "
                        f"but here are the catalog details.\n\n{header}\n{items_description}")
        elif header not in response:
            logger.info("Model forgot the item section - appending it ourselves")
            response += f"\n\n{header}\n{items_description}"

        return response
