"""
app.py - the Style Finder web app (Gradio) and the workflow that ties everything together.

Read the method `StyleFinderApp.process_image` top to bottom: it IS the whole RAG pipeline.

    picture -> caption -> vector -> nearest outfit -> its items -> LLM writes answer

Run it (after `uv run python build_index.py`):
    uv run python app.py        then open http://127.0.0.1:7860
"""

import logging
import os
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

import config
from catalog_store import get_collection, load_catalog
from helpers import format_alternatives_response, get_all_items_for_image, process_response
from image_processor import ImageProcessor
from llm_service import FashionLLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class StyleFinderApp:
    """Owns the four parts of the pipeline and runs them in order."""

    def __init__(self, catalog, collection, processor=None, llm=None):
        # Dependency injection: the parts are handed IN rather than created in here.
        # Production code passes real ones (defaults); tests pass fakes.
        self.catalog = catalog
        self.collection = collection
        self.processor = processor or ImageProcessor()
        self.llm = llm or FashionLLM()

    def process_image(self, image):
        """Run the full pipeline for one picture and return a Markdown answer.

        image: a PIL image (what Gradio gives us), or a path to a file.
        Every failure returns a friendly message - the UI never shows a stack trace.
        """
        if image is None:
            return "Please upload (or pick) an image first."
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        # Our processor reads from a file or URL, so save the upload to a temp file.
        fd, temp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            image.convert("RGB").save(temp_path)

            # Step 1 - ENCODE: picture -> base64 + caption + vector
            encoded = self.processor.encode_image(temp_path)
            if encoded["vector"] is None:
                return "Error: could not process the image. Is Ollama running? Try another image."
            logger.info("Caption of the user's picture: %s", encoded["caption"])

            # Step 2 - RETRIEVE: the k closest catalog outfits (best first)
            matches = self.processor.find_closest_matches(encoded["vector"], self.collection)
            if not matches:
                return "Error: no match found. Did you run build_index.py?"
            best_meta, score = matches[0]
            logger.info("Closest match: %s (similarity %.2f)", best_meta["outfit"], score)

            # Step 3 - LOOK UP the structured data (names, prices, links) of the best match
            items = get_all_items_for_image(best_meta["image"], self.catalog)
            if not items:
                return "Error: no catalog items found for the matched outfit."

            # Step 4 - GENERATE: the LLM writes the answer, grounded in those items
            answer = self.llm.generate_fashion_response(
                user_image_b64=encoded["base64"], all_items=items, similarity_score=score,
                threshold=config.SIMILARITY_THRESHOLD)
        finally:
            try:
                os.unlink(temp_path)  # always clean up the temp file, even after an error
            except OSError:
                pass

        # Step 5 - add the runner-up outfits as "more looks", then tidy the Markdown
        alternatives = [(m["outfit"], get_all_items_for_image(m["image"], self.catalog))
                        for m, _ in matches[1:]]
        answer = format_alternatives_response(answer, alternatives, score, config.SIMILARITY_THRESHOLD)
        header = f"**Best catalog match:** {best_meta['outfit']} (similarity {score:.2f})\n\n"
        return header + process_response(answer)


def create_gradio_interface(app):
    """Build the web page. Gradio turns this Python into HTML for us."""
    example_files = [str(p) for p in sorted(config.EXAMPLES_DIR.glob("test-*.png"))]

    with gr.Blocks(title="Style Finder") as demo:
        gr.Markdown(
            "# Style Finder\n"
            "Upload an outfit photo. We find the closest outfit in our catalog and "
            "describe it, with prices and links.\n\n"
            "*Pipeline: gemma3:4b (looks) -> nomic-embed-text (meaning) -> ChromaDB (search) -> gemma3:4b (writes)*")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload a fashion image")
                gr.Examples(examples=example_files, inputs=image_input, label="Or click an example")
                submit_btn = gr.Button("Analyze Style", variant="primary")
                status = gr.Markdown("Ready.")
            with gr.Column(scale=2):
                output = gr.Markdown("Results appear here.")

        def analyze(image):
            # A generator: each `yield` updates the page. First "working...", then the result.
            yield "Analyzing... the first run can take 30-60 s while Ollama loads the model.", ""
            yield "Analysis complete.", app.process_image(image)

        submit_btn.click(fn=analyze, inputs=image_input, outputs=[status, output])

        gr.Markdown("### How it works\n"
                    "1. **Caption**: a vision LLM writes a description of the picture.\n"
                    "2. **Embed**: the description becomes a vector (numbers that capture meaning).\n"
                    "3. **Search**: ChromaDB finds the nearest catalog outfit by cosine similarity.\n"
                    "4. **Generate**: the LLM writes the answer using the *real* items and prices.")
    return demo


if __name__ == "__main__":
    collection = get_collection()
    if collection.count() == 0:
        raise SystemExit("The index is empty. Run first:  uv run python build_index.py")
    style_finder = StyleFinderApp(load_catalog(), collection)
    create_gradio_interface(style_finder).launch(server_name="127.0.0.1", server_port=7860)
