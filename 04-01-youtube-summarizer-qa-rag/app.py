"""
app.py - the WEB PAGE for the YouTube bot  (Lab 09)
====================================================
Run it:   uv run python app.py      then open  http://127.0.0.1:7860

This file contains NO AI logic. It only draws a page and calls `YouTubeBot`
from ytbot.py. Analogy: a restaurant's dining room (this file) vs. its kitchen
(ytbot.py). Waiters carry orders to the kitchen; they never cook.

HOW GRADIO WORKS IN ONE PARAGRAPH
---------------------------------
You declare components (Textbox, Button, Markdown...). Then you "wire" an event:
    button.click(function, inputs=[components to READ], outputs=[components to WRITE])
When the user clicks, Gradio reads the input components, calls your Python function
with those values, and puts the returned values into the output components.
"""

import gradio as gr

from ytbot import TranscriptError, YouTubeBot, check_ollama, format_time

# Each browser tab gets its OWN bot, kept in `gr.State`. If two people use the page
# at once, one person's video cannot leak into the other's session.


# --------------------------------------------------------------------------------------
# The "handler" functions: one per button. Each returns the new values for its outputs.
# Errors are caught and shown as text, because a student should never see a stack trace
# on a web page.
# --------------------------------------------------------------------------------------
def on_load(url: str, use_sample: bool, bot: YouTubeBot | None):
    """Button 1: download the transcript, chunk it, embed it, store it in FAISS."""
    problems = check_ollama()
    if problems:
        return bot, "Error: " + " ".join(problems)
    try:
        bot = YouTubeBot()  # fresh bot = forget the previous video
        return bot, bot.load(url=url, use_sample=use_sample)
    except (ValueError, TranscriptError) as err:  # bad URL / no subtitles / blocked
        return None, f"Error: {err}"


def on_summarize(bot: YouTubeBot | None):
    """Button 2: summary of the loaded video."""
    if bot is None:
        return "Error: load a video first (step 1)."
    return bot.summarize()


def on_ask(question: str, bot: YouTubeBot | None):
    """Button 3: answer a question, and show the evidence the answer came from."""
    if bot is None:
        return "Error: load a video first (step 1).", ""
    try:
        answer = bot.ask(question)
    except ValueError as err:  # empty question
        return f"Error: {err}", ""

    # Build the "Sources" list. Showing evidence lets the user VERIFY the answer.
    lines = []
    for source in answer.sources:
        stamp = format_time(source.start_seconds)
        link = bot.link_for(source)  # empty string for the sample transcript
        label = f"[{stamp}]({link})" if link else f"[{stamp}]"
        excerpt = source.text[:220] + ("..." if len(source.text) > 220 else "")
        lines.append(f"- **{label}** (distance {source.score:.2f}) - {excerpt}")
    return answer.text, "### Sources (closest chunks)\n" + "\n".join(lines)


# --------------------------------------------------------------------------------------
# The layout. Everything inside `with gr.Blocks()` is drawn top to bottom.
# --------------------------------------------------------------------------------------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="YouTube Summarizer + Q&A") as demo:
        gr.Markdown("# YouTube Summarizer + Q&A\n"
                    "Runs 100% on your laptop: Ollama (gemma3:4b + nomic-embed-text) + FAISS.")

        bot_state = gr.State(None)  # invisible storage: holds this tab's YouTubeBot

        with gr.Row():
            url = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=...",
                             scale=4)
            use_sample = gr.Checkbox(label="Use the sample transcript (offline)", value=False)
        load_btn = gr.Button("1. Load video", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)

        summarize_btn = gr.Button("2. Summarize")
        summary = gr.Markdown()

        question = gr.Textbox(label="3. Ask a question about the video",
                              placeholder="e.g. Why is chunk overlap useful?")
        ask_btn = gr.Button("Ask")
        answer = gr.Markdown()
        sources = gr.Markdown()

        # Wiring: "when THIS happens, call THAT function with THESE inputs, show in THESE outputs"
        load_btn.click(on_load, [url, use_sample, bot_state], [bot_state, status])
        summarize_btn.click(on_summarize, [bot_state], [summary])
        ask_btn.click(on_ask, [question, bot_state], [answer, sources])
        question.submit(on_ask, [question, bot_state], [answer, sources])  # Enter key
    return demo


if __name__ == "__main__":
    for problem in check_ollama():  # warn early, in the terminal
        print("WARNING:", problem)
    build_ui().launch()
