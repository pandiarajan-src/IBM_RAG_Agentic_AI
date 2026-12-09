"""
app.py - the final Gradio web page (the last box of the diagram: "Gradio Interface").

It contains NO AI logic: it only draws the page and calls
meeting_assistant.process_meeting(). That separation is deliberate -
you can swap the page (CLI, React, Slack bot) without touching the brain.

RUN
  uv run python app.py     ->  open http://127.0.0.1:7860
  (Keep the terminal open: the page only works while this program is running.
   Stop it with Ctrl+C. We use port 7860 because macOS already uses port 5000
   for AirPlay Receiver, which the original cloud lab used.)
"""
import gradio as gr

from meeting_assistant import LLM_MODEL, LLM_PARAMS, process_meeting

LANGUAGES = ["None", "Spanish", "French", "German", "Hindi", "Tamil"]


def handle_click(audio_path: str | None, language: str, model: str, temperature: float):
    """Runs when the user presses the button. Must return one value per output box."""
    if audio_path is None:
        raise gr.Error("Please upload or record a meeting first.")
    try:
        r = process_meeting(
            audio_path,
            translate_to=None if language == "None" else language,
            model=(model or "").strip() or None,
            temperature=temperature,
        )
    except ValueError as err:                       # e.g. silent recording
        raise gr.Error(str(err))
    except Exception as err:                        # Ollama not running, ffmpeg missing ...
        raise gr.Error(
            f"Something failed: {err}\n"
            "Check: 1) `ollama serve` is running  2) `ollama pull gemma3:4b` was done  "
            "3) `brew install ffmpeg` was done.  Then press the button again."
        )
    return (r["minutes"], r["file"], r["raw"], r["cleaned"], r["changed_words"], r["translation"])


def build_ui() -> gr.Blocks:
    """Blocks = a free-form layout (Interface is a fixed template; Blocks is Lego)."""
    with gr.Blocks(title="AI Meeting Assistant") as ui:
        gr.Markdown(
            "# AI Meeting Assistant\n"
            "Upload an audio file of a meeting. This tool transcribes the audio, fixes terminology, "
            "and generates meeting minutes along with a list of tasks."
        )

        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload your audio file")
                with gr.Accordion("Experiment (optional)", open=False):
                    model = gr.Textbox(value=LLM_MODEL, label="Ollama model (exercise: try llama3.2)")
                    temperature = gr.Slider(0.0, 1.5, value=LLM_PARAMS["temperature"], step=0.1,
                                            label="Temperature (0 = steady, higher = more creative)")
                    language = gr.Dropdown(LANGUAGES, value="None", label="Translate the minutes to")
                button = gr.Button("Create meeting minutes", variant="primary")
            with gr.Column():
                minutes = gr.Textbox(label="Meeting Minutes and Tasks", lines=18)
                download = gr.File(label="Download the Generated Meeting Minutes and Tasks")

        with gr.Accordion("Behind the scenes", open=False):
            raw = gr.Textbox(label="1. Raw transcript (Whisper output)", lines=6)
            cleaned = gr.Textbox(label="2. Cleaned transcript (clean-up assistant)", lines=8)
            changed = gr.Textbox(label="Words the clean-up assistant changed", lines=4)
            translation = gr.Textbox(label="Translation", lines=8)

        # Wire the button: when clicked, call handle_click(audio, language, model, temperature)
        # and spread the 6 returned values over these 6 boxes (same order!).
        button.click(
            fn=handle_click,
            inputs=[audio, language, model, temperature],
            outputs=[minutes, download, raw, cleaned, changed, translation],
        )
    return ui


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7860)
