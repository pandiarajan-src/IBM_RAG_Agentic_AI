"""
STEP 2 (SOLUTION) - Speech-to-text web app = Step 1 + Step 0 combined.

Try the exercise first:  starter/step2_speech2text_app.py  (it has TODO blanks).
Come back here to compare with the finished version.

CONCEPT / ANALOGY
  Step 1 was the stenographer. Step 0 was the shop window. Here we put the
  stenographer *behind* the window: the user uploads a recording through the
  page and the transcript appears in a text box.

RUN
  uv run python step2_speech2text_app.py   ->  http://127.0.0.1:7860
"""
import gradio as gr
from transformers import pipeline

# Load the model ONCE, when the program starts, and reuse it for every upload.
# (Loading takes seconds; doing it inside the function would make every click slow.)
# Analogy: hire the stenographer in the morning, not again for every recording.
PIPE = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,
)


def transcript_audio(audio_file: str) -> str:
    """Gradio gives us the *path* of the uploaded file; we return the text."""
    if audio_file is None:                       # the user pressed Submit with no file
        return "Please upload an audio file first."
    result = PIPE(audio_file, batch_size=8)      # run Whisper
    return result["text"].strip()                # keep only the words


# Input widget: an upload box. type="filepath" -> our function receives a path string.
audio_input = gr.Audio(sources=["upload"], type="filepath", label="Meeting recording")
# Output widget: a plain text box.
output_text = gr.Textbox(label="Transcript", lines=10)

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="Audio Transcription App",
    description="Upload an audio file (WAV or MP3) and press Submit.",
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860)
