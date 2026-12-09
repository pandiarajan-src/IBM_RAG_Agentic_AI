"""
STEP 2 (EXERCISE) - Finish the speech-to-text web app.

There are 2 blanks marked  TODO.  Use what you learned in step1_simple_speech2text.py.
Hints are in the comments. When done, run from the lab folder:

    uv run python starter/step2_speech2text_app.py

Stuck? The finished version is  step2_speech2text_app.py  (one folder up).
"""
import gradio as gr
from transformers import pipeline


def transcript_audio(audio_file: str) -> str:
    # TODO 1: create the speech recognition pipeline.
    #   HINT: pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", chunk_length_s=30)
    pipe = None  # <---- replace None

    # TODO 2: run the pipeline on `audio_file` and return ONLY the text.
    #   HINT: the pipeline returns a dictionary like {"text": "hello world"}.
    #         Use  pipe(audio_file, batch_size=8)["text"]
    result = ""  # <---- replace ""
    return result


# ---- Everything below is already finished. Read it, it is the same as Step 0. ----
audio_input = gr.Audio(sources=["upload"], type="filepath")
output_text = gr.Textbox()

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="Audio Transcription App",
    description="Upload the audio file",
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860)
