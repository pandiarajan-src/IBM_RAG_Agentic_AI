"""
speech_analyzer.py (EXERCISE) - the WHOLE AI meeting assistant in ONE file (same layout as the original lab's
speech_analyzer.py, but with Ollama gemma3:4b instead of IBM watsonx).

There are 4 blanks marked TODO. Fill them in, run the file, and compare with
speech_analyzer_solution.py when you are done (or stuck).


FLOW (see images/ai-meeting-assistant-workflow.png)
  Meeting Recording -> Whisper -> Transcript Clean-Up Assistant -> Minutes + Task List Generator -> Gradio

RUN (from the lab folder, with Ollama running and `ollama pull gemma3:4b` done)
  uv run python starter/speech_analyzer.py
  then open http://127.0.0.1:7860 and upload data/sample-earnings-call.wav
  (create it first with:  bash data/make_sample_audio.sh)
"""
import gradio as gr
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama
from transformers import pipeline  # Whisper speech-to-text

#######------------- LLM Initialization -------------#######
# Everything the IBM version did with credentials, project ids and API clients is
# ONE line here, because Ollama runs on your own Mac (no key, no cloud).
model_id = "gemma3:4b"

# The notebook's `parameters` dictionary in Ollama's names (MAX_NEW_TOKENS -> num_predict).
parameters = {
    "temperature": 0.2,   # low = faithful notes
    "top_k": 50,
    "top_p": 1.0,
    "num_predict": 1024,  # longest answer, in tokens
    "num_ctx": 8192,      # how much text the model can read at once
}

# TODO 1: create the LLM.
# HINT: ChatOllama(model=model_id, **parameters)
llm = None  # <-- Your code here

#######------------- Helper Functions -------------#######

# Function to remove non-ASCII characters (emojis, accents, curly quotes ...)
def remove_non_ascii(text):
    return "".join(i for i in text if ord(i) < 128)


def product_assistant(ascii_transcript):
    """The 'Transcript Clean-Up Assistant': one LLM call that fixes financial terms.

    Change the system prompt to fit YOUR domain (health, legal, your own product names ...).
    """
    system_prompt = """You are an intelligent assistant specializing in financial products;
    your task is to process transcripts of earnings calls, ensuring that all references to
    financial products and common financial terms are in the correct format. For each
    financial product or common term that is typically abbreviated as an acronym, the full term
    should be spelled out followed by the acronym in parentheses. For example, '401k' should be
    transformed to '401(k) retirement savings plan', 'HSA' should be transformed to 'Health Savings Account (HSA)',
    'ROA' should be transformed to 'Return on Assets (ROA)', 'VaR' should be transformed to 'Value at Risk (VaR)',
    and 'PB' should be transformed to 'Price to Book (PB) ratio'. Similarly, transform spoken numbers
    representing financial products into their numeric representations, followed by the full name of
    the product in parentheses. For instance, 'five two nine' to '529 (Education Savings Plan)' and
    'four zero one k' to '401(k) (Retirement Savings Plan)'. However, be aware that some acronyms can
    have different meanings based on the context (e.g., 'LTV' can stand for 'Loan to Value' or
    'Lifetime Value'). You will need to discern from the context which term is being referred to and
    apply the appropriate transformation. In cases where numerical figures or metrics are spelled out
    but do not represent specific financial products (like 'twenty three percent'), these should be
    left as is. Your role is to analyze and adjust financial product terminology in the text.
    Once you've done that, produce the adjusted transcript and a list of the words you've changed.
    Do not add anything else."""

    # Concatenate the system prompt and the user transcript into one message
    prompt_input = system_prompt + "\n\nTRANSCRIPT:\n" + ascii_transcript

# TODO 2: send prompt_input to the LLM and return ONLY the text.
# HINT: a chat model returns a message object: llm.invoke(prompt_input).content
return ""  # <-- Your code here


#######------------- Prompt Template and Chain -------------#######

# The prompt template is a letter with a blank ({context}) for the transcript.
template = """
You are an AI meeting assistant.

Based on the meeting transcript below, generate useful meeting minutes.

Include:
1. A concise summary of the meeting.
2. Key points discussed.
3. Decisions that were made.
4. A task list with actionable items, assignees, and deadlines if they are mentioned.
5. Any relevant notes or context.

Do not describe what you are doing.
Do not repeat the instructions.
Do not return an empty template.
Use only information from the provided transcript.

Meeting transcript:
{context}

Generate the meeting minutes now.
"""

prompt = ChatPromptTemplate.from_template(template)

# The chain = an assembly line: transcript -> fill the template -> LLM -> plain text
chain = (
# TODO 3: build the chain with the pipe symbol, 4 stations in this order:
# (1) {"context": RunnablePassthrough()}  - puts the transcript into {context}
# (2) prompt  (3) llm  (4) StrOutputParser()
None  # <-- Your code here
)

#######------------- Speech2text and Pipeline -------------#######

# Speech-to-text pipeline + the full flow, run when the user presses Submit.
def transcript_audio(audio_file):
    if audio_file is None:
        return "Please upload an audio file first.", None

    pipe = pipeline(
# TODO 4: finish the Whisper pipeline.
# Task: "automatic-speech-recognition", model="openai/whisper-medium", chunk_length_s=30
# (whisper-medium is ~1.5 GB: the first run downloads it)
None,  # <-- Your code here
    )
    raw_transcript = pipe(audio_file, batch_size=8)["text"]
    ascii_transcript = remove_non_ascii(raw_transcript)

    adjusted_transcript = product_assistant(ascii_transcript)
    # NOTE: pass the TEXT to the chain (not a dictionary). RunnablePassthrough hands it
    # on unchanged, so the {context} blank is filled with the transcript itself.
    result = chain.invoke(adjusted_transcript)

    # Write the result to a file for downloading
    output_file = "meeting_minutes_and_tasks.txt"
    with open(output_file, "w") as file:
        file.write(result)

    # Return the textual result and the file for download
    return result, output_file


#######------------- Gradio Interface -------------#######

audio_input = gr.Audio(sources=["upload"], type="filepath", label="Upload your audio file")
output_text = gr.Textbox(label="Meeting Minutes and Tasks")
download_file = gr.File(label="Download the Generated Meeting Minutes and Tasks")

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=[output_text, download_file],
    title="AI Meeting Assistant",
    description="Upload an audio file of a meeting. This tool will transcribe the audio, fix "
                "product-related terminology, and generate meeting minutes along with a list of tasks.",
)

if __name__ == "__main__":
    # 127.0.0.1 = this Mac only. (Port 5000 from the cloud lab is taken by macOS AirPlay, so 7860.)
    iface.launch(server_name="127.0.0.1", server_port=7860)
