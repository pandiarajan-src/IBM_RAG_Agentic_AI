"""
meeting_assistant.py - THE BRAIN of the lab (production-style split of the notebook's speech_analyzer.py).

It follows the diagram in images/ai-meeting-assistant-workflow.png box by box:

    Meeting Recording --> Transcribe (Whisper)
                      --> Transcript Clean-Up Assistant (LLM)        <- remove_non_ascii + product_assistant
                      --> Meeting Minutes + Task List Generator (LLM) <- Prompt Template + LangChain chain
                      --> Gradio Interface                            <- app.py

plus the optional "translate" extension mentioned in the lab text.

The web page (app.py) has NO AI logic. It only calls `process_meeting()`.

ANALOGY - a small newsroom
  * Whisper               = the stenographer      (sound -> raw words)
  * product_assistant     = the copy editor       (fixes jargon, acronyms, punctuation)
  * minutes chain         = the minute-taker      (minutes + who-does-what list)
  * translate             = the interpreter
  * The LLM (gemma3:4b)   = the staff all those jobs share;
    a PROMPT is the job description we hand over for each task.

Every heavy part (Whisper, the LLM) can be *injected* from outside. That is how
the tests run in 1 second without any model: they inject fakes.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ===========================================================================
# SETTINGS - change them here (or with environment variables), not all over the code
# ===========================================================================
# The original lab used "openai/whisper-tiny.en" in steps 1-2 and "openai/whisper-medium"
# for the final app. Medium is ~1.5 GB but far more accurate. Try "openai/whisper-small".
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "openai/whisper-medium")

# The chat model served by your local Ollama (replaces IBM granite). Exercise: try "llama3.2".
LLM_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")

# Sampling parameters (the notebook's `parameters` dictionary, in Ollama's names).
# Exercise: change them and compare the minutes. Low temperature = faithful notes.
LLM_PARAMS = {
    "temperature": 0.2,   # 0 = steady and repeatable, 1+ = creative. Minutes should NOT be creative.
    "top_k": 50,          # pick only among the 50 likeliest next tokens
    "top_p": 1.0,         # 1.0 = no extra cut by probability
    "num_predict": 1024,  # longest answer in tokens (the notebook's MAX_NEW_TOKENS)
    "num_ctx": 8192,      # how much text gemma may read at once (Ollama's default is smaller)
}

# Small models lose focus on long inputs, so we feed them ~2000 characters at a time.
CHUNK_CHARS = 2000
# Above this length the minutes are built with "map-reduce" (see generate_minutes()).
MINUTES_DIRECT_LIMIT = 6000

# Where the downloadable result file is written (folder is git-ignored).
OUTPUT_DIR = Path("outputs")
OUTPUT_FILENAME = "meeting_minutes_and_tasks.txt"


# ===========================================================================
# BOX 1 - TRANSCRIBE: Whisper (sound -> raw words)
# ===========================================================================
@lru_cache(maxsize=2)          # cache = "load the model only the FIRST time, then reuse it"
def _load_whisper(model_name: str):
    """Create the Whisper pipeline. Heavy imports live inside so that importing
    this file stays fast and the tests don't need torch."""
    from transformers import pipeline

    return pipeline(
        "automatic-speech-recognition",
        model=model_name,
        chunk_length_s=30,                              # Whisper hears 30-second windows
        # "cpu" is the safe default. Set WHISPER_DEVICE=mps to try the Mac GPU.
        device=os.environ.get("WHISPER_DEVICE", "cpu"),
    )


def transcribe_audio(audio_path: str, model_name: str | None = None) -> str:
    """Sound file -> raw text. Needs ffmpeg (brew install ffmpeg). Handles mp3, wav, m4a, ..."""
    pipe = _load_whisper(model_name or WHISPER_MODEL)
    return pipe(audio_path, batch_size=8)["text"].strip()


# ===========================================================================
# THE LLM (Ollama gemma3:4b) - shared by the next boxes
# ===========================================================================
@lru_cache(maxsize=8)
def get_llm(model: str | None = None, temperature: float | None = None):
    """Return a chat model served by local Ollama (created once per setting, then reused)."""
    from langchain_ollama import ChatOllama

    params = dict(LLM_PARAMS)
    if temperature is not None:
        params["temperature"] = temperature
    return ChatOllama(model=model or LLM_MODEL, **params)


def run_prompt(prompt, llm=None, **variables) -> str:
    """Fill a prompt's blanks, send it to the LLM, return the answer as plain text.

    `prompt | llm | StrOutputParser()` is a LangChain *chain* built with the pipe
    symbol. Analogy: an assembly line with 3 stations
        station 1  prompt -> fills the blanks in the letter
        station 2  llm    -> reads the letter and writes a reply
        station 3  parser -> unwraps the reply and hands back only the text
    (The old `LLMChain` class was removed in LangChain 1.x; the pipe replaces it.)
    """
    llm = llm or get_llm()
    return (prompt | llm | StrOutputParser()).invoke(variables).strip()


# ===========================================================================
# BOX 2 - TRANSCRIPT CLEAN-UP ASSISTANT: remove_non_ascii + product_assistant
# ===========================================================================
# Curly quotes and long dashes are common in Whisper output. Plain deleting them
# would glue words together ("you’ll" -> "youll"), so we first swap them for ASCII twins.
_ASCII_TWINS = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", " ": " ",
})


def remove_non_ascii(text: str) -> str:
    """Keep only plain ASCII characters (letters, digits, common symbols).

    Why? Emojis, accents and odd symbols can confuse small models. The original
    lab did exactly this: ''.join(i for i in text if ord(i) < 128).
    Trade-off: real accented names ("José") lose the accent.
    """
    text = text.translate(_ASCII_TWINS)
    return "".join(ch for ch in text if ord(ch) < 128)


# The notebook's prompt is written for FINANCIAL earnings calls. Change this text to
# match YOUR domain (healthcare terms, legal terms, your product names ...). That is
# the whole point of a "clean-up assistant": same code, different job description.
CLEANUP_PROMPT = PromptTemplate.from_template(
    """You are an intelligent assistant specializing in financial products; your task is to process transcripts of earnings calls, ensuring that all references to financial products and common financial terms are in the correct format.
For each financial product or common term that is typically abbreviated as an acronym, the full term should be spelled out followed by the acronym in parentheses. For example, '401k' should be transformed to '401(k) retirement savings plan', 'HSA' to 'Health Savings Account (HSA)', 'ROA' to 'Return on Assets (ROA)', 'VaR' to 'Value at Risk (VaR)', and 'PB' to 'Price to Book (PB) ratio'.
Similarly, transform spoken numbers representing financial products into their numeric representations, followed by the full name of the product in parentheses. For instance, 'five two nine' to '529 (Education Savings Plan)' and 'four zero one k' to '401(k) (Retirement Savings Plan)'.
Be aware that some acronyms have different meanings based on context (e.g. 'LTV' can mean 'Loan to Value' or 'Lifetime Value'); decide from the context which one is meant. Spelled-out numbers that are not financial products (like 'twenty three percent') stay as they are.
Also add correct punctuation and capital letters, but do NOT add, remove or change any other facts, names, numbers or dates, and do NOT summarize.

Answer in exactly this format:
ADJUSTED TRANSCRIPT:
<the full adjusted transcript>
CHANGED WORDS:
<one line per change, like: four zero one k -> 401(k) (Retirement Savings Plan)>

TRANSCRIPT:
{text}"""
)


def split_cleanup_output(answer: str) -> tuple[str, str]:
    """Split the LLM answer into (adjusted transcript, list of changed words).

    Small models do not always obey the format, so this never crashes: if a
    marker is missing we keep everything as the transcript.
    """
    m_changed = re.search(r"CHANGED WORDS\s*:", answer, flags=re.IGNORECASE)
    head = answer[: m_changed.start()] if m_changed else answer
    changed = answer[m_changed.end():].strip() if m_changed else ""
    head = re.sub(r"^\s*ADJUSTED TRANSCRIPT\s*:\s*", "", head, flags=re.IGNORECASE)
    return head.strip(), changed


def product_assistant(ascii_transcript: str, llm=None) -> tuple[str, str]:
    """The clean-up assistant for ONE piece of text. Returns (adjusted text, changed words)."""
    return split_cleanup_output(run_prompt(CLEANUP_PROMPT, llm, text=ascii_transcript))


def chunk_text(text: str, chunk_chars: int = CHUNK_CHARS) -> list[str]:
    """Cut long text into pieces of at most `chunk_chars` characters.

    The splitter prefers to cut at paragraph breaks, then lines, then spaces, so
    it rarely chops a word in half. Analogy: cutting a long scroll into pages
    along the gaps between words, not through the middle of them.
    """
    return RecursiveCharacterTextSplitter(chunk_size=chunk_chars, chunk_overlap=0).split_text(text)


def clean_transcript(raw_text: str, llm=None) -> tuple[str, str]:
    """Run the clean-up assistant over a whole transcript, one chunk at a time.

    Returns (cleaned transcript, changed-words list without duplicates).
    """
    if not raw_text.strip():
        return "", ""
    cleaned_parts, changes = [], []
    for chunk in chunk_text(raw_text):
        cleaned, changed = product_assistant(chunk, llm)
        cleaned_parts.append(cleaned)
        for line in changed.splitlines():
            line = line.strip()
            if line and line.lower() != "none" and line not in changes:
                changes.append(line)
    return "\n\n".join(cleaned_parts), "\n".join(changes)


# ===========================================================================
# BOX 3 - MEETING MINUTES + TASK LIST GENERATOR: Prompt Template + LangChain chain
# ===========================================================================
# A PromptTemplate is a letter with blanks. {context} is the blank we fill with the transcript.
MINUTES_TEMPLATE = """
You are an AI meeting assistant.

Based on the meeting transcript below, generate useful meeting minutes.

Include:
1. A concise summary of the meeting.
2. Key points discussed.
3. Decisions that were made.
4. A task list with actionable items, assignees, and deadlines if they are mentioned.
5. Any relevant notes or context (for example open questions).

Do not describe what you are doing.
Do not repeat the instructions.
Do not return an empty template.
Use only information from the provided transcript.

Meeting transcript:
{context}

Generate the meeting minutes now.
"""
MINUTES_PROMPT = ChatPromptTemplate.from_template(MINUTES_TEMPLATE)

TRANSLATE_PROMPT = PromptTemplate.from_template(
    """Translate the text below into {language}.
Keep names, numbers, dates and the layout (headings, bullets) unchanged.
Output ONLY the translation.

TEXT:
{text}

TRANSLATION:"""
)


def build_minutes_chain(llm=None):
    """The chain from the lab text, step by step:

      {"context": RunnablePassthrough()}  1. put the incoming transcript into the {context} blank
      | MINUTES_PROMPT                    2. apply the template (the letter is now complete)
      | llm                               3. the language model writes the minutes
      | StrOutputParser()                 4. keep only the text of the answer

    RunnablePassthrough = a pipe that hands its input on UNCHANGED.
    Call it with the transcript text itself:  chain.invoke(transcript_text)
    """
    return {"context": RunnablePassthrough()} | MINUTES_PROMPT | (llm or get_llm()) | StrOutputParser()


def generate_minutes(text: str, llm=None) -> str:
    """Minutes + task list. Short text -> one chain call. Long text -> MAP-REDUCE.

    MAP-REDUCE analogy: a long book is split between friends. Each friend writes
    notes for their chapters (MAP). One person then reads those notes and writes
    the final minutes (REDUCE).
    """
    if not text.strip():
        return ""
    chain = build_minutes_chain(llm)
    if len(text) <= MINUTES_DIRECT_LIMIT:
        return chain.invoke(text).strip()
    partials = [chain.invoke(piece).strip() for piece in chunk_text(text, MINUTES_DIRECT_LIMIT)]   # MAP
    return chain.invoke("\n\n".join(partials)).strip()                                              # REDUCE


def translate(text: str, language: str, llm=None) -> str:
    """Interpreter: translate the minutes into `language` (e.g. "Spanish")."""
    if not text.strip():
        return ""
    return run_prompt(TRANSLATE_PROMPT, llm, text=text, language=language)


# ===========================================================================
# BOX 4 - hand the result to the Gradio interface (a file the user can download)
# ===========================================================================
def save_minutes(minutes: str, translation: str = "", output_dir: Path | str = OUTPUT_DIR) -> str:
    """Write the minutes (and translation) to meeting_minutes_and_tasks.txt; return its path."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / OUTPUT_FILENAME
    body = minutes if not translation else f"{minutes}\n\n===== TRANSLATION =====\n\n{translation}"
    path.write_text(body, encoding="utf-8")
    return str(path)


# ===========================================================================
# EVERYTHING TOGETHER
# ===========================================================================
def process_meeting(
    audio_path: str,
    translate_to: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    llm=None,
    transcriber: Callable[[str], str] | None = None,
    output_dir: Path | str = OUTPUT_DIR,
) -> dict[str, str]:
    """The whole diagram in one function. Returns a dictionary with every result.

    `llm` and `transcriber` are optional so tests can pass in fakes.
    Real use: leave them empty and the real Whisper + gemma3:4b are used.
    """
    llm = llm or get_llm(model, temperature)
    transcriber = transcriber or transcribe_audio

    raw = transcriber(audio_path)                             # Box 1: sound  -> raw words
    if not raw.strip():
        raise ValueError("No speech was found in this audio file.")

    ascii_text = remove_non_ascii(raw)                        # Box 2a: plain ASCII only
    cleaned, changed = clean_transcript(ascii_text, llm)      # Box 2b: clean-up assistant
    minutes = generate_minutes(cleaned, llm)                  # Box 3: minutes + task list
    translation = translate(minutes, translate_to, llm) if translate_to else ""   # optional extension
    file_path = save_minutes(minutes, translation, output_dir)                    # Box 4: downloadable file

    return {
        "raw": raw, "cleaned": cleaned, "changed_words": changed,
        "minutes": minutes, "translation": translation, "file": file_path,
    }


def main() -> None:
    """Command-line mode:  uv run python meeting_assistant.py data/sample-earnings-call.wav"""
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample-meeting.wav"
    out = process_meeting(path)
    print("=== CLEANED TRANSCRIPT ===\n" + out["cleaned"])
    print("\n=== CHANGED WORDS ===\n" + (out["changed_words"] or "(none)"))
    print("\n=== MINUTES AND TASKS ===\n" + out["minutes"])
    print("\nSaved to", out["file"])


if __name__ == "__main__":
    main()
