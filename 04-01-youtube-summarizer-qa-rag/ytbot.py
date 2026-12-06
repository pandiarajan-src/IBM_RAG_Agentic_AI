"""
ytbot.py - the BRAIN of the YouTube Summarizer + Q&A bot  (Lab 09)
===================================================================

Read this file from top to bottom. It is written as 9 numbered steps, and each
step is a small function you can run and test on its own.

THE BIG PICTURE (an "open-book exam" for an AI)
-----------------------------------------------
   YouTube URL
       |  Step 1  pull out the 11-character video id
       v
   transcript  (a list of {"text", "start", "duration"} dictionaries)
       |  Step 2  download the subtitles
       |  Step 3  cut them into small overlapping CHUNKS (remember each start time)
       v
   chunks --- Step 4  EMBED: turn every chunk into a list of numbers (meaning)
       |      Step 5  STORE the numbers in FAISS (a super-fast "nearest neighbour" finder)
       v
   Summary  <- Step 6  prompt + LLM (map-reduce if the transcript is long)
   Answer   <- Step 7  question -> FAISS finds best chunks -> prompt + LLM
   Step 8  YouTubeBot class glues everything together (the UI uses this class)
   Step 9  tiny command-line demo so you can try it without any web page

Two kinds of AI models are used, both running on YOUR laptop through Ollama:
   * gemma3:4b         -> the "writer"   (LLM: reads text, writes summaries/answers)
   * nomic-embed-text  -> the "librarian" (embedding model: turns text into numbers)
"""

from __future__ import annotations  # lets us write modern type hints on any Python 3.11+

import argparse
import bisect  # fast "which item does this number fall between?" lookups (used in Step 3)
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# --- LangChain pieces (think of them as LEGO bricks) -------------------------------
from langchain_community.vectorstores import FAISS  # the FAISS wrapper
from langchain_core.documents import Document  # "a piece of text + its metadata"
from langchain_core.output_parsers import StrOutputParser  # model reply -> plain str
from langchain_core.prompts import ChatPromptTemplate  # a prompt with {placeholders}
from langchain_ollama import ChatOllama, OllamaEmbeddings  # local models via Ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter  # the chunker

# --- YouTube transcript downloader -----------------------------------------------------
from youtube_transcript_api import YouTubeTranscriptApi, YouTubeTranscriptApiException

# ======================================================================================
# SETTINGS - change the models here (or with environment variables) if your laptop
# is small. Example:  YTBOT_LLM=gemma3:1b uv run python app.py
# ======================================================================================
LLM_MODEL = os.getenv("YTBOT_LLM", "gemma3:4b")
EMBED_MODEL = os.getenv("YTBOT_EMBED", "nomic-embed-text")

# How much text the LLM may read in ONE go (in "tokens", roughly 3/4 of a word).
# Ollama's default is small (4096) and it SILENTLY cuts off anything longer - so a long
# transcript would be summarized from only its first few minutes. We raise it.
LLM_CONTEXT_TOKENS = 8192

SAMPLE_TRANSCRIPT = Path(__file__).parent / "data" / "sample_transcript.json"


class TranscriptError(Exception):
    """Raised with a FRIENDLY message when we cannot get a transcript.
    The UI just shows str(error) to the user - no scary stack traces."""


# ======================================================================================
# STEP 1 - Extract the video id from a URL
# ======================================================================================
# A video id is exactly 11 characters: letters, digits, "-" and "_".
_ID = r"[A-Za-z0-9_-]{11}"
_URL_PATTERNS = [
    rf"[?&]v=({_ID})",  # https://www.youtube.com/watch?v=VIDEO_ID
    rf"youtu\.be/({_ID})",  # https://youtu.be/VIDEO_ID        (share links)
    rf"youtube\.com/(?:embed|shorts|live)/({_ID})",  # embed / shorts / live links
    rf"^({_ID})$",  # the user pasted only the id
]


def extract_video_id(url: str) -> str:
    """Return the 11-character id hidden inside a YouTube URL.

    >>> extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s")
    'dQw4w9WgXcQ'
    """
    url = (url or "").strip()
    for pattern in _URL_PATTERNS:  # try each known URL shape, first match wins
        match = re.search(pattern, url)
        if match:
            return match.group(1)  # group(1) = the part inside the ( ) brackets
    raise ValueError(f"Could not find a YouTube video id in: {url!r}")


# ======================================================================================
# STEP 2 - Fetch the transcript (the subtitles)
# ======================================================================================
def fetch_transcript(video_id: str, languages: tuple[str, ...] = ("en",)) -> list[dict]:
    """Download subtitles. Returns a list like:
        [{"text": "Hi everyone", "start": 0.0, "duration": 3.2}, ...]

    NOTE for people who saw older tutorials: the old call
    `YouTubeTranscriptApi.get_transcript(id)` was REMOVED in version 1.0.
    The modern way is `YouTubeTranscriptApi().fetch(id)`.
    """
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    except YouTubeTranscriptApiException as err:
        # The library has many specific errors; we translate the common ones.
        name = type(err).__name__
        if name == "TranscriptsDisabled":
            reason = "The uploader disabled subtitles for this video."
        elif name == "NoTranscriptFound":
            reason = f"No subtitles found in language(s) {list(languages)}."
        elif name in ("IpBlocked", "RequestBlocked"):
            reason = ("YouTube is blocking requests from this network (common on cloud "
                      "servers and some VPNs). Try another network, or tick 'Use the "
                      "sample transcript'.")
        elif name in ("VideoUnavailable", "VideoUnplayable"):
            reason = "This video is unavailable (private, deleted or age-restricted)."
        else:
            reason = f"YouTube returned an error ({name})."
        raise TranscriptError(reason) from err
    except Exception as err:  # e.g. no internet connection
        raise TranscriptError(f"Could not reach YouTube: {err}") from err
    return fetched.to_raw_data()  # convert the library's objects into plain dictionaries


def save_transcript(snippets: list[dict], video_id: str, save_dir: str | Path | None) -> str:
    """Optionally save the fetched transcript as <save_dir>/<video_id>.json.

    JSON keeps the "start" and "duration" of every line (a text file would lose them),
    and it can be loaded straight back into the same shape fetch_transcript() returns.

    Rules:
      * save_dir not given (None / "")  -> skip silently, return ""
      * save_dir given but not an existing folder -> do NOT create it, return a warning
      * otherwise write the file and return a message saying where it went
    """
    if not save_dir:
        return ""
    folder = Path(save_dir).expanduser()
    if not folder.is_dir():
        return f"Transcript NOT saved: folder does not exist: {folder}"
    target = folder / f"{video_id}.json"
    try:
        target.write_text(json.dumps(snippets, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as err:  # e.g. no write permission
        return f"Transcript NOT saved: could not write {target} ({err})"
    return f"Transcript saved to {target}"


def load_sample_transcript() -> list[dict]:
    """Offline fallback: a short talk about RAG, in the SAME shape as the real thing.
    Great for learning, for tests, and for days when YouTube blocks you."""
    return json.loads(SAMPLE_TRANSCRIPT.read_text(encoding="utf-8"))


def format_time(seconds: float) -> str:
    """125.0 -> '02:05'   and   3725.0 -> '1:02:05'."""
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def youtube_link(video_id: str, seconds: float) -> str:
    """A link that opens the video at the given second."""
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


# ======================================================================================
# STEP 3 - Chunking: cut the transcript into small overlapping pieces
# ======================================================================================
# WHY? (a) an embedding model works best on a paragraph, not a whole hour;
#      (b) we only want to hand the LLM the few paragraphs that matter.
# Analogy: you do not carry the whole textbook to the exam - you tear out the right pages.
def transcript_to_text(snippets: list[dict]) -> tuple[str, list[int], list[float]]:
    """Glue all subtitle lines into ONE long string, but remember where each line
    started in that string, and at what second of the video.

    Returns (full_text, char_positions, seconds):
        char_positions[i] = index in full_text where line i begins
        seconds[i]        = video second where line i is spoken
    """
    parts, char_positions, seconds = [], [], []
    position = 0
    for snippet in snippets:
        text = " ".join(snippet["text"].split())  # squash newlines / double spaces
        if not text:
            continue
        char_positions.append(position)
        seconds.append(float(snippet["start"]))
        parts.append(text)
        position += len(text) + 1  # +1 for the space we put between lines
    return " ".join(parts), char_positions, seconds


def chunk_transcript(snippets: list[dict], video_id: str = "",
                     chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """Split the transcript into overlapping chunks. Each chunk is a LangChain
    `Document` = page_content (the text) + metadata (extra facts about it).

    chunk_size    : max characters per chunk. ~1000 chars = one short paragraph.
    chunk_overlap : characters shared by neighbouring chunks, so a sentence that is
                    cut in half still appears whole in at least one chunk.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    full_text, char_positions, seconds = transcript_to_text(snippets)

    # RecursiveCharacterTextSplitter tries to cut at paragraph breaks first, then
    # sentences, then spaces, then (as a last resort) in the middle of a word.
    # add_start_index=True stores, in metadata, where each chunk begins in full_text.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks = splitter.create_documents([full_text])

    # Convert "character position" -> "second in the video".
    # bisect_right finds which subtitle line the chunk starts inside.
    for chunk in chunks:
        index = bisect_right_safe(char_positions, chunk.metadata.get("start_index", 0))
        chunk.metadata["start_seconds"] = seconds[index]
        chunk.metadata["video_id"] = video_id
    return chunks


def bisect_right_safe(positions: list[int], value: int) -> int:
    """Index of the last line that starts at or before `value` (never below 0)."""
    return max(bisect.bisect_right(positions, max(value, 0)) - 1, 0)


# ======================================================================================
# STEP 4 + 5 - Embeddings and the FAISS vector store
# ======================================================================================
# EMBEDDING = turn text into a list of numbers (768 of them for nomic-embed-text)
#             so that texts with similar MEANING get similar numbers.
#             Analogy: GPS coordinates for meaning - "cat" and "kitten" are neighbours.
# FAISS     = a library that finds the nearest coordinates among thousands in
#             milliseconds. Analogy: a librarian who shelves books by meaning.
def get_llm() -> ChatOllama:
    """The 'writer'. temperature=0 means 'be factual and repeatable, not creative'."""
    return ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=LLM_CONTEXT_TOKENS)


def get_embeddings() -> OllamaEmbeddings:
    """The 'librarian' that converts text to numbers."""
    return OllamaEmbeddings(model=EMBED_MODEL)


def check_ollama() -> list[str]:
    """Friendly pre-flight check. Returns a list of problems (empty list = all good)."""
    try:
        import ollama

        installed = {model.model for model in ollama.Client().list().models}
    except Exception:
        return ["Ollama is not running. Open the Ollama app (or run `ollama serve`)."]
    problems = []
    for needed in (LLM_MODEL, EMBED_MODEL):
        if needed not in installed and f"{needed}:latest" not in installed:
            problems.append(f"Model missing. Run:  ollama pull {needed}")
    return problems


def build_vector_store(chunks: list[Document], embeddings) -> FAISS:
    """Embed every chunk and put the vectors into a FAISS index.
    `embeddings` is passed IN (not created here) so tests can plug in a fake one."""
    return FAISS.from_documents(chunks, embeddings)


@dataclass
class Source:
    """One piece of evidence shown next to an answer."""
    start_seconds: float
    text: str
    score: float  # FAISS distance: SMALLER = closer in meaning (0 = identical)


def find_relevant_chunks(store: FAISS, question: str, k: int = 4) -> list[Source]:
    """Similarity search: embed the question, return the k closest chunks.

    k = how many chunks to fetch. Too small -> you may miss the answer; too big ->
    you flood the LLM with noise. 3-5 is a good starting range.
    """
    k = max(1, min(k, store.index.ntotal))  # cannot fetch more chunks than exist
    results = store.similarity_search_with_score(question, k=k)
    return [Source(doc.metadata["start_seconds"], doc.page_content, float(score))
            for doc, score in results]


# ======================================================================================
# STEP 6 - Summarizing  (prompt template + LLM, joined with LangChain's "|" pipe)
# ======================================================================================
# A PROMPT TEMPLATE is a form letter: fixed instructions + {placeholders} we fill in.
# The old tutorials used `LLMChain(llm=..., prompt=...)`. That class was removed in
# LangChain 1.0. Its replacement is the pipe:   prompt | llm | parser
# Read "|" like a factory belt: the output of the left box is the input of the right box.
SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """You are an assistant that summarizes YouTube videos.
Use ONLY the transcript below. Do not add facts that are not in it.

Write:
1. One sentence saying what the video is about.
2. Five short bullet points with the key ideas.

Transcript:
{transcript}

Summary:"""
)

# Used only for long videos (the "map" step of map-reduce).
SECTION_PROMPT = ChatPromptTemplate.from_template(
    """Summarize this part of a video transcript in 3-4 sentences.
Use only the text given.

Text:
{transcript}

Short summary:"""
)


def make_chain(prompt: ChatPromptTemplate, llm):
    """prompt -> llm -> plain string.   (This one line replaces LLMChain.)"""
    return prompt | llm | StrOutputParser()


def summarize_transcript(snippets: list[dict], llm, max_direct_chars: int = 6000,
                         section_chars: int = 3000) -> str:
    """Summarize a whole video.

    SHORT video  -> give the LLM the whole transcript in ONE call ("stuff" method).
    LONG video   -> MAP-REDUCE:
        map    : summarize each ~3000-character section separately
        reduce : summarize those mini-summaries into the final summary
    Analogy: a boss cannot read 40 pages, so each team member writes a paragraph
    and the boss writes the executive summary from the paragraphs.
    """
    full_text, _, _ = transcript_to_text(snippets)
    if not full_text.strip():
        raise ValueError("The transcript is empty - nothing to summarize.")

    if len(full_text) <= max_direct_chars:  # short: one shot
        return make_chain(SUMMARY_PROMPT, llm).invoke({"transcript": full_text}).strip()

    # long: map-reduce.  chunk_overlap=0 because summaries do not need repeated text.
    sections = RecursiveCharacterTextSplitter(
        chunk_size=section_chars, chunk_overlap=0
    ).split_text(full_text)
    section_chain = make_chain(SECTION_PROMPT, llm)
    mini_summaries = [section_chain.invoke({"transcript": s}).strip() for s in sections]
    combined = "\n\n".join(mini_summaries)
    return make_chain(SUMMARY_PROMPT, llm).invoke({"transcript": combined}).strip()


# ======================================================================================
# STEP 7 - Question answering (RAG = Retrieve, Augment, Generate)
# ======================================================================================
# The rule "answer ONLY from the context" is what stops the model from making things up.
QA_PROMPT = ChatPromptTemplate.from_template(
    """You answer questions about a YouTube video using ONLY the transcript excerpts below.
Each excerpt starts with its time in the video, like [02:31].
If the answer is not in the excerpts, reply exactly: "I could not find that in the video."
Keep the answer short and clear. Mention the time (for example "around 02:31") when helpful.

Excerpts:
{context}

Question: {question}

Answer:"""
)


@dataclass
class Answer:
    text: str
    sources: list[Source]


def format_context(sources: list[Source]) -> str:
    """Turn the retrieved chunks into one block of text for the prompt.
    Sorted by time so the excerpts read in the order the speaker said them."""
    ordered = sorted(sources, key=lambda s: s.start_seconds)
    return "\n\n".join(f"[{format_time(s.start_seconds)}] {s.text}" for s in ordered)


def answer_question(store: FAISS, question: str, llm, k: int = 4) -> Answer:
    """The full RAG loop in three lines:
        1. RETRIEVE : find the k most relevant chunks        (FAISS)
        2. AUGMENT  : paste them into the prompt             (template)
        3. GENERATE : let the LLM write the answer           (gemma3)
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("Please type a question first.")
    sources = find_relevant_chunks(store, question, k=k)  # 1. retrieve
    chain = make_chain(QA_PROMPT, llm)
    text = chain.invoke({"context": format_context(sources),  # 2. augment
                         "question": question})  # 3. generate
    return Answer(text=text.strip(), sources=sources)


# ======================================================================================
# STEP 8 - YouTubeBot: one object that remembers the current video
# ======================================================================================
class YouTubeBot:
    """Holds everything about the video that is currently loaded.
    The web page (app.py) and the command line (Step 9) both use this class, so the
    interesting logic lives in exactly one place."""

    def __init__(self, llm=None, embeddings=None):
        # Passing llm/embeddings in lets tests use fakes. By default: real Ollama models.
        self.llm = llm if llm is not None else get_llm()
        self.embeddings = embeddings if embeddings is not None else get_embeddings()
        self.video_id = ""
        self.snippets: list[dict] = []
        self.store: FAISS | None = None
        self._summary: str | None = None  # cache: do not pay for the same summary twice

    @property
    def is_loaded(self) -> bool:
        return self.store is not None

    def load(self, url: str = "", use_sample: bool = False, save_dir: str | None = None) -> str:
        """Fetch -> chunk -> embed -> store. Returns a status message.
        If save_dir is given (and exists) the fetched transcript is also saved there."""
        save_note = ""
        if use_sample:
            self.video_id, self.snippets = "sample", load_sample_transcript()
        else:
            self.video_id = extract_video_id(url)  # Step 1
            self.snippets = fetch_transcript(self.video_id)  # Step 2
            save_note = save_transcript(self.snippets, self.video_id, save_dir)
        chunks = chunk_transcript(self.snippets, self.video_id)  # Step 3
        self.store = build_vector_store(chunks, self.embeddings)  # Steps 4 + 5
        self._summary = None  # new video -> old summary is stale
        minutes = self.snippets[-1]["start"] / 60
        status = f"Loaded {len(self.snippets)} subtitle lines ({minutes:.0f} min) as {len(chunks)} chunks."
        return f"{status}\n{save_note}" if save_note else status

    def _require_loaded(self):
        if not self.is_loaded:
            raise RuntimeError("Load a video first.")

    def summarize(self) -> str:
        self._require_loaded()
        if self._summary is None:
            self._summary = summarize_transcript(self.snippets, self.llm)
        return self._summary

    def ask(self, question: str, k: int = 4) -> Answer:
        self._require_loaded()
        return answer_question(self.store, question, self.llm, k=k)

    def link_for(self, source: Source) -> str:
        """Clickable link to the moment in the video (empty for the sample)."""
        return "" if self.video_id == "sample" else youtube_link(self.video_id, source.start_seconds)


# ======================================================================================
# STEP 9 - Command-line demo:   uv run python ytbot.py --sample
# ======================================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a YouTube video and ask it questions.")
    parser.add_argument("--url", help="YouTube URL")
    parser.add_argument("--sample", action="store_true", help="use the bundled sample transcript")
    parser.add_argument("--question", help="ask one question and exit (otherwise: interactive)")
    parser.add_argument("--save-dir", help="existing folder to save the fetched transcript in "
                                           "as <video_id>.json (folder is not created)")
    args = parser.parse_args()
    if not (args.url or args.sample):
        parser.error("give --url URL or --sample")

    problems = check_ollama()
    if problems:
        raise SystemExit("\n".join(problems))

    bot = YouTubeBot()
    print(bot.load(url=args.url or "", use_sample=args.sample, save_dir=args.save_dir))
    print("\n=== SUMMARY ===\n" + bot.summarize())

    def ask_and_print(question: str) -> None:
        answer = bot.ask(question)
        print("\n" + answer.text)
        for source in answer.sources:
            print(f"   source [{format_time(source.start_seconds)}] distance={source.score:.2f}")

    if args.question:
        ask_and_print(args.question)
        return
    print("\nAsk questions about the video (empty line to quit).")
    while (question := input("\n? ").strip()):
        ask_and_print(question)


if __name__ == "__main__":
    main()
