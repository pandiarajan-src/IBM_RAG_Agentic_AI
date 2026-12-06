"""
Tests for ytbot.py. Run:  uv run pytest -v
Each test is a tiny story: "given X, when I do Y, I expect Z".
"""
import pytest

import ytbot
from ytbot import (Answer, TranscriptError, YouTubeBot, answer_question, build_vector_store,
                   chunk_transcript, extract_video_id, fetch_transcript, find_relevant_chunks,
                   format_time, summarize_transcript, transcript_to_text)


# ---------------------------------------------------------------- Step 1: video id
@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
    "https://www.youtube.com/watch?feature=share&v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ?si=abc",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    "https://www.youtube.com/embed/dQw4w9WgXcQ",
    "dQw4w9WgXcQ",
    "  https://youtu.be/dQw4w9WgXcQ  ",
])
def test_extract_video_id_accepts_common_url_shapes(url):
    assert extract_video_id(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize("bad", ["", "hello world", "https://example.com/watch?v=short"])
def test_extract_video_id_rejects_garbage(bad):
    with pytest.raises(ValueError):
        extract_video_id(bad)


# ---------------------------------------------------------------- Step 2: transcript
def test_format_time():
    assert format_time(5) == "00:05"
    assert format_time(125.9) == "02:05"
    assert format_time(3725) == "1:02:05"


def test_sample_transcript_has_the_api_shape(sample):
    assert len(sample) > 20
    assert {"text", "start", "duration"} <= set(sample[0])


def _fake_api(exc_name=None, raw=None):
    """Build a stand-in for YouTubeTranscriptApi that either fails or succeeds."""
    class FakeApi:
        def fetch(self, video_id, languages=("en",)):
            if exc_name:
                # a subclass of the real base exception, named like the real one
                err = type(exc_name, (ytbot.YouTubeTranscriptApiException,), {"__init__": lambda s: None})
                raise err()

            class Fetched:
                def to_raw_data(self):
                    return raw
            return Fetched()
    return FakeApi


def test_fetch_transcript_success(monkeypatch):
    monkeypatch.setattr(ytbot, "YouTubeTranscriptApi", _fake_api(raw=[{"text": "hi", "start": 0.0, "duration": 1.0}]))
    assert fetch_transcript("dQw4w9WgXcQ")[0]["text"] == "hi"


@pytest.mark.parametrize("name, words", [
    ("TranscriptsDisabled", "disabled"),
    ("NoTranscriptFound", "No subtitles"),
    ("IpBlocked", "blocking"),
    ("VideoUnavailable", "unavailable"),
])
def test_fetch_transcript_turns_library_errors_into_friendly_ones(monkeypatch, name, words):
    monkeypatch.setattr(ytbot, "YouTubeTranscriptApi", _fake_api(exc_name=name))
    with pytest.raises(TranscriptError, match=words):
        fetch_transcript("dQw4w9WgXcQ")


def test_fetch_transcript_handles_no_internet(monkeypatch):
    class Offline:
        def fetch(self, *a, **k):
            raise ConnectionError("no wifi")
    monkeypatch.setattr(ytbot, "YouTubeTranscriptApi", Offline)
    with pytest.raises(TranscriptError, match="Could not reach YouTube"):
        fetch_transcript("dQw4w9WgXcQ")


# ---------------------------------------------------------------- Step 3: chunking
def test_transcript_to_text_tracks_where_each_line_starts():
    snippets = [{"text": "alpha", "start": 0}, {"text": "beta\n gamma", "start": 7.5}]
    text, positions, seconds = transcript_to_text(snippets)
    assert text == "alpha beta gamma"
    assert positions == [0, 6]
    assert seconds == [0.0, 7.5]
    assert text[positions[1]:].startswith("beta")


def test_chunks_respect_size_and_carry_timestamps(sample):
    chunks = chunk_transcript(sample, "vid", chunk_size=500, chunk_overlap=100)
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 500 for c in chunks)
    times = [c.metadata["start_seconds"] for c in chunks]
    assert times[0] == 0.0
    assert times == sorted(times)  # chunks move forward in time
    assert chunks[0].metadata["video_id"] == "vid"


def test_neighbouring_chunks_overlap(sample):
    chunks = chunk_transcript(sample, chunk_size=500, chunk_overlap=100)
    tail = chunks[0].page_content[-40:]
    assert tail.split()[-1] in chunks[1].page_content  # the end of chunk 0 reappears in chunk 1


def test_chunk_overlap_must_be_smaller_than_size(sample):
    with pytest.raises(ValueError):
        chunk_transcript(sample, chunk_size=100, chunk_overlap=100)


# ---------------------------------------------------------------- Step 4/5: retrieval
def test_similarity_search_finds_the_relevant_chunk(sample, embeddings):
    store = build_vector_store(chunk_transcript(sample, chunk_size=500, chunk_overlap=100), embeddings)
    hits = find_relevant_chunks(store, "Who created FAISS?", k=2)
    assert "FAISS" in hits[0].text
    assert hits[0].score <= hits[1].score  # best match first (smaller distance = closer)


def test_k_larger_than_number_of_chunks_is_clamped(sample, embeddings):
    store = build_vector_store(chunk_transcript(sample, chunk_size=2000, chunk_overlap=100), embeddings)
    assert len(find_relevant_chunks(store, "FAISS", k=999)) == store.index.ntotal


# ---------------------------------------------------------------- Step 6: summary
def test_short_transcript_is_summarized_in_one_llm_call(sample, fake_llm, llm_prompts):
    assert summarize_transcript(sample, fake_llm) == "FAKE ANSWER"
    assert len(llm_prompts) == 1
    assert "retrieval augmented generation" in llm_prompts[0]  # the transcript was inside the prompt


def test_long_transcript_uses_map_reduce(sample, fake_llm, llm_prompts):
    summarize_transcript(sample, fake_llm, max_direct_chars=500, section_chars=1000)
    assert len(llm_prompts) > 2  # several "map" calls + one "reduce" call
    assert "Short summary:" in llm_prompts[0]  # first calls = section prompt
    assert "five short bullet points" in llm_prompts[-1].lower()  # last call = final summary prompt


def test_summary_of_empty_transcript_fails_clearly(fake_llm):
    with pytest.raises(ValueError):
        summarize_transcript([{"text": "  ", "start": 0}], fake_llm)


# ---------------------------------------------------------------- Step 7: Q&A
def test_answer_puts_retrieved_context_and_question_in_the_prompt(sample, embeddings, fake_llm, llm_prompts):
    store = build_vector_store(chunk_transcript(sample, chunk_size=500, chunk_overlap=100), embeddings)
    answer = answer_question(store, "Who created FAISS?", fake_llm, k=2)
    prompt = llm_prompts[0]
    assert isinstance(answer, Answer) and answer.text == "FAKE ANSWER"
    assert "Facebook AI Research" in prompt  # RETRIEVED context reached the LLM
    assert "Question: Who created FAISS?" in prompt
    assert "I could not find that in the video." in prompt  # the anti-hallucination rule
    assert "[0" in prompt  # excerpts carry timestamps like [02:11]
    assert len(answer.sources) == 2


def test_empty_question_is_rejected(sample, embeddings, fake_llm):
    store = build_vector_store(chunk_transcript(sample), embeddings)
    with pytest.raises(ValueError):
        answer_question(store, "   ", fake_llm)


# ---------------------------------------------------------------- Step 8: the bot
def test_bot_requires_a_loaded_video(bot):
    with pytest.raises(RuntimeError):
        bot.ask("anything")
    with pytest.raises(RuntimeError):
        bot.summarize()


def test_bot_end_to_end_with_sample(bot, llm_prompts):
    status = bot.load(use_sample=True)
    assert "chunks" in status and bot.is_loaded
    assert bot.summarize() == "FAKE ANSWER"
    bot.summarize()  # second call must come from the cache
    assert len(llm_prompts) == 1
    answer = bot.ask("What does overlap do?")
    assert answer.text == "FAKE ANSWER" and answer.sources
    assert bot.link_for(answer.sources[0]) == ""  # sample has no real YouTube link


def test_loading_a_new_video_clears_the_cached_summary(bot, llm_prompts):
    bot.load(use_sample=True)
    bot.summarize()
    bot.load(use_sample=True)
    bot.summarize()
    assert len(llm_prompts) == 2


def test_bot_builds_timestamp_links_for_real_videos(bot, monkeypatch, sample):
    monkeypatch.setattr(ytbot, "fetch_transcript", lambda vid: sample)
    bot.load(url="https://youtu.be/dQw4w9WgXcQ")
    src = ytbot.Source(125.0, "x", 0.1)
    assert bot.link_for(src) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"


def test_bad_url_raises_value_error(bot):
    with pytest.raises(ValueError):
        bot.load(url="not a url")


# ---------------------------------------------------------------- the web page
def test_ui_builds_and_handlers_report_errors_as_text(bot):
    import app

    assert app.build_ui() is not None
    assert app.on_summarize(None).startswith("Error")
    answer, sources = app.on_ask("hi?", None)
    assert answer.startswith("Error") and sources == ""
    bot.load(use_sample=True)
    answer, sources = app.on_ask("What is FAISS?", bot)
    assert answer == "FAKE ANSWER" and "Sources" in sources and "distance" in sources
    assert app.on_ask("  ", bot)[0].startswith("Error")


# ---------------------------------------------------------------- REAL models (auto-skipped without Ollama)
@pytest.mark.model
def test_real_embeddings_understand_meaning():
    """Needs nomic-embed-text. 'kitten' should be closer to 'cat' than to 'tax law'."""
    import numpy as np
    vecs = ytbot.get_embeddings().embed_documents(["a cat sat on the mat", "a kitten rested on the rug", "income tax law"])
    cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos(vecs[0], vecs[1]) > cos(vecs[0], vecs[2])


@pytest.mark.model
def test_real_end_to_end_on_sample():
    """Needs gemma3:4b + nomic-embed-text. Checks the real pipeline answers from the video."""
    bot = YouTubeBot()
    bot.load(use_sample=True)
    answer = bot.ask("Which library from Facebook does the project use to find similar chunks?")
    assert "faiss" in answer.text.lower()
    assert "could not find" in bot.ask("What is the capital of Australia?").text.lower()
