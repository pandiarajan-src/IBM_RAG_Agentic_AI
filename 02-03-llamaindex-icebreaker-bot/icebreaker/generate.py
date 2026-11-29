"""Step 4 - Retrieved cards + a prompt + Ollama = icebreakers.

Analogy: a friend who has read the person's profile cards and whispers three good openers.
They may only use what is on the cards.
"""
from dataclasses import dataclass

from llama_index.core.llms import ChatMessage
from llama_index.llms.ollama import Ollama

from . import config
from .index import retrieve
from .profiles import ProfileError

DEFAULT_FOCUS = "career highlights, interests and a fun fact"
MAX_BACKGROUND_CHARS = 2000


class SetupError(RuntimeError):
    """Something the user can fix (Ollama off, model not pulled). The message says how."""


@dataclass
class Source:
    person: str
    section: str
    score: float
    text: str


@dataclass
class Result:
    text: str
    sources: list[Source]
    prompt: str


def get_llm() -> Ollama:
    return Ollama(
        model=config.ollama_model(),
        base_url=config.ollama_host(),
        request_timeout=config.request_timeout(),
        additional_kwargs={"num_predict": config.max_tokens()},
    )


def format_context(nodes) -> str:
    return "\n\n".join(f"[{i}] ({n.metadata['person']}, {n.metadata['section']})\n{n.get_content()}" for i, n in enumerate(nodes, 1))


def build_prompt(person: str, context: str, focus: str, my_background: str, n: int) -> str:
    about_me = ""
    if my_background.strip():
        about_me = (
            "\nAbout me (the person who will say the opener). Where it is natural, connect to something "
            f"we have in common:\n{my_background.strip()[:MAX_BACKGROUND_CHARS]}\n"
        )
    return (
        f"I am about to meet {person}.\n"
        f"Focus on: {focus.strip() or DEFAULT_FOCUS}.\n"
        f"{about_me}\n"
        f"Profile passages:\n{context}\n\n"
        f"Write exactly {n} different openers, as a numbered list. Each is ONE sentence of at most 25 words, "
        "ends with the passage numbers it uses, like [2], and invites a real answer (not yes/no)."
    )


def generate_icebreakers(person: str, focus: str = "", my_background: str = "", k: int | None = None,
                         n: int = 3, index=None, llm=None) -> Result:
    """Retrieve this person's best-matching chunks, then ask Ollama for n openers."""
    nodes = retrieve(person, focus.strip() or DEFAULT_FOCUS, k, index)
    if not nodes:
        raise ProfileError(f"No profile for '{person}' in the index. Add it on the Profiles tab (or run step 2).")
    prompt = build_prompt(person, format_context(nodes), focus, my_background, n)
    llm = llm or get_llm()
    reply = llm.chat([ChatMessage(role="system", content=config.SYSTEM_PROMPT), ChatMessage(role="user", content=prompt)])
    sources = [Source(x.metadata["person"], x.metadata["section"], x.score or 0.0, x.get_content()) for x in nodes]
    return Result(text=str(reply.message.content).strip(), sources=sources, prompt=prompt)


def explain_error(exc: Exception) -> str:
    """Turn a stack trace into one sentence a beginner can act on."""
    name = type(exc).__name__
    text = str(exc)
    if isinstance(exc, (SetupError, ProfileError)):
        return text
    if name == "ResponseError" and "not found" in text.lower():
        return f"Ollama model problem: {text[:200]} Run `ollama pull <model>` (chat: {config.ollama_model()}, embeddings: {config.embed_model()})."
    if name in ("ConnectionError", "ConnectError", "ResponseError", "ReadTimeout", "TimeoutException") or "11434" in text:
        return (f"Cannot use Ollama at {config.ollama_host()}. Is it running, and did you run "
                f"`ollama pull {config.ollama_model()}` and `ollama pull {config.embed_model()}`?")
    return f"{name}: {text[:300]}"
