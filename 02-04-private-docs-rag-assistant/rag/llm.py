"""Step 3a - LLM model construction.

Notebook equivalent:
    parameters = {DECODING_METHOD: GREEDY, MAX_NEW_TOKENS: 256, TEMPERATURE: 0.5}
    model = Model(model_id=..., params=parameters, ...)
    llm   = WatsonxLLM(model=model)

The notebook used IBM watsonx.ai (a hosted, key-based service). We use Ollama
(open source, runs on your laptop, documents never leave the machine). The
LangChain side is identical: you get an object that behaves like an LLM, and the
rest of the code does not care which one is behind it. That is the point of
LangChain's common interface - swapping models is a one-line change.

Parameter translation (notebook -> Ollama):
    DECODING_METHOD GREEDY  ->  temperature=0   (always pick the most likely next word)
    TEMPERATURE 0.5         ->  temperature     (higher = more random / "creative")
    MAX_NEW_TOKENS 256      ->  num_predict     (hard cap on answer length)
    MIN_NEW_TOKENS          ->  (no equivalent - Ollama cannot force a minimum length)

Gotcha in the notebook: it set GREEDY *and* TEMPERATURE 0.5. Under greedy decoding
temperature is ignored, so that 0.5 did nothing. Pick one idea and be consistent.

Analogy: temperature is a dice. 0 = always take the safest option (right for
facts and summaries). 1 = roll freely (brainstorming).
"""
import httpx
from langchain_ollama import ChatOllama

from . import config


def get_llm(model: str | None = None, temperature: float = 0.0, max_tokens: int | None = None) -> ChatOllama:
    """Build a chat model. `model=None` means "use OLLAMA_MODEL from the environment"."""
    return ChatOllama(
        model=model or config.chat_model(),
        base_url=config.ollama_host(),
        temperature=temperature,
        num_predict=max_tokens or config.max_new_tokens(),
        num_ctx=4096,  # context window (prompt + answer, in tokens). Ollama's default can be smaller.
    )


def list_models() -> list[str]:
    """Ask Ollama which models are installed (same list as `ollama list`).

    Embedding-only models are hidden: you cannot chat with them.
    """
    response = httpx.get(f"{config.ollama_host()}/api/tags", timeout=5)
    response.raise_for_status()
    names = [m["model"] for m in response.json().get("models", [])]
    return sorted(n for n in names if "embed" not in n.lower())


def explain_error(exc: Exception) -> str:
    """Turn a scary stack trace into a sentence a human can act on."""
    text = str(exc)
    low = text.lower()
    if isinstance(exc, (ConnectionError, httpx.ConnectError)) or "connect" in low:
        return f"Cannot reach Ollama at {config.ollama_host()}. Start the Ollama app, or run `ollama serve`."
    if "not found" in low:
        return (
            f"A model is not installed. Run `ollama pull {config.chat_model()}` "
            f"and `ollama pull {config.embed_model()}`."
        )
    return text or exc.__class__.__name__
