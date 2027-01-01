"""The only file that talks to AI models.

Analogy: a travel power adapter. The agents just call `llm.chat(prompt)` and do
not care whether the "socket" behind it is Ollama on your Mac or DeepSeek in the
cloud through OpenRouter.

There are two different kinds of model here:
  * a CHAT model reads a prompt and writes text           (gemma3, DeepSeek)
  * an EMBEDDING model turns text into a list of numbers  (nomic-embed-text)
"""
import json
import re

import ollama

from docchat import config


class OllamaLLM:
    """Chat model running locally on your machine."""

    def __init__(self, model: str = config.OLLAMA_MODEL):
        self.model = model
        self.name = f"ollama / {model} (local)"
        self.client = ollama.Client(host=config.OLLAMA_HOST)

    def chat(self, prompt: str, schema: dict | None = None) -> str:
        """Send one prompt and return the reply text.

        If `schema` (a JSON Schema) is given, Ollama FORCES the reply to be JSON
        of that shape. That is far more reliable than asking nicely.
        """
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            options={"temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX},  # 0 = no creativity
        )
        return response.message.content.strip()


class OpenRouterLLM:
    """Chat model in the cloud (DeepSeek by default), reached through OpenRouter."""

    def __init__(self, model: str = config.OPENROUTER_MODEL, client=None):
        if client is None:
            if not config.OPENROUTER_API_KEY:
                raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to .env or use LLM_PROVIDER=ollama.")
            from openai import OpenAI   # OpenRouter speaks the same API as OpenAI

            client = OpenAI(base_url=config.OPENROUTER_BASE_URL, api_key=config.OPENROUTER_API_KEY)
        self.client = client
        self.model = model
        self.name = f"openrouter / {model} (cloud)"

    def chat(self, prompt: str, schema: dict | None = None) -> str:
        extra = {}
        if schema is not None:
            # Not every provider can enforce a schema, so we ask for "some JSON"
            # and describe the shape we want inside the prompt.
            prompt += f"\n\nReply with JSON only, matching this JSON Schema:\n{json.dumps(schema)}"
            extra["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=4000,     # reasoning models spend tokens thinking before they answer
            **extra,
        )
        return (response.choices[0].message.content or "").strip()


class OllamaEmbedder:
    """Turns text into vectors (lists of numbers) with nomic-embed-text.

    Texts with similar MEANING get vectors that point in similar directions.

    nomic-embed-text was trained with a short task label in front of every text.
    Ollama does not add it for you, so we do. Documents and questions get
    different labels.
    """

    def __init__(self, model: str = config.EMBED_MODEL):
        self.model = model
        self.client = ollama.Client(host=config.OLLAMA_HOST)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 32):                      # small batches
            reply = self.client.embed(model=self.model, input=texts[start:start + 32])
            vectors.extend([list(v) for v in reply.embeddings])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"search_query: {text}"])[0]


def get_llm():
    """Pick the chat model according to the settings."""
    if config.LLM_PROVIDER == "openrouter":
        return OpenRouterLLM()
    if config.LLM_PROVIDER == "ollama":
        return OllamaLLM()
    raise ValueError(f"LLM_PROVIDER must be 'ollama' or 'openrouter', not {config.LLM_PROVIDER!r}")


def parse_json(text: str) -> dict | None:
    """Pull a JSON object out of a model reply. Returns None if there is none.

    Models sometimes wrap JSON in ```fences``` or add a sentence before it, so we
    take everything from the first '{' to the last '}'. Never assume a model
    behaved: always check.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
