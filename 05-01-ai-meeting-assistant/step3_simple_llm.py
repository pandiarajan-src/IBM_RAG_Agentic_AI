"""
STEP 3 - Talk to a local LLM (Ollama + gemma3:4b) through LangChain.
(Replaces "Integrating LLM using IBM watsonx Granite" from the original lab.)

CONCEPT / ANALOGY
  Ollama is a *tiny private library-and-librarian that lives on your laptop*.
  It stores the model files and answers questions at http://localhost:11434.
  Nothing leaves your Mac: no cloud, no API key, no project id, no cost.
  LangChain's `ChatOllama` is the phone you use to call that librarian.

  The same librarian also owns a second skill: EMBEDDINGS (nomic-embed-text).
  An embedding turns a sentence into a list of numbers (its "GPS coordinates
  in meaning-space"): sentences with similar meaning land close together.
  The meeting assistant itself does not need embeddings, but Part B shows them
  because the original lab imported an embeddings class and your later labs
  (search, RAG) are built on them.

BEFORE YOU RUN (once)
  ollama serve                  # only if the Ollama menu-bar app is not already running
  ollama pull gemma3:4b
  ollama pull nomic-embed-text

RUN
  uv run python step3_simple_llm.py
"""
import math

from langchain_ollama import ChatOllama, OllamaEmbeddings

# ---------------------------------------------------------------------------
# PART A - generate text
# ---------------------------------------------------------------------------
# The notebook's `parameters` dictionary, translated to Ollama's names:
#   DECODING_METHOD "sample"  -> implied: Ollama samples whenever temperature > 0
#   MAX_NEW_TOKENS 512        -> num_predict   (longest answer, in tokens = word pieces)
#   MIN_NEW_TOKENS 1          -> (no Ollama equivalent; the notebook value is 1 anyway)
#   TEMPERATURE 0.5           -> temperature   (0 = very predictable, 1+ = creative)
#   TOP_K 50                  -> top_k         (only pick among the 50 likeliest next tokens)
#   TOP_P 1                   -> top_p         (1 = do not cut the tail by probability)
parameters = {
    "temperature": 0.5,
    "num_predict": 512,
    "top_k": 50,
    "top_p": 1.0,
}

model_id = "gemma3:4b"          # which model Ollama should load

# base_url defaults to http://localhost:11434 - where Ollama listens.
llm = ChatOllama(model=model_id, **parameters)

# .invoke() = "ask one question, wait for the full answer".
# A chat model returns a message object; the words are in `.content`.
response = llm.invoke("How to read a book effectively?")
print(response.content)

# ---------------------------------------------------------------------------
# PART B - embeddings with nomic-embed-text
# ---------------------------------------------------------------------------
embedder = OllamaEmbeddings(model="nomic-embed-text")

# Each sentence becomes a list of 768 numbers.
a = embedder.embed_query("The team agreed to ship the login page on Friday.")
b = embedder.embed_query("We decided the sign-in screen goes live at the end of the week.")
c = embedder.embed_query("Bananas are rich in potassium.")


def cosine(x, y):
    """1.0 = same direction (same meaning), near 0 = unrelated."""
    dot = sum(i * j for i, j in zip(x, y))
    return dot / (math.sqrt(sum(i * i for i in x)) * math.sqrt(sum(j * j for j in y)))


print("\nNumbers per sentence:", len(a))
print("login vs sign-in (similar meaning):", round(cosine(a, b), 3))   # high
print("login vs bananas (unrelated)      :", round(cosine(a, c), 3))   # lower
