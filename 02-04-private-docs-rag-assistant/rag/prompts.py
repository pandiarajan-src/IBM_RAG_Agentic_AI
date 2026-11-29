"""Every prompt the system sends to the LLM, in one file.

Analogy: the script an actor receives. The model is the actor, the prompt is the
script - change the script and the same actor gives a different performance.
Keeping prompts together makes them easy to read, test and improve.

Placeholders like {context} are filled in by LangChain at run time.
"""
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------------
# 1. NAIVE prompt  (notebook: the first RetrievalQA demo)
#    No rule about "what to do when the answer is missing". Used on purpose in
#    Step 4 to SHOW the hallucination problem: ask about something not in the
#    document and the model happily invents an answer.
# ---------------------------------------------------------------------------------
NAIVE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Use the context to answer the question."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

# ---------------------------------------------------------------------------------
# 2. GROUNDED prompt  (notebook: "Using prompt template")
#    "Grounded" = every claim must come from the supplied text. The magic is the
#    explicit escape hatch: if the answer is missing, say so. Without an escape
#    hatch, models feel pressure to answer anyway.
#    NOTE: the phrase "Use ONLY" is also what our test simulator looks for.
# ---------------------------------------------------------------------------------
GROUNDED_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about a company's private documents.\n"
            "Use ONLY the numbered context passages below to answer.\n"
            "If the answer is not in the passages, reply exactly: "
            "I don't know - the loaded documents do not say.\n"
            "Never make up an answer. Be concise. "
            "Mention passage numbers like [1] when you rely on them.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

# ---------------------------------------------------------------------------------
# 3. CONDENSE prompt  (notebook: "Make the conversation have memory")
#    Follow-up questions such as "What can't I do in it?" make no sense alone -
#    "it" is lost. We ask the LLM to rewrite the follow-up into a STANDALONE
#    question using the chat history; that rewritten question is what we search with.
# ---------------------------------------------------------------------------------
CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and a follow-up question, rewrite the follow-up as a "
            "standalone question that makes sense without the history. Replace words like "
            "'it', 'that' or 'they' with what they refer to. If the question is already "
            "standalone, return it unchanged. Output ONLY the question, nothing else.",
        ),
        ("human", "Chat history:\n{history}\n\nFollow-up question: {question}\n\nStandalone question:"),
    ]
)

# ---------------------------------------------------------------------------------
# 4 + 5. MAP and REDUCE prompts  (notebook: "Can you summarize the document for me?")
#    Summarising needs the WHOLE document, not the top-k most similar chunks.
#    So we use "map-reduce": summarise each chunk (MAP), then merge the mini
#    summaries into one (REDUCE).
#    Analogy: a team of interns each summarise one chapter; a manager merges the notes.
# ---------------------------------------------------------------------------------
MAP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You summarise one excerpt of a longer document. Write 2-4 short bullet points "
            "covering only facts stated in the excerpt. Do not add anything else.",
        ),
        ("human", "Excerpt:\n{text}"),
    ]
)

REDUCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You combine partial summaries of one document into a single summary. "
            "Merge duplicates and keep every policy or topic that appears. "
            "Write one short introductory sentence, then concise bullet points.",
        ),
        ("human", "Partial summaries:\n{summaries}"),
    ]
)

# Shown when somebody asks a question before any document is loaded.
NOT_LOADED = "No documents are loaded yet. Add a document first, then ask again."
