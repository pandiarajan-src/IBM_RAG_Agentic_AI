"""STEP 3: Meet the three agents one at a time (no graph yet).

    uv run python steps/step3_agents.py

We also feed the fact checker a deliberately WRONG answer to see it object.
"""
import _bootstrap  # noqa: F401

from docchat import config
from docchat.agents.relevance_checker import RelevanceChecker
from docchat.agents.research_agent import ResearchAgent
from docchat.agents.verification_agent import VerificationAgent, format_report
from docchat.document_processor import process_files
from docchat.llm import OllamaEmbedder, get_llm
from docchat.retriever import HybridRetriever

llm = get_llm()
print("Model:", llm.name)
chunks = process_files([config.SAMPLES_DIR / "greenfield_environment_report.md"])
retriever = HybridRetriever(chunks, OllamaEmbedder())

question = "What was the PUE of the Singapore second facility in 2022?"
passages = retriever.retrieve(question)

print("\n--- Agent 1: relevance checker ---")
checker = RelevanceChecker(llm)
print(question, "->", checker.check(question, passages))
off_topic = "Who won the football world cup?"
print(off_topic, "->", checker.check(off_topic, retriever.retrieve(off_topic)))

print("\n--- Agent 2: research agent ---")
answer = ResearchAgent(llm).generate(question, passages)
print(answer)

print("\n--- Agent 3: fact checker on the real answer ---")
verifier = VerificationAgent(llm)
print(format_report(verifier.check(question, answer, passages)))

print("\n--- Agent 3: fact checker on a WRONG answer ---")
wrong = "The PUE of the Singapore second facility in 2022 was 1.02."
print(format_report(verifier.check(question, wrong, passages)))
