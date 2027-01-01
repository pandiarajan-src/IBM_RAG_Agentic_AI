"""STEP 4: The same agents, now connected by LangGraph.

    uv run python steps/step4_workflow.py
    uv run python steps/step4_workflow.py "your own question"

Prints the graph as a Mermaid diagram (paste it into https://mermaid.live or any
Markdown viewer) and then the path one question takes through it.
"""
import sys

import _bootstrap  # noqa: F401

from docchat import config
from docchat.agents.verification_agent import format_report
from docchat.document_processor import process_files
from docchat.llm import OllamaEmbedder, get_llm
from docchat.retriever import HybridRetriever
from docchat.workflow import AgentWorkflow

question = sys.argv[1] if len(sys.argv) > 1 else "Compare Aster-R with Birch-mini on coding benchmarks."

workflow = AgentWorkflow(get_llm())
print(workflow.graph.get_graph().draw_mermaid())

# Two documents at once: the retriever has to pick the right one.
chunks = process_files([config.SAMPLES_DIR / "greenfield_environment_report.md",
                        config.SAMPLES_DIR / "aster_model_report.md"])
result = workflow.run(question, HybridRetriever(chunks, OllamaEmbedder()))

print("Question:", question)
print("\nPath taken:", " -> ".join(result["trace"]))
print("\nAnswer:\n" + result["draft"])
if result["report"]:
    print("\n" + format_report(result["report"]))
