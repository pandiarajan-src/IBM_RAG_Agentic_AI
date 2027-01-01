"""The LangGraph workflow: who works after whom.

Analogy: a board game. Each NODE is a square where something happens, EDGES are
the arrows, and the STATE is the folder of notes passed from square to square.

    retrieve -> check_relevance --NO_MATCH--> refuse -> END
                       |
                       v
                    research <-------------+
                       |                   | failed, attempts left
                       v                   |
                     verify ---------------+
                       |
                       | passed, or out of attempts
                       v
                      END
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from docchat import config
from docchat.agents.relevance_checker import RelevanceChecker
from docchat.agents.research_agent import ResearchAgent
from docchat.agents.verification_agent import VerificationAgent

OFF_TOPIC_MESSAGE = (
    "This question is not covered by the uploaded document(s). "
    "Please ask something about their content."
)


class AgentState(TypedDict):
    """The shared notes. Each node reads what it needs and returns what it changed."""
    question: str
    chunks: list          # retrieved passages
    relevance: str        # CAN_ANSWER / PARTIAL / NO_MATCH
    draft: str            # current answer
    report: dict          # fact checker's findings
    attempts: int         # how many drafts were written
    trace: list           # plain-English log, shown in the UI so you can watch the agents


class AgentWorkflow:
    def __init__(self, llm):
        self.relevance_checker = RelevanceChecker(llm)
        self.researcher = ResearchAgent(llm)
        self.verifier = VerificationAgent(llm)
        self.retriever = None             # set for each question in run()
        self.graph = self._build_graph()  # build once, use many times

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("check_relevance", self._check_relevance)
        graph.add_node("refuse", self._refuse)
        graph.add_node("research", self._research)
        graph.add_node("verify", self._verify)

        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "check_relevance")
        # A CONDITIONAL edge: a function looks at the state and picks the next node.
        graph.add_conditional_edges("check_relevance", self._after_relevance, ["research", "refuse"])
        graph.add_edge("refuse", END)
        graph.add_edge("research", "verify")
        graph.add_conditional_edges("verify", self._after_verify, ["research", END])
        return graph.compile()

    # ---- nodes: each returns ONLY the keys it changes ---------------------
    def _retrieve(self, state: AgentState) -> dict:
        chunks = self.retriever.retrieve(state["question"])
        return {"chunks": chunks, "trace": state["trace"] + [f"Retrieved {len(chunks)} passages"]}

    def _check_relevance(self, state: AgentState) -> dict:
        label = self.relevance_checker.check(state["question"], state["chunks"])
        return {"relevance": label, "trace": state["trace"] + [f"Relevance check: {label}"]}

    def _refuse(self, state: AgentState) -> dict:
        return {"draft": OFF_TOPIC_MESSAGE, "trace": state["trace"] + ["Stopped: off topic"]}

    def _research(self, state: AgentState) -> dict:
        report = state["report"]
        problems = ""
        if report:  # this is a retry: collect what the fact checker disliked
            problems = "\n".join(report["unsupported_claims"] + report["contradictions"]) or \
                       "The answer was not clearly supported or did not address the question."
        draft = self.researcher.generate(state["question"], state["chunks"], state["draft"], problems)
        attempts = state["attempts"] + 1
        return {"draft": draft, "attempts": attempts,
                "trace": state["trace"] + [f"Research agent wrote draft {attempts}"]}

    def _verify(self, state: AgentState) -> dict:
        report = self.verifier.check(state["question"], state["draft"], state["chunks"])
        verdict = "passed" if report["passed"] else "failed"
        return {"report": report, "trace": state["trace"] + [f"Fact check {verdict}"]}

    # ---- decisions --------------------------------------------------------
    def _after_relevance(self, state: AgentState) -> str:
        return "refuse" if state["relevance"] == "NO_MATCH" else "research"

    def _after_verify(self, state: AgentState) -> str:
        if state["report"]["passed"] or state["attempts"] >= config.MAX_RESEARCH_ATTEMPTS:
            return END
        return "research"

    # ---- public entry point -----------------------------------------------
    def run(self, question: str, retriever) -> AgentState:
        self.retriever = retriever
        return self.graph.invoke(AgentState(
            question=question, chunks=[], relevance="", draft="", report={}, attempts=0, trace=[],
        ))
