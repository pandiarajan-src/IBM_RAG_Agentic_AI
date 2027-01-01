"""Tests for the agents and the LangGraph routing, using a fake model."""
import json
from types import SimpleNamespace

from conftest import BAD_REPORT, GOOD_REPORT, FakeEmbedder, FakeLLM
from docchat import config
from docchat.agents.relevance_checker import RelevanceChecker
from docchat.agents.verification_agent import VerificationAgent
from docchat.document_processor import Chunk
from docchat.llm import OpenRouterLLM, parse_json
from docchat.workflow import OFF_TOPIC_MESSAGE, AgentWorkflow

CHUNKS = [Chunk("The PUE in 2022 was 1.17.", "r.md")]
CAN = json.dumps({"label": "CAN_ANSWER"})
NO = json.dumps({"label": "NO_MATCH"})


class StubRetriever:
    def retrieve(self, question):
        return CHUNKS


def run(*replies):
    llm = FakeLLM(*replies)
    return AgentWorkflow(llm).run("PUE in 2022?", StubRetriever()), llm


def test_good_answer_goes_straight_through():
    result, llm = run(CAN, "It was 1.17.", GOOD_REPORT)
    assert result["draft"] == "It was 1.17." and result["report"]["passed"]
    assert result["attempts"] == 1 and len(llm.prompts) == 3


def test_off_topic_question_is_refused_without_research():
    result, llm = run(NO)
    assert result["draft"] == OFF_TOPIC_MESSAGE
    assert len(llm.prompts) == 1 and not result["report"]


def test_failed_check_retries_with_feedback():
    result, llm = run(CAN, "It was 1.02.", BAD_REPORT, "It was 1.17.", GOOD_REPORT)
    assert result["attempts"] == 2 and result["report"]["passed"]
    assert "PUE was 1.02" in llm.prompts[3]          # the retry prompt explains the problem


def test_loop_stops_after_the_maximum_attempts():
    result, _ = run(CAN, "bad", BAD_REPORT, "still bad", BAD_REPORT)
    assert result["attempts"] == config.MAX_RESEARCH_ATTEMPTS
    assert not result["report"]["passed"]


def test_unreadable_replies_are_handled():
    assert RelevanceChecker(FakeLLM("no idea")).check("q", CHUNKS) == "PARTIAL"
    assert VerificationAgent(FakeLLM("looks fine!")).check("q", "a", CHUNKS)["passed"] is False


def test_no_passages_means_no_match_without_calling_the_model():
    assert RelevanceChecker(FakeLLM()).check("q", []) == "NO_MATCH"


def test_parse_json_tolerates_code_fences():
    assert parse_json('```json\n{"label": "PARTIAL"}\n```') == {"label": "PARTIAL"}
    assert parse_json("no json here") is None


def test_openrouter_asks_for_json_when_given_a_schema():
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        message = SimpleNamespace(content=' {"label": "PARTIAL"} ')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    reply = OpenRouterLLM("some/model", client=client).chat("hi", {"type": "object"})
    assert reply == '{"label": "PARTIAL"}'
    assert seen["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in seen["messages"][0]["content"]
