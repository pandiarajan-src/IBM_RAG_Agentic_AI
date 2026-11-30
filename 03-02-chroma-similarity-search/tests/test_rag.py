from rag_next_step import build_prompt


def test_prompt_contains_question_and_every_hit():
    hits = [{"id": "food_1", "text": "pure honey", "distance": 0.1},
            {"id": "food_2", "text": "whole wheat bread", "distance": 0.2}]
    prompt = build_prompt("What goes on toast?", hits)
    assert "What goes on toast?" in prompt
    assert "- pure honey" in prompt and "- whole wheat bread" in prompt
    assert "ONLY" in prompt  # the grounding rule that limits hallucination
