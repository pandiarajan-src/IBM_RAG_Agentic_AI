"""Step 4 - The full RAG loop: retrieve this person's chunks, then ask Ollama. Needs Ollama running.

    uv run python step4_icebreakers.py "Marcus Okafor" "running and music"
"""
import sys

from icebreaker.generate import explain_error, generate_icebreakers

person = sys.argv[1] if len(sys.argv) > 1 else "Marcus Okafor"
focus = " ".join(sys.argv[2:])

try:
    result = generate_icebreakers(person, focus)
    print("=== THE PROMPT SENT TO OLLAMA (that is all RAG is) ===\n")
    print(result.prompt)
    print("\n=== OLLAMA'S ICEBREAKERS ===\n")
    print(result.text)
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"ERROR: {explain_error(exc)}")
