"""Three agents, three jobs.

An "agent" here is simply: one clear role + one prompt + one model call.
Analogy: a newsroom. The editor decides if the story is ours to cover, the
reporter writes it, and the fact checker refuses to print what has no source.
"""


def format_context(chunks) -> str:
    """Number the chunks so that prompts (and humans) can point at them."""
    return "\n\n".join(f"--- Passage {n} ---\n{c.text}" for n, c in enumerate(chunks, start=1))
