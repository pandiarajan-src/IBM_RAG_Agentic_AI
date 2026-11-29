"""Step 5 - The finished bot: a Gradio front end over the retrieve-then-generate pipeline.

    uv run python app.py        then open http://localhost:7860
"""
from pathlib import Path

import gradio as gr

from icebreaker import config
from icebreaker.generate import explain_error, generate_icebreakers
from icebreaker.index import add_person, count_chunks, list_people
from icebreaker.profiles import ProfileError, load_profile_dir, parse_profile

SAMPLES = Path(__file__).parent / "sample_profiles"
EXAMPLE_BACKGROUND = "I'm a software engineer who runs on weekends and plays a bit of piano. Recently started learning ML."


def people_rows() -> list[list]:
    return [[p] for p in list_people()]


def dropdown(selected: str | None = None) -> gr.Dropdown:
    people = list_people()
    return gr.Dropdown(choices=people, value=selected if selected in people else (people[0] if people else None))


def refresh():
    """Runs when the page opens: fill the dropdown and the table from ChromaDB."""
    return dropdown(), people_rows()


def format_sources(sources) -> str:
    return "\n".join(f"[{i}] {s.person} - {s.section} (similarity {s.score:.2f})\n> {s.text[:200]}" for i, s in enumerate(sources, 1))


def generate(person: str, focus: str, my_background: str, k: int):
    """Called by the Generate button: retrieve this person's chunks, ask Ollama, show openers + sources."""
    if not person:
        raise gr.Error("Pick a person first (add profiles on the Profiles tab).")
    try:
        result = generate_icebreakers(person, focus, my_background, int(k))
    except Exception as exc:  # noqa: BLE001 - show a toast instead of a stack trace
        raise gr.Error(explain_error(exc)) from exc
    return result.text, format_sources(result.sources)


def add_profile(name: str, text: str):
    """Called by the Add button: parse the pasted text, embed it, store it."""
    try:
        docs = parse_profile(text or "", name=(name or "").strip() or None)
        n = add_person(docs)
    except ProfileError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(explain_error(exc)) from exc
    person = docs[0].metadata["person"]
    return f"Added **{person}** ({n} chunks).", people_rows(), dropdown(person)


def load_samples():
    try:
        lines = [f"- {docs[0].metadata['person']}: {add_person(docs)} chunks" for docs in load_profile_dir(SAMPLES)]
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(explain_error(exc)) from exc
    return "Loaded the sample attendees:\n" + "\n".join(lines), people_rows(), dropdown()


with gr.Blocks(title="AI Icebreaker Bot") as demo:
    gr.Markdown(
        "# AI Icebreaker Bot\n"
        f"Pick someone you are about to meet; Ollama (`{config.ollama_model()}`) writes openers using only what their "
        f"profile says. Embeddings run locally in Ollama (`{config.embed_model()}`), vectors live in ChromaDB."
    )

    with gr.Tab("Icebreakers"):
        person = gr.Dropdown(choices=[], label="Who are you meeting?")
        focus = gr.Textbox(label="Focus (optional)", placeholder="e.g. hobbies, their startup, conference talks")
        background = gr.Textbox(label="About you (optional, finds common ground)", lines=3,
                                placeholder=EXAMPLE_BACKGROUND)
        k = gr.Slider(1, 8, value=config.top_k(), step=1, label="Profile chunks to retrieve (k)")
        go = gr.Button("Generate icebreakers", variant="primary")
        openers = gr.Markdown(label="Icebreakers")
        with gr.Accordion("Sources: the chunks Ollama was given", open=False):
            sources = gr.Markdown()
        go.click(generate, inputs=[person, focus, background, k], outputs=[openers, sources], api_name="generate")

    with gr.Tab("Profiles"):
        gr.Markdown(
            "Add people to the index. Only paste profiles you have the right to use: the text is sent to "
            "Ollama when openers are generated. Format: `Name:` / `Headline:` lines, then sections like "
            "`Interests:`. Plain free text also works if you fill in the name box."
        )
        sample_btn = gr.Button("Load sample attendees")
        name_box = gr.Textbox(label="Name (optional if the text has a 'Name:' line)")
        text_box = gr.Textbox(label="Profile text", lines=8)
        add_btn = gr.Button("Add profile", variant="primary")
        status = gr.Markdown()
        table = gr.Dataframe(headers=["People in the index"], value=[], interactive=False)
        sample_btn.click(load_samples, outputs=[status, table, person], api_name="load_samples")
        add_btn.click(add_profile, inputs=[name_box, text_box], outputs=[status, table, person], api_name="add_profile")

    demo.load(refresh, outputs=[person, table])

if __name__ == "__main__":
    demo.launch()
