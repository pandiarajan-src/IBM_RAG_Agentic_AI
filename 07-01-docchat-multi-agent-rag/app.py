"""The web page. Run:  uv run python app.py   then open http://127.0.0.1:7860

This file only handles the screen. All the thinking lives in the docchat/ folder.
"""
import os
from pathlib import Path

import gradio as gr

from docchat import config
from docchat.agents.verification_agent import format_report
from docchat.document_processor import file_hash, process_files
from docchat.llm import OllamaEmbedder, get_llm
from docchat.retriever import HybridRetriever
from docchat.workflow import AgentWorkflow

# name -> (question, files). Add your own here.
EXAMPLES = {
    "Green report: data centre efficiency": (
        "What was the PUE of the Singapore second facility in 2019 and 2022, "
        "and the average carbon-free energy in Asia Pacific in 2023?",
        ["greenfield_environment_report.md"],
    ),
    "Model report: coding results": (
        "Compare Aster-R with Birch-mini on all the coding benchmarks.",
        ["aster_model_report.md"],
    ),
    "Off-topic question (should be refused)": (
        "What is a good recipe for tomato soup?",
        ["greenfield_environment_report.md"],
    ),
}


def load_example(name):
    if not name:
        return None, ""
    question, files = EXAMPLES[name]
    return [str(config.SAMPLES_DIR / f) for f in files], question


def build_app(llm=None, embedder=None) -> gr.Blocks:
    """Create the page. Tests pass fake models in here."""
    llm = llm or get_llm()
    embedder = embedder or OllamaEmbedder()
    workflow = AgentWorkflow(llm)

    def answer(question, files, session):
        """Runs when you press Submit. `session` remembers this browser tab's index."""
        try:
            if not (question or "").strip():
                raise ValueError("Please type a question")
            if not files:
                raise ValueError("Please upload a document (or load an example)")

            # Re-index only when the documents changed.
            key = tuple(sorted(file_hash(Path(f)) for f in files))
            if session.get("key") != key:
                session = {"key": key, "retriever": HybridRetriever(process_files(files), embedder)}

            result = workflow.run(question, session["retriever"])

            report = format_report(result["report"]) if result["report"] else "Not run (question refused)"
            sources = "\n\n".join(
                f"--- Passage {n} ---\n{c.text}" for n, c in enumerate(result["chunks"], start=1)
            )
            return result["draft"], report, "\n".join(result["trace"]), sources, session
        except Exception as error:     # show the problem on screen instead of a blank box
            message = f"Error: {error}"
            if "connect to ollama" in str(error).lower():
                message += "\nIs Ollama running? Open the Ollama app, then try again."
            return message, "", "", "", session

    # The page runs one question at a time (concurrency_limit=1), because the
    # workflow object holds the retriever of the question being answered.
    with gr.Blocks(title="DocChat", analytics_enabled=False) as demo:  # no usage statistics
        gr.Markdown(f"# DocChat: ask your documents\nAnswering with **{llm.name}**. "
                    "Upload PDF, DOCX, TXT or MD files, or load an example.")
        session = gr.State({})
        with gr.Row():
            with gr.Column():
                example = gr.Dropdown(list(EXAMPLES), value=None, label="Example")
                load_button = gr.Button("Load example")
                files = gr.File(label="Documents", file_count="multiple",
                                file_types=config.ALLOWED_TYPES, type="filepath")
                question = gr.Textbox(label="Question", lines=3)
                submit = gr.Button("Submit", variant="primary")
            with gr.Column():
                answer_box = gr.Textbox(label="Answer", lines=8)
                report_box = gr.Textbox(label="Verification report", lines=6)
                trace_box = gr.Textbox(label="What the agents did", lines=5)
        with gr.Accordion("Passages the agents read (check the answer against these)", open=False):
            sources_box = gr.Textbox(show_label=False, lines=20)

        load_button.click(load_example, example, [files, question])
        submit.click(answer, [question, files, session],
                     [answer_box, report_box, trace_box, sources_box, session],
                     concurrency_limit=1)
    return demo


if __name__ == "__main__":
    # 127.0.0.1 = only your own computer can open the page. share=False = no public
    # link: your documents are private. (Port 5000 is avoided because macOS
    # AirPlay uses it.)
    build_app().launch(
        server_name=os.getenv("APP_HOST", "127.0.0.1"),
        server_port=int(os.getenv("APP_PORT", "7860")),
        share=False,
        allowed_paths=[str(config.SAMPLES_DIR)],
        theme=gr.themes.Citrus(),
    )
