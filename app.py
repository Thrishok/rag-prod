"""Gradio chat UI.

    python app.py
    -> http://localhost:7860

Ingest a PDF first:

    python ingest.py data/sample_pdfs/report.pdf
"""

from __future__ import annotations

from typing import Any

import gradio as gr

from config import settings
from rag import answer_question

# Financial documents are intimidating to open-ended users, so the UI offers
# a few questions the ingested report can actually answer.
SAMPLE_QUESTIONS = [
    "What did the FOMC decide about interest rates in 2023?",
    "How did inflation and the labor market change during 2023?",
    "What caused the March 2023 bank failures, and how did the Fed respond?",
    "What financial stability risks did the Fed monitor in 2023?",
    "What is the Fed's 2023 budget and what drives its costs?",
    "How are the fees for the Fed's payment services set?",
]

try:
    import spaces
except ImportError:  # the ZeroGPU runtime only exists on Hugging Face Spaces
    spaces = None
else:

    @spaces.GPU
    def _zerogpu_ping() -> None:
        """Never called. ZeroGPU will not boot an app without a @spaces.GPU function."""


def process_chat(question: str, history: list | None) -> tuple:
    history = list(history or [])

    if not question.strip():
        return history, "", None

    try:
        result = answer_question(question)
    except Exception as exc:  # noqa: BLE001
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": f"Error: {exc}"})
        return history, "", None

    response = result["answer"]

    if result["sources"]:
        response += "\n\n**Sources**\n"
        for source in result["sources"]:
            snippet = " ".join(source["text"].split())[:180]
            response += (
                f"- page {source['page_number']} "
                f"(similarity {source['similarity']:.2f}) — {snippet}...\n"
            )

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": response})
    return history, "", result


def show_details(result: dict[str, Any] | None) -> str:
    if not result or not result.get("sources"):
        return "<p>No retrieval details yet.</p>"

    tokens = result.get("tokens", {})
    parts = [
        "<h4>Retrieval details</h4>",
        (f"<p><strong>Chunks:</strong> {len(result['sources'])} &nbsp; "
        f"<strong>Tokens:</strong> {tokens.get('total', 0)} &nbsp; "
        f"<strong>Latency:</strong> {result.get('latency_ms', 0)} ms</p>"),
        "<hr>",
    ]

    for index, source in enumerate(result["sources"], start=1):
        text = source["text"]
        snippet = text[:700] + ("..." if len(text) > 700 else "")
        parts.append(
            "<div style='margin-bottom:1em;padding:0.6em;"
            "border-left:3px solid #2563eb;'>"
            f"<strong>#{index} · page {source['page_number']}</strong> "
            f"<span style='color:#666'>(similarity {source['similarity']:.3f})</span>"
            f"<pre style='white-space:pre-wrap'>{snippet}</pre>"
            "</div>"
        )

    return "\n".join(parts)


with gr.Blocks(title="Federal Reserve Annual Report Q&A") as demo:
    gr.Markdown(
        """
        # Federal Reserve Annual Report 2023 — Q&A

        Ask about the **Board of Governors' 2023 Annual Report to Congress**:
        monetary policy, financial stability, bank supervision, payment services,
        and consumer protection. Answers are grounded in the report and cite the
        pages they come from.

        <sub>Pipeline: PyMuPDF + OCR + table extraction + image descriptions → Pinecone → BGE embeddings → Groq</sub>
        """
    )

    chatbot = gr.Chatbot(value=[], height=520, container=False)

    with gr.Row():
        question = gr.Textbox(
            label="Question",
            placeholder="e.g. What did the FOMC decide about interest rates in 2023?",
            lines=2,
            scale=8,
        )
        submit = gr.Button("Ask", variant="primary", scale=2)

    gr.Examples(
        examples=[[sample] for sample in SAMPLE_QUESTIONS],
        inputs=[question],
        label="Try a sample question",
        examples_per_page=len(SAMPLE_QUESTIONS),
    )

    with gr.Accordion("Retrieval details", open=False):
        details = gr.HTML()

    state = gr.State(None)

    submit.click(process_chat, inputs=[question, chatbot], outputs=[chatbot, question, state])
    question.submit(process_chat, inputs=[question, chatbot], outputs=[chatbot, question, state])
    state.change(show_details, inputs=[state], outputs=[details])


if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name=settings.gradio_server_name,
        server_port=settings.gradio_server_port,
        share=False,
    )
