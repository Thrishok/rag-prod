"""Gradio chat UI.

    python app.py
    -> http://localhost:7860

Ingest a PDF first:

    python ingest.py data/sample_pdfs/report.pdf
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import gradio as gr

from config import settings
from rag import answer_question


def process_chat(question: str, history: Optional[list]) -> tuple:
    history = list(history or [])

    if not question.strip():
        return history, "", None

    try:
        result = answer_question(question)
    except Exception as exc:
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


def show_details(result: Optional[Dict[str, Any]]) -> str:
    if not result or not result.get("sources"):
        return "<p>No retrieval details yet.</p>"

    tokens = result.get("tokens", {})
    parts = [
        "<h4>Retrieval details</h4>",
        f"<p><strong>Chunks:</strong> {len(result['sources'])} &nbsp; "
        f"<strong>Tokens:</strong> {tokens.get('total', 0)} &nbsp; "
        f"<strong>Latency:</strong> {result.get('latency_ms', 0)} ms</p>",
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


with gr.Blocks(title="RAG Demo") as demo:
    gr.Markdown(
        """
        # Document Q&A

        **Pipeline:** PyMuPDF + OCR + table extraction + image descriptions → Pinecone → BGE embeddings → Groq

        Ingest a document first:

        ```bash
        python ingest.py data/sample_pdfs/your-file.pdf
        ```
        """
    )

    chatbot = gr.Chatbot(value=[], height=520, container=False)

    with gr.Row():
        question = gr.Textbox(
            label="Question",
            placeholder="Ask something about the ingested document...",
            lines=2,
            scale=8,
        )
        submit = gr.Button("Ask", variant="primary", scale=2)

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
