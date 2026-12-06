"""Gradio UI for the RAG application.

Built for Hugging Face Spaces (free hosting with Gradio integration).
Run locally with: python -m src.ui.app

Usage:
    1. Set GROQ_API_KEY in .env
    2. Ensure Chroma DB has been ingested (run scripts/ingest_pdf.py first)
    3. python -m src.ui.app
    4. Navigate to http://localhost:7860
"""

from __future__ import annotations

import os
import time
import json
import uuid
import logging
from typing import List, Dict, Any, Optional

import gradio as gr

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

SHOW_RETRIEVAL_INSPECTOR = True  # Toggle to show/hide chunk inspection


# ------------------------------------------------------------------
# RAG pipeline imports
# ------------------------------------------------------------------

from ..rag.config import settings
from ..rag.core.embeddings import get_embedding
from ..rag.core.vector_store import ChromaVectorStore
from ..rag.core.retrieval import (
    augment_with_reranker,
    RetrievalResult,
    simple_keyword_match_score,
    convert_distance_to_similarity,
)
from ..rag.core.llm import call_llm
from ..rag.observability.logging import (
    log_chat_turn,
    log_retrieval_metrics,
    log_api_call,
)


def process_chat(
    question: str,
    history: List[List[str]],
) -> tuple:
    """Process a chat message and update the conversation history.

    Returns:
        (updated_history, chatbot_output, state_for_details)
    """
    if not question.strip():
        return history, "", None

    start_time = time.time()
    run_id = str(uuid.uuid4())

    # --- 1. Embed the question ---
    try:
        question_embedding = get_embedding(question)
    except Exception as e:
        logger.exception("Embedding failed")
        history = history or []
        history.append({"role": "assistant", "content": f"Error: Embedding failed - {str(e)}"})
        return history, "", None

    # --- 2. Retrieve from Chroma ---
    try:
        store = ChromaVectorStore(persist_path=settings.chroma_path)

        # Semantic search
        sem_results = store.semantic_search(
            query_embedding=question_embedding,
            n_results=settings.top_k * 2,
            where=None,
        )

        # Convert to RetrievalResult objects
        ids = sem_results.get("ids", [[]])[0] or []
        docs = sem_results.get("documents", [[]])[0] or []
        metas = sem_results.get("metadatas", [[]])[0] or []
        dists = sem_results.get("distances", [[]])[0] or []

        results = []
        for i in range(len(ids)):
            chunk_id = str(ids[i])
            doc = docs[i] if i < len(docs) else ""
            meta = metas[i] if i < len(metas) else {}
            dist = dists[i] if i < len(dists) else 2.0

            semantic_score = convert_distance_to_similarity(dist)
            keyword_score = simple_keyword_match_score(question, doc)

            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    document=doc,
                    metadata=meta,
                    semantic_score=semantic_score,
                    keyword_score=keyword_score,
                )
            )

        # Filter and sort by fused score
        filtered = [r for r in results if r.metadata.get("has_tables") is not True]
        alpha = 0.7
        for r in filtered:
            fused = alpha * r.semantic_score + (1 - alpha) * r.keyword_score
            r.keyword_score = fused

        filtered.sort(key=lambda x: x.keyword_score, reverse=True)

        # Rerank
        reranked = augment_with_reranker(filtered, question, top_k=settings.top_k)

    except Exception as e:
        logger.exception("Retrieval failed")
        history = history or []
        history.append({"role": "assistant", "content": f"Error: Retrieval failed - {str(e)}"})
        return history, "", None

    # --- 3. Build prompt ---
    context_chunks = reranked[:5]
    context_parts = []
    citations = []

    for i, r in enumerate(context_chunks, start=1):
        text = r.document[:1000]
        context_parts.append(f"[Source {i}] {text}")

        citations.append({
            "source": f"chunk_{i}",
            "text": text[:200] + ("..." if len(text) > 200 else ""),
        })

    context = "\n\n".join(context_parts)

    prompt = f"""Answer the user's question based ONLY on the context below.

Context:
{context}

Question: {question}

Instructions:
- Answer directly using only the context provided.
- If the answer is not in the context, say "I don't have that information in the provided documents."
- Provide a concise answer (2-3 sentences max).
- Cite sources using [Source N] notation.

Answer:"""

    # --- 4. Call LLM ---
    try:
        answer, token_usage, latency_ms = call_llm(
            prompt=prompt,
            model=settings.groq_model_name,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )
    except Exception as e:
        logger.exception("LLM generation failed")
        history = history or []
        history.append({"role": "assistant", "content": f"Error: LLM failed - {str(e)}"})
        return history, "", None

    total_latency = int((time.time() - start_time) * 1000)

    # --- 5. Log ---
    log_chat_turn(
        run_id=run_id,
        session_id="",
        question=question,
        answer=answer,
        model=settings.groq_model_name,
        total_tokens=sum(token_usage.values()) if token_usage else 0,
        prompt_tokens=token_usage.get("prompt", 0),
        completion_tokens=token_usage.get("completion", 0),
        latency_ms=total_latency,
        retrieval_count=len(reranked),
        cost_usd=None,
        extra={"citations": citations},
    )

    log_retrieval_metrics(
        run_id=run_id,
        session_id="",
        question=question,
        retrieved_chunks=len(reranked),
        reranked_chunks=len(reranked),
        fusion_alpha=0.7,
        top_k=settings.top_k,
        embedding_model=settings.embedding_model_name,
        timestamp=None,
    )

    if token_usage:
        log_api_call(
            run_id=run_id,
            session_id="",
            service="groq",
            model=settings.groq_model_name,
            endpoint="/chat/completions",
            tokens_used=sum(token_usage.values()),
            latency_ms=total_latency,
            cost_usd=None,
        )

    # --- 6. Build response ---
    citation_md = ""
    if citations:
        citation_md = "\n\n---\n\n**Sources:**\n\n"
        for i, c in enumerate(citations, 1):
            source = c["source"]
            text = c["text"]
            citation_md += f"**{source}**\n`{text}`\n\n"

    tokens_info = ""
    if token_usage:
        total = sum(token_usage.values())
        prompt_t = token_usage.get("prompt", 0)
        completion = token_usage.get("completion", 0)
        tokens_info = f" | Tokens: {total} (prompt: {prompt_t}, completion: {completion}) | Latency: {total_latency}ms"

    full_response = answer + citation_md + tokens_info

    #history.append([question, full_response])  
    history = history or []
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": full_response})

    state = {
        "citations": citations,
        "run_id": run_id,
        "question": question,
        "retrieval_count": len(reranked),
    }

    return history, "", state


def show_retrieval_inspector(state: Optional[Dict[str, Any]]) -> str:
    """Show the retrieval inspector panel with detailed chunk info."""
    if not state or not state.get("citations"):
        return "<p>No retrieval details available.</p>"

    citations = state.get("citations", [])

    html_parts = ["<h4>🔍 Retrieval Inspector</h4>"]
    html_parts.append(f"<p><strong>Question:</strong> {state.get('question', '')}</p>")
    html_parts.append(f"<p><strong>Citations retrieved:</strong> {len(citations)}</p>")
    html_parts.append("<hr>")

    for i, c in enumerate(citations, 1):
        html_parts.append(f"<div style='margin-bottom: 1em; padding: 0.5em; border-left: 3px solid #007bff;'>")
        html_parts.append(f"<strong>{c['source']}</strong><br>")
        html_parts.append(f"<pre>{c['text']}</pre>")
        html_parts.append("</div>")

    return "\n".join(html_parts)


# ------------------------------------------------------------------
# Build the interface
# ------------------------------------------------------------------

with gr.Blocks(title="RAG Chat Demo") as demo:
    gr.Markdown(
        """
        # 🤖 Free-Tier RAG Chat Demo

        **Architecture:** Chroma DB (local embeddings BAAI/bge-small-en-v1.5) + Groq LLM (free tier)

        Ask questions about the ingested documents!

        ---

        > **Setup required:**
        > 1. Set `GROQ_API_KEY` in `.env` or environment
        > 2. Run `python scripts/ingest_pdf.py data/sample_pdfs/sample.pdf` first
        """
    )

    # --- Chatbot ---
    chatbot = gr.Chatbot(
        value=[],
        height=500,
        container=False,
    )

    # --- Input form ---
    with gr.Row():
        with gr.Column(scale=8):
            question = gr.Textbox(
                label="Question",
                placeholder="What information would you like to know?",
                lines=2,
            )
        with gr.Column(scale=2):
            submit_btn = gr.Button("Ask", variant="primary")

    # --- Retrieval Inspector (expandable) ---
    if SHOW_RETRIEVAL_INSPECTOR:
        with gr.Accordion("🔍 Retrieval Details (Inspect chunks & scores)", open=False):
            retrieval_panel = gr.HTML(label="Details")

    # --- State ---
    details_state = gr.State(None)

    # --- Events ---
    submit_btn.click(
        fn=process_chat,
        inputs=[question, chatbot],
        outputs=[chatbot, question, details_state],
    )

    details_state.change(
        fn=show_retrieval_inspector,
        inputs=[details_state],
        outputs=[retrieval_panel],
    )


# ------------------------------------------------------------------
# Launch
# ------------------------------------------------------------------

if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )