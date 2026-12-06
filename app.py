"""Entry point for Hugging Face Spaces.

This file is the main entry point for the Gradio UI on HF Spaces.
The file must be named `app.py` and placed at the root of the repo
for Hugging Face Spaces to automatically detect it.

Usage on HF Spaces:
    1. Add GROQ_API_KEY to the Space's Secrets
    2. Upload a PDF to data/sample_pdfs/ or use the public dataset
    3. HF Spaces will automatically run this file

Run locally:
    python app.py
"""

import os
import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent))

from src.ui.app import demo

if __name__ == "__main__":
    # Create log directory if needed
    log_dir = os.getenv("LOG_DIR", "/app/logs")
    os.makedirs(log_dir, exist_ok=True)

    # Launch the Gradio app
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        enable_queue=True,
    )