"""Entry point for running the Gradio UI.

Usage:
    python -m src          # Run Gradio UI on HF Spaces
    python -m src --api-host 0.0.0.0 --api-port 7860  # Run with custom API URL
"""

import os
import sys
from pathlib import Path

# Ensure current directory and src are in path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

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