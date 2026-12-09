"""Show the Q&A turns stored in Pinecone.

    python logs.py        # last 10
    python logs.py 50     # last 50

Chat logs live in the "chat-logs" namespace of the same Pinecone index, so
they survive Space restarts and are readable from anywhere with the API key.
"""

from __future__ import annotations

import argparse

from store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description="Show recent chat turns.")
    parser.add_argument("limit", nargs="?", type=int, default=10, help="how many turns")
    args = parser.parse_args()

    logs = Store().recent_logs(args.limit)
    if not logs:
        print("No chat logs yet.")
        return

    for entry in logs:
        answer = " ".join(str(entry.get("answer", "")).split())
        print(f"[{entry.get('timestamp')}] {entry.get('question')}")
        print(f"  {answer[:300]}{'...' if len(answer) > 300 else ''}")
        print(
            f"  pages: {entry.get('pages')}  "
            f"latency: {entry.get('latency_ms')} ms  "
            f"tokens: {entry.get('total_tokens')}"
        )
        print()


if __name__ == "__main__":
    main()
