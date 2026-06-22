"""
main.py — Interactive CLI loop for the BookExpert Document Q&A Bot.

Usage:
    python -m src.main
    # or from the project root:
    python src/main.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.query import query_rag_pipeline
from src.config import TOP_K

BANNER = r"""
╔══════════════════════════════════════════════════════════╗
║           📚  BookExpert — Document Q&A Bot             ║
║       Powered by Gemini + ChromaDB (RAG Pipeline)       ║
╚══════════════════════════════════════════════════════════╝

Type your question and press Enter.
Commands:  :quit  — exit   |   :help  — show tips
"""


def print_result(result: dict) -> None:
    print("\n" + "─" * 60)
    print("💬  ANSWER\n")
    print(result["answer"])
    print("\n📎  SOURCES CONSULTED")
    for cite in result["citations"]:
        print(f"    • {cite}")
    print("─" * 60 + "\n")


def show_help() -> None:
    print("""
Tips for better results:
  • Ask specific, focused questions.
  • Include the document name if you know which file contains the answer.
  • Use ":quit" to exit at any time.
""")


def main() -> None:
    print(BANNER)

    while True:
        try:
            user_input = input("🔍  Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in (":quit", ":exit", ":q"):
            print("Goodbye! 👋")
            break

        if user_input.lower() == ":help":
            show_help()
            continue

        print(f"\n⏳  Retrieving top-{TOP_K} relevant chunks and generating answer …\n")

        try:
            result = query_rag_pipeline(user_input)
            print_result(result)
        except FileNotFoundError as exc:
            print(f"\n[ERROR] {exc}\n")
        except Exception as exc:
            print(f"\n[ERROR] Unexpected error: {exc}\n")


if __name__ == "__main__":
    main()
