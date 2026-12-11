"""Ask one question from the terminal and print the JSON response.

Run: python -m scripts.ask "How much paternity leave do I get?"
"""

import json
import sys
from dataclasses import asdict

from dotenv import load_dotenv

from app.answer import answer_question
from app.ingest import load_policies
from app.llm import GroqLLM
from app.retrieval import FastEmbedder, Retriever


def main(question: str) -> None:
    # The Windows console defaults to cp1252, which cannot print characters such
    # as the narrow no-break space (U+202F) that models put inside numbers.
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    retriever = Retriever(load_policies(), FastEmbedder())
    response = answer_question(question, retriever, GroqLLM())
    print(json.dumps(asdict(response), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "How much paternity leave do I get?")
