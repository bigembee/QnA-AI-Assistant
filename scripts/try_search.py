"""Print the top matches for each test question to inspect retrieval by eye.

Run: python -m scripts.try_search [top_k]
"""

import csv
import sys
from pathlib import Path

from app.ingest import load_policies
from app.retrieval import FastEmbedder, Retriever

QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "test_questions.csv"


def main(top_k: int) -> None:
    retriever = Retriever(load_policies(), FastEmbedder())
    with QUESTIONS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            print(f"\n{row['id']}. {row['question']}")
            for result in retriever.search(row["question"], top_k=top_k):
                c = result.chunk
                print(f"   {result.score:.3f}  {c.doc_id}#{c.section}  {c.heading}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
