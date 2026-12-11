"""Measure retrieval on the 15 test questions.

Run: python -m scripts.eval_retrieval
"""

import csv
from pathlib import Path
from statistics import mean

from app.ingest import load_policies
from app.metrics import all_found_at_k, recall_at_k, reciprocal_rank
from app.retrieval import FastEmbedder, Retriever

DATA = Path(__file__).resolve().parent.parent / "data"
K_VALUES = [1, 2, 3, 4, 5, 6, 8, 10]


def read_rows(name: str) -> dict[str, str]:
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    return {row[0]: row[1] for row in rows}


def chunk_id(result) -> str:
    return f"{result.chunk.doc_id}#{result.chunk.section}"


def main() -> None:
    questions = read_rows("test_questions.csv")
    labels = {qid: set(filter(None, value.split(";"))) for qid, value in read_rows("retrieval_labels.csv").items()}
    retriever = Retriever(load_policies(), FastEmbedder())

    answerable, unanswerable = [], []
    for qid, question in questions.items():
        results = retriever.search(question, top_k=len(retriever.chunks))
        ranked = [chunk_id(r) for r in results]
        top_score = results[0].score
        if labels[qid]:
            answerable.append((qid, ranked, labels[qid], top_score))
        else:
            unanswerable.append((qid, top_score))

    print(f"Answerable questions: {len(answerable)}\n")
    print(f"{'k':>3}  {'mean recall':>11}  {'all found':>9}")
    for k in K_VALUES:
        recall = mean(recall_at_k(ranked, relevant, k) for _, ranked, relevant, _ in answerable)
        found = sum(all_found_at_k(ranked, relevant, k) for _, ranked, relevant, _ in answerable)
        print(f"{k:>3}  {recall:>11.3f}  {found:>6}/{len(answerable)}")

    mrr = mean(reciprocal_rank(ranked, relevant) for _, ranked, relevant, _ in answerable)
    print(f"\nMean reciprocal rank: {mrr:.3f}")

    print("\nRank of each relevant chunk (1 is best):")
    for qid, ranked, relevant, _ in answerable:
        ranks = ", ".join(f"{c} at {ranked.index(c) + 1}" for c in sorted(relevant))
        print(f"  Q{qid:<3} {ranks}")

    print("\nTop score per question (can a cutoff separate these?):")
    print("  answerable:  ", " ".join(f"Q{q}={s:.3f}" for q, _, _, s in sorted(answerable, key=lambda x: x[3])))
    print("  unanswerable:", " ".join(f"Q{q}={s:.3f}" for q, s in sorted(unanswerable, key=lambda x: x[1])))


if __name__ == "__main__":
    main()
