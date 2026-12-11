"""Run the 15 test questions against the running service and write results.csv.

Start the service first (python -m app.main), then:
    python -m scripts.evaluate [--url http://localhost:8000] [--delay 8]

Outcomes are suggested by app.evaluation.judge, then replaced by any manual
review recorded in data/outcome_overrides.csv.
"""

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.evaluation import OUTCOMES, format_citations, judge, summarize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results.csv"
COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def read_csv(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ask_api(base_url: str, question: str, timeout: float = 70.0) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{base_url}/ask",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def saved_response(row: dict) -> dict:
    """Rebuild an API response from a results.csv row (quotes are not stored)."""
    citations = []
    for value in filter(None, row["citations"].split(";")):
        doc_id, section = value.split("#")
        citations.append({"doc_id": doc_id, "section": section, "quote": ""})
    return {"answered": row["answered"] == "true", "answer": row["answer"], "citations": citations}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--delay", type=float, default=8.0, help="seconds between questions (Groq free-tier limits)")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="regrade the answers already in results.csv (after editing overrides) without calling the API",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    saved = {}
    if args.rescore:
        with RESULTS.open(encoding="utf-8", newline="") as f:
            saved = {row["id"]: row for row in csv.DictReader(f)}

    questions = read_csv("test_questions.csv")
    labels = {row["id"]: row["relevant"] for row in read_csv("retrieval_labels.csv")}
    facts = json.loads((DATA / "expected_answers.json").read_text(encoding="utf-8"))
    overrides = {row["id"]: row for row in read_csv("outcome_overrides.csv")}

    rows = []
    for i, item in enumerate(questions):
        qid = item["id"]
        expected_docs = {chunk.split("#")[0] for chunk in labels[qid].split(";") if chunk}

        started = time.monotonic()
        if args.rescore:
            status, body = 200, saved_response(saved[qid])
        else:
            if i:
                time.sleep(args.delay)
            status, body = ask_api(args.url, item["question"])
        seconds = time.monotonic() - started

        if status == 200:
            outcome, notes = judge(body, facts[qid], expected_docs)
        else:
            body = {"answered": False, "answer": "", "citations": []}
            outcome, notes = "incorrect", f"request failed with HTTP {status}"

        if qid in overrides:
            outcome = overrides[qid]["outcome"] or outcome
            notes = overrides[qid]["notes"] or notes
        if outcome not in OUTCOMES:
            raise ValueError(f"Q{qid}: unknown outcome {outcome!r} in outcome_overrides.csv")

        rows.append({
            "id": qid,
            "question": item["question"],
            "answered": str(body["answered"]).lower(),
            "answer": body["answer"],
            "citations": format_citations(body["citations"]),
            "outcome": outcome,
            "notes": notes,
        })
        print(f"Q{qid:<3} {outcome:<18} {seconds:5.1f}s  {body['answer'][:70]}")

    with RESULTS.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts = summarize([row["outcome"] for row in rows])
    print(f"\nWrote {RESULTS.name}")
    print(f"Correct answers:  {counts['correct']}")
    print(f"Correct refusals: {counts['correct_refusal']}")
    print(f"Failures:         {counts['failures']}  "
          + ", ".join(f"{name}={counts[name]}" for name in OUTCOMES[1:] if name != "correct_refusal" and counts[name]))


if __name__ == "__main__":
    main()
