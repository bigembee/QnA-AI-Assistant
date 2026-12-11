"""Grade the assistant's answers against the expected facts and documents.

The outcomes are a first suggestion. Every answer is also reviewed by hand, and
any outcome that review disagrees with is recorded in data/outcome_overrides.csv.
"""

import re
from collections import Counter

OUTCOMES = (
    "correct",
    "partially_correct",
    "incorrect",
    "correct_refusal",
    "wrong_refusal",    # refused, but the answer was in the documents
    "missed_refusal",   # answered, but the documents do not contain it
)


def normalize_answer(text: str) -> str:
    """Lower-case, and turn the odd spaces and hyphens models use into plain ones."""
    text = text.replace(" ", " ").replace(" ", " ").replace("‑", "-")
    return " ".join(text.lower().split())


def format_citations(citations: list[dict]) -> str:
    """[{"doc_id": "04_x", "section": "4", ...}, ...] -> "04_x#4;05_y#3"."""
    formatted = []
    seen = set()
    for citation in citations:
        key = f"{citation['doc_id']}#{citation['section']}"
        if key not in seen:
            seen.add(key)
            formatted.append(key)
    return ";".join(formatted)


def judge(
    response: dict,
    fact_patterns: list[str],
    expected_docs: set[str],
) -> tuple[str, str]:
    """Suggest an outcome and a note for one API response.

    - fact_patterns: regexes a correct answer must match (see expected_answers.json).
      An empty list means the documents do not contain the answer.
    - expected_docs: doc_ids a correct answer must cite.

    Returns (outcome, notes). Notes may be empty for correct and correct_refusal;
    for every other outcome they must say what went wrong.
    """
    answer = normalize_answer(str(response.get("answer", "")))
    answered = bool(response.get("answered", False))

    if not fact_patterns:
        if not answered:
            return "correct_refusal", ""
        return "missed_refusal", "The answer was provided even though the documents contain no answer."

    if not answered:
        return "wrong_refusal", "The documents contain an answer, but the assistant refused."

    matched_patterns = [
        pattern for pattern in fact_patterns
        if re.search(pattern, answer)
    ]
    missing_patterns = [
        pattern for pattern in fact_patterns
        if not re.search(pattern, answer)
    ]

    cited_docs = {
        citation.get("doc_id")
        for citation in response.get("citations", [])
        if citation.get("doc_id")
    }
    missing_docs = expected_docs - cited_docs

    if not matched_patterns:
        return "incorrect", "None of the required facts matched the answer."
    if missing_patterns:
        missing_facts = ", ".join(missing_patterns)
        return "partially_correct", f"Missing facts: {missing_facts}"
    if missing_docs:
        return "partially_correct", f"Missing documents: {', '.join(sorted(missing_docs))}"
    return "correct", ""


def summarize(outcomes: list[str]) -> dict[str, int]:
    """Count each outcome, plus the totals the README needs."""
    unknown = set(outcomes) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"Unknown outcome: {sorted(unknown)[0]}")

    counts = Counter(outcomes)
    result = {name: counts[name] for name in OUTCOMES}
    result["total"] = len(outcomes)
    result["failures"] = sum(
        count for name, count in result.items()
        if name not in ("total", "failures", "correct", "correct_refusal")
    )
    return result
