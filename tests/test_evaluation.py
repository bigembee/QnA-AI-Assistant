import pytest

from app.evaluation import OUTCOMES, format_citations, judge, normalize_answer, summarize

HOTEL = {"doc_id": "04_business_travel_policy", "section": "4", "quote": "..."}
APPROVAL = {"doc_id": "05_expense_reimbursement_policy", "section": "3", "quote": "..."}
FACTS_11 = ["80,000", "line manager", "finance"]
DOCS_11 = {"04_business_travel_policy", "05_expense_reimbursement_policy"}


def answered(answer, citations):
    return {"answered": True, "answer": answer, "citations": citations}


REFUSED = {"answered": False, "answer": "The policy documents do not contain information about this.", "citations": []}


def test_normalize_answer():
    assert normalize_answer("NGN 80,000 PER‑night\n ok") == "ngn 80,000 per-night ok"


def test_format_citations():
    assert format_citations([HOTEL, APPROVAL, HOTEL]) == "04_business_travel_policy#4;05_expense_reimbursement_policy#3"
    assert format_citations([]) == ""


def test_correct_refusal():
    assert judge(REFUSED, [], set())[0] == "correct_refusal"


def test_missed_refusal_has_a_note():
    outcome, notes = judge(answered("Yes, dogs are welcome.", [HOTEL]), [], set())
    assert outcome == "missed_refusal" and notes


def test_wrong_refusal_has_a_note():
    outcome, notes = judge(REFUSED, FACTS_11, DOCS_11)
    assert outcome == "wrong_refusal" and notes


def test_correct():
    response = answered("Yes, under NGN 80,000. Your Line Manager and Finance approve it.", [HOTEL, APPROVAL])
    assert judge(response, FACTS_11, DOCS_11) == ("correct", "")


def test_missing_fact_is_partial_and_named():
    response = answered("Yes, under NGN 80,000. Your line manager approves it.", [HOTEL, APPROVAL])
    outcome, notes = judge(response, FACTS_11, DOCS_11)
    assert outcome == "partially_correct"
    assert "finance" in notes


def test_missing_document_is_partial_and_named():
    response = answered("Yes, under NGN 80,000. Line manager and Finance approve it.", [HOTEL])
    outcome, notes = judge(response, FACTS_11, DOCS_11)
    assert outcome == "partially_correct"
    assert "05_expense_reimbursement_policy" in notes


def test_no_fact_matches_is_incorrect():
    outcome, notes = judge(answered("You may stay anywhere.", [HOTEL]), FACTS_11, DOCS_11)
    assert outcome == "incorrect" and notes


def test_patterns_are_regexes():
    response = answered("You get ten working days.", [HOTEL])
    assert judge(response, [r"\b(10|ten)\b"], {"04_business_travel_policy"})[0] == "correct"
    response = answered("You get 100 working days.", [HOTEL])
    assert judge(response, [r"\b(10|ten)\b"], {"04_business_travel_policy"})[0] == "incorrect"


def test_summarize():
    counts = summarize(["correct", "correct", "correct_refusal", "wrong_refusal", "partially_correct"])
    assert set(OUTCOMES) <= set(counts)
    assert counts["correct"] == 2
    assert counts["correct_refusal"] == 1
    assert counts["incorrect"] == 0
    assert counts["total"] == 5
    assert counts["failures"] == 2


def test_summarize_rejects_unknown_outcome():
    with pytest.raises(ValueError):
        summarize(["corect"])
