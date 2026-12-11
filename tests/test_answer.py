import numpy as np
import pytest

from app.answer import (
    REFUSAL,
    SYSTEM_PROMPT,
    answer_question,
    build_context,
    normalize_for_match,
    quote_in_source,
)
from app.ingest import Chunk
from app.retrieval import Retriever, SearchResult

HOTELS = Chunk(
    "04_business_travel_policy", "Business Travel Policy", "4", "Accommodation",
    "- Domestic hotels: maximum **NGN 80,000 per night**.\n- International hotels: maximum **USD 180 per night**.",
)
APPROVALS = Chunk(
    "05_expense_reimbursement_policy", "Expense Reimbursement Policy", "3", "Approvals",
    "- Items up to NGN 50,000: line manager approval.\n- Items **above NGN 50,000**: line manager **and** Finance approval.",
)
GIFTS = Chunk(
    "09_code_of_conduct_gifts_policy", "Code of Conduct: Gifts and Hospitality", "2", "Gifts",
    "- Gifts with a value of up to **NGN 15,000** may be accepted without declaration.",
)


class OneVectorEmbedder:
    """Every text gets the same vector, so every chunk is retrieved."""

    def embed_passages(self, texts):
        return np.ones((len(texts), 2))

    def embed_query(self, text):
        return np.ones(2)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        return self.reply


def retriever(chunks=(HOTELS, APPROVALS)):
    return Retriever(list(chunks), OneVectorEmbedder())


def cite(chunk, quote):
    return {"doc_id": chunk.doc_id, "section": chunk.section, "quote": quote}


# --- the prompt and context ---

def test_context_labels_each_chunk_and_keeps_text():
    results = [SearchResult(HOTELS, 0.9), SearchResult(APPROVALS, 0.8)]
    context = build_context(results)
    assert "[04_business_travel_policy#4]" in context
    assert "[05_expense_reimbursement_policy#3]" in context
    assert HOTELS.text in context and APPROVALS.text in context
    assert context.index("#4]") < context.index("#3]")  # best first


# --- quote checking ---

def test_normalize_drops_markdown_and_extra_spaces():
    assert normalize_for_match("- Domestic  hotels:\n **NGN 80,000** ## ") == "Domestic hotels: NGN 80,000"


@pytest.mark.parametrize("quote", [
    "Domestic hotels: maximum **NGN 80,000 per night**.",
    "Domestic hotels: maximum NGN 80,000 per night.",
    "maximum   NGN 80,000",
])
def test_quote_found(quote):
    assert quote_in_source(quote, HOTELS.text)


@pytest.mark.parametrize("quote", [
    "Domestic hotels: maximum NGN 90,000 per night.",  # changed number
    "domestic hotels: maximum NGN 80,000",              # changed case
    "",                                                 # empty
    "  ** ",                                            # only symbols
])
def test_quote_not_found(quote):
    assert not quote_in_source(quote, HOTELS.text)


# --- the full flow, with a fake LLM ---

def test_valid_answer_keeps_its_citations():
    llm = FakeLLM({
        "answered": True,
        "answer": "Yes, the limit is NGN 80,000. Line manager and Finance must approve.",
        "citations": [
            cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night."),
            cite(APPROVALS, "Items above NGN 50,000: line manager and Finance approval."),
        ],
    })
    response = answer_question("Is NGN 70,000 OK?", retriever(), llm)
    assert response.answered is True
    assert response.answer.startswith("Yes")
    assert [(c.doc_id, c.section) for c in response.citations] == [
        ("04_business_travel_policy", "4"),
        ("05_expense_reimbursement_policy", "3"),
    ]


def test_llm_sees_question_and_context():
    llm = FakeLLM({"answered": False, "answer": "", "citations": []})
    answer_question("Hotel limit?", retriever(), llm)
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert "Hotel limit?" in user and "[04_business_travel_policy#4]" in user


def test_invented_quote_is_dropped():
    llm = FakeLLM({
        "answered": True,
        "answer": "The limit is NGN 80,000.",
        "citations": [
            cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night."),
            cite(HOTELS, "Hotels must be booked by the Travel Desk."),
        ],
    })
    response = answer_question("Hotel limit?", retriever(), llm)
    assert [c.quote for c in response.citations] == ["Domestic hotels: maximum NGN 80,000 per night."]


def test_citation_of_unretrieved_chunk_is_dropped():
    llm = FakeLLM({
        "answered": True,
        "answer": "Up to NGN 15,000 without declaring it.",
        "citations": [cite(GIFTS, "Gifts with a value of up to NGN 15,000 may be accepted without declaration.")],
    })
    response = answer_question("Gift?", retriever(chunks=(HOTELS, APPROVALS)), llm)
    assert response.answered is False


PER_DIEM = Chunk(
    "04_business_travel_policy", "Business Travel Policy", "5", "Per diem (daily allowance)",
    "- Domestic travel: **NGN 30,000 per day**.",
)


@pytest.mark.parametrize("bad_section", ["Accommodation", "4.", "5", None])
def test_wrong_section_is_corrected_from_the_quote(bad_section):
    wrong = dict(cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night."), section=bad_section)
    llm = FakeLLM({"answered": True, "answer": "NGN 80,000.", "citations": [wrong]})
    response = answer_question("Hotel limit?", retriever(chunks=(PER_DIEM, HOTELS)), llm)
    assert [(c.doc_id, c.section) for c in response.citations] == [("04_business_travel_policy", "4")]


def test_quote_from_another_document_is_not_moved():
    # The quote exists, but in the expense policy, not the document the model named.
    wrong_doc = dict(cite(APPROVALS, "Items up to NGN 50,000: line manager approval."), doc_id=HOTELS.doc_id)
    llm = FakeLLM({"answered": True, "answer": "Line manager.", "citations": [wrong_doc]})
    assert answer_question("Who approves?", retriever(), llm).answered is False


def test_duplicate_citations_are_kept_once():
    quote = cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night.")
    llm = FakeLLM({"answered": True, "answer": "NGN 80,000.", "citations": [quote, quote]})
    assert len(answer_question("Hotel limit?", retriever(), llm).citations) == 1


def test_refusal_has_standard_answer_and_no_citations():
    llm = FakeLLM({
        "answered": False,
        "answer": "Probably 8%, as is common.",  # a guess must never reach the user
        "citations": [cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night.")],
    })
    question = "  What is the pension contribution?  "
    response = answer_question(question, retriever(), llm)
    assert response.question == question  # exactly as received
    assert response.answered is False
    assert response.answer == REFUSAL
    assert response.citations == []


def test_answer_without_citations_becomes_refusal():
    llm = FakeLLM({"answered": True, "answer": "You get 8%.", "citations": []})
    response = answer_question("Pension?", retriever(), llm)
    assert (response.answered, response.answer, response.citations) == (False, REFUSAL, [])


@pytest.mark.parametrize("looks_true", ["false", "true", 1, None])
def test_answered_must_be_the_boolean_true(looks_true):
    llm = FakeLLM({
        "answered": looks_true,
        "answer": "NGN 80,000.",
        "citations": [cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night.")],
    })
    assert answer_question("Hotel limit?", retriever(), llm).answered is False


@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_answer_becomes_refusal(empty):
    llm = FakeLLM({
        "answered": True,
        "answer": empty,
        "citations": [cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night.")],
    })
    assert answer_question("Hotel limit?", retriever(), llm).answer == REFUSAL


def test_malformed_citations_are_skipped():
    llm = FakeLLM({
        "answered": True,
        "answer": "NGN 80,000.",
        "citations": ["not a dict", {"doc_id": None}, cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night.")],
    })
    assert len(answer_question("Hotel limit?", retriever(), llm).citations) == 1


def test_context_label_line_holds_title_and_heading():
    context = build_context([SearchResult(HOTELS, 0.9)])
    assert context.splitlines()[0] == "[04_business_travel_policy#4] Business Travel Policy: Accommodation"
