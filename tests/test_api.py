"""Contract tests for API_CONTRACT.md, with no model and no network."""

import pytest
from fastapi.testclient import TestClient

from app.answer import REFUSAL
from app.ingest import Chunk
from app.llm import LLMError
from app.main import create_app
from app.retrieval import Retriever
from tests.test_answer import HOTELS, FakeLLM, OneVectorEmbedder, cite


class FailingLLM:
    def complete_json(self, system, user):
        raise LLMError("401 - {'message': 'Invalid API Key', 'code': 'invalid_api_key'}")


class BrokenRetriever:
    def search(self, question, top_k):
        raise RuntimeError("secret-token-123 exploded")


def client_with(llm=None, retriever=None):
    retriever = retriever or Retriever([HOTELS], OneVectorEmbedder())
    llm = llm or FakeLLM({
        "answered": True,
        "answer": "NGN 80,000 per night.",
        "citations": [cite(HOTELS, "Domestic hotels: maximum NGN 80,000 per night.")],
    })
    # raise_server_exceptions=False lets us see the 500 a real client would get.
    return TestClient(create_app(retriever=retriever, llm=llm), raise_server_exceptions=False)


def test_health():
    with client_with() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_answered_response_matches_contract():
    with client_with() as client:
        response = client.post("/ask", json={"question": "Hotel limit?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "question": "Hotel limit?",
        "answered": True,
        "answer": "NGN 80,000 per night.",
        "citations": [{
            "doc_id": "04_business_travel_policy",
            "section": "4",
            "quote": "Domestic hotels: maximum NGN 80,000 per night.",
        }],
    }


def test_refusal_response_matches_contract():
    llm = FakeLLM({"answered": False, "answer": "", "citations": []})
    with client_with(llm=llm) as client:
        response = client.post("/ask", json={"question": "Can I bring my dog?"})
    assert response.status_code == 200
    assert response.json() == {
        "question": "Can I bring my dog?",
        "answered": False,
        "answer": REFUSAL,
        "citations": [],
    }


def test_question_is_echoed_exactly():
    question = "  Hotel limit?\n"
    with client_with() as client:
        assert client.post("/ask", json={"question": question}).json()["question"] == question


def test_1000_characters_is_allowed():
    with client_with() as client:
        assert client.post("/ask", json={"question": "a" * 1000}).status_code == 200


@pytest.mark.parametrize("body", [
    {},                          # missing
    {"question": ""},            # empty
    {"question": "   \n "},      # only whitespace
    {"question": "a" * 1001},    # too long
    {"question": 42},            # not a string
    {"question": None},
])
def test_bad_question_is_422_with_error(body):
    with client_with() as client:
        response = client.post("/ask", json=body)
    assert response.status_code == 422
    assert set(response.json()) == {"error"}
    assert isinstance(response.json()["error"], str) and response.json()["error"]


def test_invalid_json_is_422_with_error():
    with client_with() as client:
        response = client.post("/ask", content="{not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"error": "JSON decode error"}


def test_llm_failure_is_500_not_a_refusal():
    with client_with(llm=FailingLLM()) as client:
        response = client.post("/ask", json={"question": "Hotel limit?"})
    assert response.status_code == 500
    assert set(response.json()) == {"error"}
    # The provider's own message stays in the log.
    assert "Invalid API Key" not in response.text and "401" not in response.text


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "a" * 1001}])
def test_validation_error_names_the_field(body):
    with client_with() as client:
        assert client.post("/ask", json=body).json()["error"].startswith("question: ")


def test_unexpected_error_is_500_without_details():
    with client_with(retriever=BrokenRetriever()) as client:
        response = client.post("/ask", json={"question": "Hotel limit?"})
    assert response.status_code == 500
    assert set(response.json()) == {"error"}
    assert "secret-token-123" not in response.text
