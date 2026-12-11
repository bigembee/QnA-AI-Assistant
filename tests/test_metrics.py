import pytest

from app.metrics import all_found_at_k, recall_at_k, reciprocal_rank

RANKED = ["a#1", "b#2", "c#3", "d#4"]


def test_recall_single_relevant():
    assert recall_at_k(RANKED, {"b#2"}, k=1) == 0.0
    assert recall_at_k(RANKED, {"b#2"}, k=2) == 1.0


def test_recall_counts_a_fraction():
    assert recall_at_k(RANKED, {"a#1", "d#4"}, k=3) == 0.5
    assert recall_at_k(RANKED, {"a#1", "d#4"}, k=4) == 1.0


def test_recall_ignores_items_past_the_list():
    assert recall_at_k(RANKED, {"z#9"}, k=10) == 0.0


def test_recall_rejects_empty_relevant():
    # A question with no answer in the documents has no recall to measure.
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), k=3)


def test_all_found():
    assert all_found_at_k(RANKED, {"a#1", "c#3"}, k=3) is True
    assert all_found_at_k(RANKED, {"a#1", "d#4"}, k=3) is False


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {"a#1"}) == 1.0
    assert reciprocal_rank(RANKED, {"c#3", "d#4"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"z#9"}) == 0.0


@pytest.mark.parametrize("bad_k", [0, -1])
def test_k_below_one_is_rejected(bad_k):
    with pytest.raises(ValueError):
        recall_at_k(RANKED, {"a#1"}, k=bad_k)
    with pytest.raises(ValueError):
        all_found_at_k(RANKED, {"a#1"}, k=bad_k)
