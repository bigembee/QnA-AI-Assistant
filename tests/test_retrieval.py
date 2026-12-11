import numpy as np
import pytest

from app.ingest import Chunk
from app.retrieval import Retriever, normalize, passage_text


def make_chunk(section: str, heading: str, text: str) -> Chunk:
    return Chunk("doc", "Travel Policy", section, heading, text)


CHUNKS = [
    make_chunk("1", "Hotels", "hotel"),
    make_chunk("2", "Flights", "flight"),
    make_chunk("3", "Meals", "meal"),
]


class FakeEmbedder:
    """Maps a keyword to a fixed vector so the tests know the right answer."""

    VECTORS = {"hotel": [1, 0, 0], "flight": [0, 3, 0], "meal": [0, 0, 1]}

    def embed_passages(self, texts):
        return np.array([self._vector(t) for t in texts], dtype=float)

    def embed_query(self, text):
        return np.array(self._vector(text), dtype=float)

    def _vector(self, text):
        return sum(np.array(v) for word, v in self.VECTORS.items() if word in text.lower())


def test_passage_text_includes_context():
    text = passage_text(make_chunk("4", "Accommodation", "Max NGN 80,000."))
    for part in ["Travel Policy", "Accommodation", "Max NGN 80,000."]:
        assert part in text


def test_normalize_gives_unit_length_rows():
    rows = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(rows, [[0.6, 0.8], [0.0, 1.0]])


def test_normalize_single_vector():
    assert np.allclose(normalize(np.array([0.0, 5.0])), [0.0, 1.0])


def test_matrix_has_one_unit_row_per_chunk():
    retriever = Retriever(CHUNKS, FakeEmbedder())
    assert retriever.matrix.shape == (3, 3)
    assert np.allclose(np.linalg.norm(retriever.matrix, axis=1), 1.0)


def test_best_match_comes_first():
    results = Retriever(CHUNKS, FakeEmbedder()).search("Where can I book a flight?", top_k=3)
    assert [r.chunk.heading for r in results][0] == "Flights"
    assert results[0].score == pytest.approx(1.0)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_scores_are_cosine_similarity():
    # The query points halfway between "hotel" and "meal": cos(45 degrees) for both.
    results = Retriever(CHUNKS, FakeEmbedder()).search("hotel and meal", top_k=3)
    assert results[0].score == pytest.approx(1 / np.sqrt(2))
    assert results[1].score == pytest.approx(1 / np.sqrt(2))
    assert results[2].score == pytest.approx(0.0)


def test_top_k_limits_results():
    assert len(Retriever(CHUNKS, FakeEmbedder()).search("meal", top_k=2)) == 2


def test_top_k_larger_than_index_returns_everything():
    assert len(Retriever(CHUNKS, FakeEmbedder()).search("meal", top_k=10)) == 3


@pytest.mark.parametrize("bad_top_k", [0, -1])
def test_top_k_below_one_is_rejected(bad_top_k):
    with pytest.raises(ValueError):
        Retriever(CHUNKS, FakeEmbedder()).search("meal", top_k=bad_top_k)
