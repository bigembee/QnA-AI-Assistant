"""Embed the chunks and find the ones most similar to a question."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from app.ingest import Chunk

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "models"


class Embedder(Protocol):
    """Anything that turns text into vectors. Tests use a fake one."""

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...  # shape (n, dim)
    def embed_query(self, text: str) -> np.ndarray: ...            # shape (dim,)


class FastEmbedder:
    """The real embedding model. It downloads about 70 MB on first use."""

    def __init__(self, model_name: str = MODEL_NAME):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name, cache_dir=str(MODEL_CACHE))

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(texts)))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models embed questions slightly differently from passages.
        return np.array(list(self._model.query_embed([text])))[0]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, from -1 to 1; higher is more similar


def passage_text(chunk: Chunk) -> str:
    """The text we embed for a chunk. This is not the text we quote."""
    return f"{chunk.doc_title}: {chunk.heading}\n{chunk.text}"


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row (or a single vector) to length 1."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors, dtype=float), where=lengths != 0)


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        passage_vectors = self.embedder.embed_passages([passage_text(chunk) for chunk in chunks])
        self.matrix = normalize(np.asarray(passage_vectors, dtype=float))

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Return the top_k most similar chunks, best first."""
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")

        question_vector = normalize(np.asarray(self.embedder.embed_query(question), dtype=float))
        scores = self.matrix @ question_vector
        indexes = np.argsort(scores)[::-1][:top_k]  # slicing past the end is safe
        return [
            SearchResult(chunk=self.chunks[index], score=float(scores[index]))
            for index in indexes
        ]
