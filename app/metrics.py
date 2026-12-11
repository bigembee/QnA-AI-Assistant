"""Numbers that say how good retrieval is.

Chunks are identified by "doc_id#section" strings, the same format results.csv uses.
`retrieved` is ranked best first. `relevant` is the set of chunks that hold the answer.
"""



def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant chunks that appear in the first k retrieved."""
    _check_k(k)
    if not relevant:
        raise ValueError("relevant must contain at least one chunk")
    found = len(relevant.intersection(retrieved[:k]))
    return found / len(relevant)


def all_found_at_k(retrieved: list[str], relevant: set[str], k: int) -> bool:
    """True only if every relevant chunk is in the first k retrieved."""
    _check_k(k)
    return relevant.issubset(retrieved[:k])


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / position of the first relevant chunk (1 for first, 0.5 for second, ...).

    Return 0.0 if no relevant chunk was retrieved.
    """
    for position, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0
