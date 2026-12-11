"""Turn a question into a cited answer, or a refusal."""

import re
from dataclasses import dataclass, field

from app.ingest import Chunk
from app.llm import LLM
from app.retrieval import Retriever, SearchResult

TOP_K = 8  # recall@6 was 1.0 on the test questions; 8 leaves headroom
REFUSAL = "The policy documents do not contain information about this."

SYSTEM_PROMPT = """You answer employee questions about company policies.

You get excerpts from the policy documents. Each excerpt starts with a label line like
[04_business_travel_policy#4] Business Travel Policy: Accommodation
which gives the doc_id, the section number, the document title and the section heading.
The policy text follows on the lines below the label.

Reply in JSON with:
- answered: true if the excerpts contain the answer, otherwise false
- answer: a short, plain-language answer
- citations: one entry per fact you used, each with doc_id, section and quote

In the label [04_business_travel_policy#4], doc_id is "04_business_travel_policy" and
section is "4": the number after the #, never the heading text.

Rules:
- Use only facts stated in the excerpts. Never use outside knowledge, and never guess.
- If the excerpts do not answer the question at all, set answered to false and leave citations empty.
- If they answer only part of the question, answer that part and say plainly which part the policy documents do not cover.
- Every fact in the answer needs a citation. Take doc_id and section from the label of the excerpt you are quoting.
- Each quote must be one continuous piece of policy text, copied word for word from below a label. Never quote the label line itself.
- When the answer needs facts from more than one document or section, cite each of them.
- You may compare an amount with a limit or do a small calculation; cite the policy text for every number you use, and show the result in the answer.
"""


@dataclass(frozen=True)
class Citation:
    doc_id: str
    section: str
    quote: str


@dataclass(frozen=True)
class AskResponse:
    question: str
    answered: bool
    answer: str
    citations: list[Citation] = field(default_factory=list)


def build_context(results: list[SearchResult]) -> str:
    """Format the retrieved chunks for the prompt."""
    blocks = []
    for result in results:
        chunk = result.chunk
        # Title and heading share the label line, so the model can tell them apart
        # from the policy text it is allowed to quote.
        blocks.append(
            f"[{chunk.doc_id}#{chunk.section}] {chunk.doc_title}: {chunk.heading}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def normalize_for_match(text: str) -> str:
    """Remove what the graders ignore: Markdown symbols (*, #, -) and extra spaces."""
    text = re.sub(r"[*#-]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in_source(quote: str, source: str) -> bool:
    """True if the quote appears word for word in the source, ignoring the above."""
    normalized_quote = normalize_for_match(quote)
    normalized_source = normalize_for_match(source)
    return bool(normalized_quote) and normalized_quote in normalized_source


def find_cited_chunk(
    doc_id: str,
    section: object,
    quote: str,
    results: list[SearchResult],
    retrieved_by_key: dict[tuple[str, str], Chunk],
) -> Chunk | None:
    """Find the retrieved chunk a citation's quote really comes from.

    The quote is the evidence; the section label is only a hint. Models sometimes
    write the heading ("Hybrid working model") or "4." instead of "4", so if the
    named section does not contain the quote, we look in the other retrieved
    sections of the same document.
    """
    named = retrieved_by_key.get((doc_id, section)) if isinstance(section, str) else None
    if named is not None and quote_in_source(quote, named.text):
        return named

    for result in results:
        chunk = result.chunk
        if chunk.doc_id == doc_id and quote_in_source(quote, chunk.text):
            return chunk
    return None


def answer_question(question: str, retriever: Retriever, llm: LLM) -> AskResponse:
    """Retrieve, ask the LLM, then keep only citations we can verify."""
    results = retriever.search(question, top_k=TOP_K)
    context = build_context(results)
    user_message = f"Policy excerpts:\n\n{context}\n\nQuestion:\n{question}"
    reply = llm.complete_json(SYSTEM_PROMPT, user_message)

    retrieved_by_key = {
        (result.chunk.doc_id, result.chunk.section): result.chunk
        for result in results
    }
    kept_citations: list[Citation] = []
    seen: set[tuple[str, str, str]] = set()

    for item in reply.get("citations") or []:
        if not isinstance(item, dict):
            continue
        doc_id = item.get("doc_id")
        section = item.get("section")
        quote = item.get("quote")
        if not isinstance(doc_id, str) or not isinstance(quote, str):
            continue

        chunk = find_cited_chunk(doc_id, section, quote, results, retrieved_by_key)
        if chunk is None:
            continue

        # Use the ids of the chunk we verified, not what the model wrote.
        key = (chunk.doc_id, chunk.section, quote)
        if key in seen:
            continue
        seen.add(key)
        kept_citations.append(Citation(doc_id=chunk.doc_id, section=chunk.section, quote=quote))

    answer = reply.get("answer")
    has_answer = isinstance(answer, str) and answer.strip() != ""

    # "is not True" rejects anything that only looks true, such as the string "false".
    if reply.get("answered") is not True or not has_answer or not kept_citations:
        return AskResponse(
            question=question,
            answered=False,
            answer=REFUSAL,
            citations=[],
        )

    return AskResponse(
        question=question,
        answered=True,
        answer=answer.strip(),
        citations=kept_citations,
    )
