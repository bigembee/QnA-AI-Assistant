"""Talks to the LLM. Everything Groq-specific lives here, so it is easy to swap."""

import json
import os
from typing import Protocol

DEFAULT_MODEL = "openai/gpt-oss-120b"

# The exact JSON shape the model must return. "strict" makes Groq enforce it.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "section": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["doc_id", "section", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answered", "answer", "citations"],
    "additionalProperties": False,
}


class LLMError(Exception):
    """The model could not give a usable reply. The API turns this into a 500."""


class LLM(Protocol):
    def complete_json(self, system: str, user: str) -> dict: ...


class GroqLLM:
    def __init__(self, model: str | None = None, timeout: float = 25.0):
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set; copy .env.example to .env and add your key")
        self.model = model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
        # Stay well inside the contract's 60-second limit, including retries.
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=1)

    def complete_json(self, system: str, user: str) -> dict:
        import groq

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "policy_answer", "schema": ANSWER_SCHEMA, "strict": True},
                },
                temperature=0,
            )
        except groq.APIError as error:
            raise LLMError(f"LLM request failed: {error}") from error

        content = response.choices[0].message.content
        try:
            return json.loads(content or "")
        except json.JSONDecodeError as error:
            raise LLMError("LLM returned invalid JSON") from error
