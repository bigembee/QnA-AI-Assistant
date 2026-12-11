"""The REST API from API_CONTRACT.md.

Start it with: python -m app.main
"""

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.answer import answer_question
from app.ingest import load_policies
from app.llm import LLM, GroqLLM, LLMError
from app.retrieval import Retriever

logger = logging.getLogger("policy_assistant")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


def create_app(retriever: Retriever | None = None, llm: LLM | None = None) -> FastAPI:
    """Build the app. Tests pass fakes; the real service builds the real parts at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model and the documents once, not on every request.
        app.state.retriever = retriever or _build_retriever()
        app.state.llm = llm or GroqLLM()
        yield

    app = FastAPI(title="Company Policy Q&A Assistant", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if not errors:
            return JSONResponse(status_code=422, content={"error": "Invalid request"})

        first = errors[0]
        # "loc" is a path such as ("body", "question"); keep only the field names.
        # For invalid JSON it is ("body", 1), where 1 is a character position.
        field_path = ".".join(
            part for part in first.get("loc", ()) if isinstance(part, str) and part != "body"
        )
        message = f"{field_path}: {first['msg']}" if field_path else first["msg"]
        return JSONResponse(status_code=422, content={"error": message})

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unexpected API error")
        return JSONResponse(
            status_code=500,
            content={"error": "An unexpected error occurred."},
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> JSONResponse:
        try:
            response = answer_question(
                body.question,
                request.app.state.retriever,
                request.app.state.llm,
            )
        except LLMError:
            # The details (status code, provider message) go to the log only.
            logger.exception("LLM call failed")
            return JSONResponse(
                status_code=500,
                content={"error": "The language model is unavailable. Please try again later."},
            )
        return JSONResponse(content=asdict(response))

    return app


def _build_retriever() -> Retriever:
    from app.retrieval import FastEmbedder

    return Retriever(load_policies(), FastEmbedder())


if __name__ == "__main__":
    import uvicorn

    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
