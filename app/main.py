"""The web API. Interactive docs are at /docs."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastembed import TextEmbedding
from pydantic import BaseModel, StringConstraints
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from app import config
from app.llm import LLMError, make_llm
from app.rag import RAG

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the slow parts once at startup, not on every request.
    app.state.rag = RAG(
        TextEmbedding(config.EMBED_MODEL, cache_dir=config.EMBED_CACHE),
        QdrantClient(url=config.QDRANT_URL, timeout=30),
        make_llm(),
    )
    yield


app = FastAPI(title="Kubernetes Docs RAG", lifespan=lifespan)


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)
    ]


class SourceOut(BaseModel):
    number: int
    title: str
    url: str
    score: float
    cited: bool


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    model: str
    seconds: dict[str, float]


@app.get("/health")
def health() -> dict:
    """Is the process running? Docker uses this for its health check."""
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict:
    """Can we answer questions? This needs Qdrant with documents in it."""
    try:
        chunks = request.app.state.rag.qdrant.count(config.COLLECTION).count
    except ApiException as error:
        raise HTTPException(503, "Qdrant isn't reachable, or the docs aren't loaded.") from error
    if not chunks:
        raise HTTPException(503, "The docs aren't loaded. Run app.ingest first.")
    return {"status": "ready", "chunks": chunks}


# A plain "def" runs in a thread, so a slow answer doesn't block other requests.
@app.post("/ask")
def ask(body: AskRequest, request: Request) -> AskResponse:
    try:
        return AskResponse(**request.app.state.rag.ask(body.question))
    except ApiException as error:
        log.error("Search failed: %s", error)
        raise HTTPException(503, "Search is unavailable. Are the docs loaded?") from error
    except LLMError as error:
        log.error("Generation failed: %s", error)
        raise HTTPException(502, "The language model didn't answer. Check the logs.") from error
