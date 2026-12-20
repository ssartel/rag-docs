"""Search API: POST /search returns the chunks found for a question.

Mostly a debugging and evaluation tool: it shows what the answer step (stage 4) will get as
sources, and with "debug": true, why each chunk is there.
"""

from typing import Annotated

from fastapi import APIRouter, status
from pydantic import AfterValidator, BaseModel, Field

from rag_docs.api.dependencies import ConnectionDep, EmbedderDep, SettingsDep
from rag_docs.search.retriever import MethodResult, Retrieved, SearchMode, retrieve

router = APIRouter(prefix="/search", tags=["search"])

MAX_QUESTION_LENGTH = 2000
MAX_TOP_K = 50


def _visible_text(question: str) -> str:
    # PostgreSQL cannot store or compare text with NUL: reject it here with a 422, not
    # later with a database error. Blank questions are a 422 too, not an empty result.
    if "\x00" in question:
        msg = "the question contains a NUL character"
        raise ValueError(msg)
    question = question.strip()
    if not question:
        msg = "the question is empty"
        raise ValueError(msg)
    return question


class SearchIn(BaseModel):
    question: Annotated[str, Field(max_length=MAX_QUESTION_LENGTH), AfterValidator(_visible_text)]
    # None: SEARCH_TOP_K from the settings.
    top_k: Annotated[int | None, Field(ge=1, le=MAX_TOP_K)] = None
    mode: SearchMode = SearchMode.HYBRID
    debug: bool = False


class MethodOut(BaseModel):
    rank: int
    score: float


class DebugOut(BaseModel):
    """Why a chunk is in the results: its rank and score in each search method."""

    vector: MethodOut | None
    text: MethodOut | None


class ResultOut(BaseModel):
    chunk_id: int
    document_id: int
    source_name: str
    heading_path: list[str]
    page: int | None
    number: int
    text: str
    score: float
    debug: DebugOut | None = None

    @classmethod
    def of(cls, result: Retrieved, *, debug: bool) -> ResultOut:
        hit = result.hit
        return cls(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            source_name=hit.source_name,
            heading_path=list(hit.heading_path),
            page=hit.page,
            number=hit.number,
            text=hit.text,
            score=result.score,
            debug=DebugOut(vector=_method(result.vector), text=_method(result.text))
            if debug
            else None,
        )


class SearchOut(BaseModel):
    mode: SearchMode
    top_k: int
    results: list[ResultOut]


@router.post(
    "",
    responses={
        status.HTTP_502_BAD_GATEWAY: {"description": "The embeddings provider failed"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The database is unavailable"},
    },
)
def search(
    body: SearchIn, conn: ConnectionDep, embedder: EmbedderDep, settings: SettingsDep
) -> SearchOut:
    """Find the chunks for a question. The score means what the mode means: the cosine
    similarity for "vector", ts_rank for "text", the RRF score for "hybrid"."""
    top_k = settings.search_top_k if body.top_k is None else body.top_k
    results = retrieve(
        conn,
        embedder,
        body.question,
        mode=body.mode,
        top_k=top_k,
        candidates=settings.search_candidates,
        rrf_k=settings.rrf_k,
    )
    return SearchOut(
        mode=body.mode,
        top_k=top_k,
        results=[ResultOut.of(result, debug=body.debug) for result in results],
    )


def _method(result: MethodResult | None) -> MethodOut | None:
    return None if result is None else MethodOut(rank=result.rank, score=result.score)
