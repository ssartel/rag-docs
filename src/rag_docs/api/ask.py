"""Ask API: POST /ask answers a question from the documents, with verified citations.

A refusal is a normal answer, not an HTTP error: "answerable" is false and "outcome" says
why. The same goes for a reply of the model that could not be read (outcome "failed"): the
request was fine and the service did its work, the warnings say what went wrong. HTTP errors
are left for a wrong request (422), a provider that failed (502) and the database (503).
"""

from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from rag_docs.answering.citations import CheckedCitation
from rag_docs.answering.service import Answer, Outcome, answer_question
from rag_docs.api.dependencies import ChatModelDep, ConnectDep, EmbedderDep, SettingsDep
from rag_docs.api.fields import Question
from rag_docs.search.retriever import Retrieved, SearchMode, retrieve

router = APIRouter(prefix="/ask", tags=["ask"])

# Lower than for /search: every chunk goes into the prompt, and its tokens are paid for.
MAX_TOP_K = 20


class AskIn(BaseModel):
    question: Question
    # How many chunks the model gets as sources. None: SEARCH_TOP_K from the settings.
    top_k: Annotated[int | None, Field(ge=1, le=MAX_TOP_K)] = None


class CitationOut(BaseModel):
    """A quote and the place it comes from. verified: the quote is really there.

    source is the id the model knew the chunk by; the warnings refer to it.
    """

    source: str
    document_id: int
    source_name: str
    heading_path: list[str]
    page: int | None
    chunk_id: int
    quote: str
    verified: bool

    @classmethod
    def of(cls, citation: CheckedCitation) -> CitationOut:
        hit = citation.source.hit
        return cls(
            source=citation.source.id,
            document_id=hit.document_id,
            source_name=hit.source_name,
            heading_path=list(hit.heading_path),
            page=hit.page,
            chunk_id=hit.chunk_id,
            quote=citation.quote,
            verified=citation.verified,
        )


class UsageOut(BaseModel):
    """What the answer cost. The tokens are null if the provider did not report them."""

    llm_calls: int
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    elapsed_ms: int


class AskOut(BaseModel):
    outcome: Outcome
    answerable: bool
    answer: str
    citations: list[CitationOut]
    warnings: list[str]
    # The highest cosine similarity of a found chunk: ANSWER_MIN_SIMILARITY is compared to it.
    best_similarity: float | None
    # null when the question was refused without asking a model.
    model: str | None
    usage: UsageOut

    @classmethod
    def of(cls, answer: Answer, *, model: str) -> AskOut:
        tokens = answer.usage
        return cls(
            outcome=answer.outcome,
            answerable=answer.answerable,
            answer=answer.text,
            citations=[CitationOut.of(citation) for citation in answer.citations],
            warnings=list(answer.warnings),
            best_similarity=answer.best_similarity,
            model=model if answer.llm_calls else None,
            usage=UsageOut(
                llm_calls=answer.llm_calls,
                prompt_tokens=None if tokens is None else tokens.prompt_tokens,
                completion_tokens=None if tokens is None else tokens.completion_tokens,
                total_tokens=None if tokens is None else tokens.total_tokens,
                elapsed_ms=answer.elapsed_ms,
            ),
        )


@router.post(
    "",
    responses={
        status.HTTP_502_BAD_GATEWAY: {"description": "The model provider failed"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The database is unavailable"},
    },
)
def ask(
    body: AskIn,
    connect: ConnectDep,
    embedder: EmbedderDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> AskOut:
    """Answer a question from the documents. Every citation says whether its quote was found
    in the source; a question the documents do not answer gets "answerable": false."""

    def search(question: str) -> Sequence[Retrieved]:
        # The connection goes back to the pool before the model is asked: a reply takes
        # seconds, and ten waiting questions would otherwise block the whole pool.
        with connect() as conn:
            return retrieve(
                conn,
                embedder,
                question,
                mode=SearchMode.HYBRID,
                top_k=settings.search_top_k if body.top_k is None else body.top_k,
                candidates=settings.search_candidates,
                rrf_k=settings.rrf_k,
            )

    answer = answer_question(
        body.question,
        search=search,
        chat_model=chat_model,
        min_similarity=settings.answer_min_similarity,
    )
    return AskOut.of(answer, model=chat_model.model)
