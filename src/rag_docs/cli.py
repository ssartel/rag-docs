"""Command line: `rag-docs migrate`, `ingest FOLDER`, `search QUESTION`, `ask QUESTION` and
`eval QUESTIONS`.

Ingesting a folder works on the database directly, through the same ingest_document as the
API, so both give the same result for the same file: an upload after a folder ingest is
"unchanged", and the other way round. Searching uses the same retrieve as POST /search and
asking the same answer_question as POST /ask. The evaluation runs the search, or with
--answers the whole way to the answer, on a file of questions with known answers, and keeps
every report in a folder.
"""

import argparse
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import psycopg
from psycopg import Connection

from rag_docs.answering.evaluation import AnswerResult, evaluate_answers, format_answer_report
from rag_docs.answering.service import Answer, Outcome, answer_question
from rag_docs.chat import ChatError, OpenAIChatModel
from rag_docs.core.config import Settings, get_settings
from rag_docs.embeddings import Embedder, EmbeddingError, OpenAIEmbedder
from rag_docs.ingestion.errors import DocumentLoadError
from rag_docs.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_docs.ingestion.pipeline import IngestResult, ingest_document
from rag_docs.search.evaluation import (
    EvalQuestion,
    evaluate,
    format_report,
    load_questions,
    missing_sources,
)
from rag_docs.search.retriever import MethodResult, Retrieved, SearchMode, retrieve
from rag_docs.storage.documents import list_documents
from rag_docs.storage.schema import check_embedding_dimensions, migrate
from rag_docs.storage.search import SearchHit

_PREVIEW_LENGTH = 100
# Git-ignored: the reports are the history of one machine's runs, not a part of the code.
DEFAULT_REPORTS_DIR = Path("eval-reports")


@dataclass(frozen=True, slots=True)
class FileOutcome:
    """What happened to one file: a result, or the error that explains why it was skipped."""

    path: Path
    result: IngestResult | None = None
    error: str | None = None


def ingest_folder(
    conn: Connection,
    embedder: Embedder,
    folder: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
    force: bool = False,
) -> Iterator[FileOutcome]:
    """Ingest the supported files directly inside folder, in name order, one at a time.

    A file that cannot be read is reported and skipped: one broken file should not stop the
    others. An EmbeddingError is not caught: it means the provider or the settings are
    wrong, and every following file would fail the same way.
    """
    paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for path in paths:
        try:
            result = ingest_document(
                conn,
                embedder,
                source_name=path.name,
                data=path.read_bytes(),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                force=force,
            )
        except DocumentLoadError as error:
            yield FileOutcome(path, error=str(error))
        else:
            yield FileOutcome(path, result=result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-docs", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or upgrade the database schema")
    ingest = commands.add_parser("ingest", help="upload every .md, .txt and .pdf in a folder")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument(
        "--force",
        action="store_true",
        help="process files even if they are unchanged (after a change in the parsing code)",
    )
    search = commands.add_parser("search", help="show the chunks found for a question")
    search.add_argument("question")
    search.add_argument(
        "--mode", choices=[mode.value for mode in SearchMode], default=SearchMode.HYBRID.value
    )
    search.add_argument("--top-k", type=_positive_int, default=None, help="default: SEARCH_TOP_K")
    search.add_argument(
        "--debug", action="store_true", help="show the rank and score of each search method"
    )
    ask = commands.add_parser("ask", help="answer a question from the documents, with citations")
    ask.add_argument("question")
    ask.add_argument(
        "--top-k",
        type=_positive_int,
        default=None,
        help="chunks the model gets as sources; default: SEARCH_TOP_K",
    )
    evaluation = commands.add_parser(
        "eval", help="measure the search (or, with --answers, the answers) on a JSONL file"
    )
    evaluation.add_argument("questions", type=Path)
    evaluation.add_argument(
        "--top-k",
        type=_positive_int,
        default=None,
        help="chunks per question; default: SEARCH_TOP_K",
    )
    evaluation.add_argument(
        "--answers",
        action="store_true",
        help="ask the chat model every question and check the answers (paid requests)",
    )
    evaluation.add_argument(
        "--mode",
        dest="modes",
        action="append",
        choices=[mode.value for mode in SearchMode],
        help="evaluate only this search mode; repeat for several (default: all three)",
    )
    evaluation.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help=f"folder that keeps the report of every run (default: {DEFAULT_REPORTS_DIR})",
    )
    args = parser.parse_args(argv)
    if args.command in {"search", "ask"} and not args.question.strip():
        parser.error("the question is empty")
    questions: list[EvalQuestion] = []
    if args.command == "eval":
        try:
            questions = load_questions(args.questions)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.answers and args.modes:
            parser.error("--mode does not go with --answers: answers always use hybrid search")
        if not questions:
            parser.error(f"{args.questions} has no questions")
        # The search metrics need a known document; refusals can be checked without any.
        if not args.answers and not any(question.answerable for question in questions):
            parser.error(f"{args.questions} has no question with an expected_source")
        # Before the run: its requests are paid for, and the report must have a place to go.
        try:
            args.reports_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(f"cannot create the folder for the reports: {error}")

    settings = get_settings()
    with psycopg.connect(str(settings.database_url), autocommit=True) as conn:
        applied = migrate(conn)
        if applied:
            print(f"applied migrations: {', '.join(map(str, applied))}")
        if args.command == "migrate":
            return 0
        check_embedding_dimensions(conn, settings.embedding_dimensions)
        if args.command == "eval" and args.answers:
            return _evaluate_answers(
                conn, settings, questions, top_k=args.top_k, reports_dir=args.reports_dir
            )
        if args.command == "eval":
            modes = [SearchMode(mode) for mode in dict.fromkeys(args.modes or SearchMode)]
            return _evaluate(
                conn,
                settings,
                questions,
                modes=modes,
                top_k=args.top_k,
                reports_dir=args.reports_dir,
            )
        if args.command == "search":
            return _search(
                conn,
                settings,
                args.question,
                mode=SearchMode(args.mode),
                top_k=args.top_k,
                debug=args.debug,
            )
        if args.command == "ask":
            return _ask(conn, settings, args.question, top_k=args.top_k)
        return _ingest(conn, settings, args.folder, force=args.force)


def _ingest(conn: Connection, settings: Settings, folder: Path, *, force: bool) -> int:
    if not folder.is_dir():
        print(f"not a folder: {folder}", file=sys.stderr)
        return 2
    outcomes = ingest_folder(
        conn,
        OpenAIEmbedder.from_settings(settings),
        folder,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        force=force,
    )
    failed = 0
    try:
        for outcome in outcomes:
            if outcome.result is not None:
                document = outcome.result.document
                print(
                    f"{outcome.result.status:<9}  {document.source_name}"
                    f"  ({document.chunk_count} chunks, id {document.id})"
                )
            else:
                failed += 1
                print(f"{'failed':<9}  {outcome.path.name}: {outcome.error}", file=sys.stderr)
    except EmbeddingError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    return 1 if failed else 0


def _search(
    conn: Connection,
    settings: Settings,
    question: str,
    *,
    mode: SearchMode,
    top_k: int | None,
    debug: bool,
) -> int:
    try:
        results = retrieve(
            conn,
            OpenAIEmbedder.from_settings(settings),
            question,
            mode=mode,
            top_k=settings.search_top_k if top_k is None else top_k,
            candidates=settings.search_candidates,
            rrf_k=settings.rrf_k,
        )
    except EmbeddingError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    if not results:
        print("nothing found")
    else:
        print(format_results(results, debug=debug))
    return 0


def _ask(conn: Connection, settings: Settings, question: str, *, top_k: int | None) -> int:
    """Print the answer. A refusal is an answer too (code 0); an unreadable reply is not."""
    try:
        answer = _bind_ask(conn, settings, top_k=top_k)(question)
    except (EmbeddingError, ChatError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    print(format_answer(answer))
    return 1 if answer.outcome is Outcome.FAILED else 0


def _bind_ask(
    conn: Connection, settings: Settings, *, top_k: int | None
) -> Callable[[str], Answer]:
    """answer_question with the providers and settings of POST /ask: only the question is left."""
    search = partial(
        retrieve,
        conn,
        OpenAIEmbedder.from_settings(settings),
        mode=SearchMode.HYBRID,
        top_k=settings.search_top_k if top_k is None else top_k,
        candidates=settings.search_candidates,
        rrf_k=settings.rrf_k,
    )
    return partial(
        answer_question,
        search=search,
        chat_model=OpenAIChatModel.from_settings(settings),
        min_similarity=settings.answer_min_similarity,
    )


def _evaluate(
    conn: Connection,
    settings: Settings,
    questions: list[EvalQuestion],
    *,
    modes: list[SearchMode],
    top_k: int | None,
    reports_dir: Path,
) -> int:
    if not _documents_are_stored(conn, questions):
        return 1
    try:
        reports = evaluate(
            conn,
            OpenAIEmbedder.from_settings(settings),
            questions,
            modes=modes,
            top_k=settings.search_top_k if top_k is None else top_k,
            candidates=settings.search_candidates,
            rrf_k=settings.rrf_k,
        )
    except EmbeddingError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    return _publish_report(format_report(reports), reports_dir, kind="search")


def _evaluate_answers(
    conn: Connection,
    settings: Settings,
    questions: list[EvalQuestion],
    *,
    top_k: int | None,
    reports_dir: Path,
) -> int:
    """Ask every question, with the progress on stderr. A stopped run leaves no report."""
    if not _documents_are_stored(conn, questions):
        return 1
    results: list[AnswerResult] = []
    try:
        for result in evaluate_answers(questions, ask=_bind_ask(conn, settings, top_k=top_k)):
            results.append(result)
            print(
                f"{len(results)}/{len(questions)}  {'ok' if result.problem is None else 'NOT OK'}"
                f"  {result.answer.outcome}  {result.answer.elapsed_ms} ms",
                file=sys.stderr,
            )
    except (EmbeddingError, ChatError) as error:
        print(f"stopped at question {len(results) + 1}: {error}", file=sys.stderr)
        return 1
    run = (
        f"{settings.chat_model}, k = {settings.search_top_k if top_k is None else top_k}, "
        f"threshold {settings.answer_min_similarity}, temperature {settings.chat_temperature}, "
        f"JSON mode {'on' if settings.chat_json_mode else 'off'}"
    )
    return _publish_report(format_answer_report(results, run=run), reports_dir, kind="answers")


def _publish_report(report: str, folder: Path, *, kind: str) -> int:
    """Print the report and keep it as folder/2026-12-22_153012_answers.md.

    It is printed first: if the file cannot be written, a paid run is not lost.
    """
    print(report)
    path = folder / f"{datetime.now().astimezone():%Y-%m-%d_%H%M%S}_{kind}.md"
    try:
        # "x": never overwrite the report of another run.
        with path.open("x", encoding="utf-8") as file:
            file.write(report + "\n")
    except OSError as error:
        print(f"the report is not saved: {error}", file=sys.stderr)
        return 1
    print(f"saved: {path}", file=sys.stderr)
    return 0


def _documents_are_stored(conn: Connection, questions: Sequence[EvalQuestion]) -> bool:
    """Whether the expected documents are ingested; says which are not. Otherwise every
    question about them would count as a mistake of the search or the model."""
    stored = [document.source_name for document in list_documents(conn)]
    missing = missing_sources(questions, stored)
    if missing:
        print(
            f"not in the database: {', '.join(missing)}; ingest the documents first",
            file=sys.stderr,
        )
    return not missing


def format_results(results: Sequence[Retrieved], *, debug: bool) -> str:
    """One block per result: rank, score, document and headings, then the start of the text.

    With debug, a third line shows each search method's rank and score, "-" where the method
    was not used or did not find the chunk.
    """
    blocks = []
    for rank, result in enumerate(results, start=1):
        hit = result.hit
        text = " ".join(hit.text.split())
        if len(text) > _PREVIEW_LENGTH:
            text = text[: _PREVIEW_LENGTH - 3] + "..."
        lines = [f"{rank:>2}  {result.score:.4f}  {_place(hit)}", f"    {text}"]
        if debug:
            lines.append(f"    vector: {_method(result.vector)}   text: {_method(result.text)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_answer(answer: Answer) -> str:
    """The answer, its citations with their places, the warnings, and a line of numbers."""
    blocks = [answer.text]
    blocks += [
        f"[{'verified' if citation.verified else 'NOT VERIFIED'}] "
        f"{citation.source.id}  {_place(citation.source.hit)}\n"
        f'    "{" ".join(citation.quote.split())}"'
        for citation in answer.citations
    ]
    if answer.warnings:
        blocks.append("\n".join(f"warning: {warning}" for warning in answer.warnings))
    tokens = "unknown" if answer.usage is None else answer.usage.total_tokens
    similarity = "-" if answer.best_similarity is None else f"{answer.best_similarity:.3f}"
    blocks.append(
        f"{answer.outcome}, LLM calls: {answer.llm_calls}, tokens: {tokens}, "
        f"{answer.elapsed_ms} ms, best similarity: {similarity}"
    )
    return "\n\n".join(blocks)


def _place(hit: SearchHit) -> str:
    """Where a chunk is: "expense-policy.md > Travel > Hotels", with the page of a PDF."""
    place = " > ".join((hit.source_name, *hit.heading_path))
    return place if hit.page is None else f"{place} (page {hit.page})"


def _method(result: MethodResult | None) -> str:
    return "-" if result is None else f"#{result.rank} {result.score:.4f}"


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        msg = f"must be at least 1, got {number}"
        raise argparse.ArgumentTypeError(msg)
    return number


if __name__ == "__main__":
    sys.exit(main())
