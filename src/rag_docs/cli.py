"""Command line: `rag-docs migrate` and `rag-docs ingest FOLDER`.

Ingesting a folder works on the database directly, through the same ingest_document as the
API, so both give the same result for the same file: an upload after a folder ingest is
"unchanged", and the other way round.
"""

import argparse
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import Connection

from rag_docs.core.config import Settings, get_settings
from rag_docs.embeddings import Embedder, EmbeddingError, OpenAIEmbedder
from rag_docs.ingestion.errors import DocumentLoadError
from rag_docs.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_docs.ingestion.pipeline import IngestResult, ingest_document
from rag_docs.storage.schema import check_embedding_dimensions, migrate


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
    args = parser.parse_args(argv)

    settings = get_settings()
    with psycopg.connect(str(settings.database_url), autocommit=True) as conn:
        applied = migrate(conn)
        if applied:
            print(f"applied migrations: {', '.join(map(str, applied))}")
        if args.command == "migrate":
            return 0
        check_embedding_dimensions(conn, settings.embedding_dimensions)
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


if __name__ == "__main__":
    sys.exit(main())
