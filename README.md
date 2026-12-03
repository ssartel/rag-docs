# rag-docs

Question answering over company documents (RAG) with code-verified citations and honest refusals.

> **Status: work in progress.** Documents can be uploaded, chunked, embedded and stored
> (stages 0-2). Search and answers come next. The sections below describe what exists today;
> planned parts are marked as such.

## Why

Companies keep their rules in dozens of documents, and people spend time searching for answers:
vacation days, expense limits, security rules. A RAG service answers a question from those
documents and shows where each fact comes from.

Language models answer confidently even when they are wrong, and in a business setting a wrong
answer is worse than "I don't know". So this project is built around three rules:

- answer **only** from the uploaded documents;
- every answer cites its sources, and the citations are **checked in code**: a quote must
  really occur in the cited text;
- if the documents do not contain the answer, the service **refuses** instead of guessing.

## Roadmap

| Stage | Result | Status |
| --- | --- | --- |
| 0. Skeleton | API and database start with one command, CI is green | ✅ Done |
| 1. Loading and chunking | `.md`, `.txt`, `.pdf` files become chunks with heading paths and page numbers | ✅ Done |
| 2. Embeddings and storage | Chunks with vectors in pgvector, idempotent re-upload, documents API | 🚧 In review |
| 3. Retrieval and evaluation | Hybrid search (vectors + full text, Reciprocal Rank Fusion), hit@k and MRR on a question set | Planned |
| 4. Answers with citations | `POST /ask` with verified citations and refusals | Planned |
| 5. Quality and release | Real metrics in this README, non-root Docker image, public repository | Planned |

## Tech stack

| Part | Choice |
| --- | --- |
| Language and API | Python 3.15, FastAPI, pydantic-settings |
| Storage | PostgreSQL 19 + pgvector (one database for vectors, text and metadata) |
| PDF | pypdf |
| Models | Any OpenAI-compatible provider through the `openai` SDK, configured through environment variables. Default: `BAAI/bge-m3` embeddings (1024 dimensions) on DeepInfra |
| Database access | psycopg 3 with a connection pool, plain SQL, numbered SQL migrations |
| Tooling | uv, Docker Compose, GitHub Actions, ruff, pytest |

No LangChain or LlamaIndex: chunking, retrieval and citation checks are written by hand, so every
step can be inspected, tested and fixed when the defaults are not good enough.

## Quick start

Requirements: Docker with Compose v2.

```bash
git clone <repository-url> rag-docs
cd rag-docs
cp .env.example .env      # then set LLM_API_KEY: the app does not start without it
docker compose up -d --build
curl localhost:8000/health
# {"status":"ok"}

# Upload the sample documents (four policies of a fictional company):
docker compose exec app rag-docs ingest test_data/sample_docs
# created    employee-handbook.md  (8 chunks, id 1)
# ...
curl localhost:8000/documents
```

Interactive API docs: <http://localhost:8000/docs>.

The API waits for the database to pass its health check before it starts. On startup it
applies the database migrations and checks that the vector column fits the embedding model.
Both ports are bound to `127.0.0.1`, so neither the API nor the database is reachable from
your local network.

Stop with `docker compose down`. Add `-v` to also delete the database volume.

## Configuration

Settings are read from environment variables and from `.env` (see `.env.example`).
`.env` is git-ignored: never commit real credentials.

| Variable | Used by | Default | Meaning |
| --- | --- | --- | --- |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Docker Compose | `rag` | Database credentials. Applied only when the data volume is created; after changing them, run `docker compose down -v` (deletes the data). |
| `POSTGRES_PORT` | Docker Compose | `5432` | Host port of the database, for a local database client. |
| `APP_PORT` | Docker Compose | `8000` | Host port of the API. |
| `DATABASE_URL` | The app | (required) | PostgreSQL connection string. Inside Docker Compose it is set automatically to the `db` service; the value in `.env` is for running the app or tests on the host. |
| `CHUNK_SIZE` | The app | `1000` | Maximum chunk length in characters, separators and overlap included. |
| `CHUNK_OVERLAP` | The app | `200` | At most this many characters from the end of a chunk are repeated at the start of the next one, as whole sentences. Must be less than `CHUNK_SIZE`, otherwise loading the settings fails. |
| `LLM_BASE_URL` | The app | DeepInfra | Base URL of any OpenAI-compatible API: OpenAI, a local Ollama or vLLM work without code changes. |
| `LLM_API_KEY` | The app | (required) | API key of the provider. |
| `LLM_TIMEOUT`, `LLM_MAX_RETRIES` | The app | `60`, `2` | Seconds per request; retries of timeouts, 429 and 5xx. |
| `EMBEDDING_MODEL` | The app | `BAAI/bge-m3` | Embedding model name at the provider. |
| `EMBEDDING_DIMENSIONS` | The app | `1024` | Vector length of the model. Must match the `vector(1024)` column: the app refuses to start otherwise. |
| `EMBEDDING_BATCH_SIZE` | The app | `32` | Texts per embeddings request. |
| `MAX_UPLOAD_SIZE` | The app | `10485760` | Largest accepted upload in bytes (10 MiB). |
| `TEST_DATABASE_URL` | Tests | (none) | Database for the integration tests. Its tables are dropped: the name must end with `test`. |

## Local development

Requirements: [uv](https://docs.astral.sh/uv/) 0.13.10 (pinned in `pyproject.toml`).
uv installs Python 3.15 if it is missing.

```bash
uv sync                   # create .venv with all dependencies, including dev tools
uv run pytest             # all tests; integration tests need TEST_DATABASE_URL
uv run pytest -m "not integration"   # unit tests only: no network and no database
uv run ruff check         # lint
uv run ruff format --check
```

No test calls a real model: embeddings come from a fake embedder, and the OpenAI client is tested
against a mock HTTP transport. **Integration tests** run against a real PostgreSQL with pgvector
in `TEST_DATABASE_URL` and are skipped when it is not set. They drop and recreate the tables, so
the database name must end with `test`. A fresh `docker compose up` creates `rag_test`; on an
older data volume create it once with `docker compose exec db createdb -U <user> rag_test`.

The same checks run in GitHub Actions on pushes to `main` and on pull requests into `main`, with
pgvector as a service container, so the integration tests always run in CI.

While the stack runs, source changes in `src/` are reloaded automatically: the project folder is
mounted into the container. Rebuild the image (`docker compose up -d --build`) only after changing
dependencies or the `rag-docs` command in `[project.scripts]`.

### Optional: reverse proxy

`docker-compose.override.yaml.example` serves the API through an existing Traefik instance under a
host name such as `rag-docs.localhost`. Copy it to `docker-compose.override.yaml` (git-ignored) and
adjust the host; Docker Compose picks the override up automatically.

## How documents are processed

The ingestion pipeline turns a file into chunks that can be embedded, searched and cited on their
own:

```
file (.md / .txt / .pdf)
  → format-specific parser   → sections: text + heading path + page number
  → chunker (format-agnostic) → chunks:   number + text + heading path + page number
  → embeddings provider      → one vector per chunk (heading path + text)
  → PostgreSQL               → chunks with vectors and full-text vectors
```

Every parser returns the same intermediate form (a list of sections), so the chunker knows nothing
about file formats, and a new format only needs a new parser.

Each chunk carries its own heading path (for example `Employee Handbook > Vacation > Carry-over`)
and page number, so a search result or a citation always knows where it came from.

### PDF (done)

- One section per page that has text; pages are numbered from 1, as in a PDF viewer. Blank pages
  produce nothing but keep the numbering of the following pages correct.
- Paragraphs are rebuilt from the vertical gaps on the page, and lines wrapped inside a paragraph
  are joined.
- **Sentences across page breaks.** A chunk never crosses a section boundary, so a sentence that
  starts at the bottom of one page and ends on the next would be cut in two. The unfinished tail
  of a page is therefore moved to the start of the next page: the whole sentence stays in one
  chunk and gets the next page's number. A page without any sentence end (a table, a list) is
  left as is, so text never rolls over several pages.
- PDFs that are encrypted only to restrict printing or copying are read; PDFs that need a
  password, and files that are not valid PDFs, are rejected with a clear error.

Known limitations:

- Scanned PDFs without a text layer produce no text (no OCR).
- Page headers and footers ("Page 2 of 4") stay in the text.
- A page that ends with a heading or a list item without a full stop looks like an unfinished
  sentence, so that last line moves to the next page.
- Multi-column layouts may mix the text of the columns.

### Markdown (done)

- One section per heading. Each section knows its full heading path, for example
  `Employee Handbook > Vacation > Carry-over`. Text before the first heading gets an empty path.
- Headings follow the [CommonMark](https://spec.commonmark.org/) rules for `#` headings: up to
  three spaces of indentation, a space after the hashes (`#hashtag` is text), an optional
  closing run of hashes (`## Parking ##`). Skipped levels (`#` followed by `###`) are handled.
- Lines inside fenced code blocks (```` ``` ```` or `~~~`) are never headings. A fence is closed
  only by the same character, at least as long, as CommonMark requires.
- A heading directly followed by a subheading produces no section of its own: its title is part
  of the paths below it.
- Line breaks inside paragraphs are kept (lists, tables and code depend on them). Windows line
  endings and a UTF-8 byte order mark are handled.

Known limitations:

- Setext headings (a line underlined with `===` or `---`) stay ordinary text.
- YAML front matter becomes part of the first section's text.
- Inline formatting in headings (`**bold**`, links) is kept as written.

### Plain text (done)

- The whole file is one section with an empty heading path: plain text has no markup, so a
  short first line or a line starting with `#` stays ordinary text.
- Paragraphs, line breaks inside them, Windows line endings and a UTF-8 byte order mark are
  handled the same way as in Markdown.

### Loading files (done)

- The file extension picks the parser, in any letter case: `.md`, `.txt` or `.pdf`. Any other
  type is rejected with an error that names it and lists the supported types.
- Markdown and plain text must be UTF-8 (a byte order mark is fine). Files in other encodings,
  such as Windows-1250 or UTF-16, are rejected with a clear error instead of being loaded as
  garbled text that would later break citation checks.
- A file without any text (empty, only whitespace, a scanned PDF) is rejected: it could never be
  found or cited.
- Every problem with a file raises `DocumentLoadError` with a message meant for the user who
  uploaded it.

Known limitations:

- Only UTF-8 text; the encoding is not guessed.
- The type is decided by the extension alone, not by the contents.

### Chunking (done)

- Sections are split into chunks of at most `CHUNK_SIZE` characters, cutting at the largest
  boundary that works: between paragraphs while they fit, then between sentences, then between
  words. A paragraph that fits into one chunk is never split.
- A single "word" longer than a chunk (a long URL, an encoded key) is cut into pieces instead of
  rejecting the whole document.
- Every chunk is an exact slice of the source text, line breaks included, so a quote from a chunk
  is always a quote from the document.
- **Overlap** is made of whole sentences only: a chunk never starts in the middle of a sentence
  just to repeat context. When a sentence is so long that it has to be cut into words, the
  overlap is whole words of it, so the two halves stay connected.
- Chunks never cross a section boundary (a heading or a PDF page), so every chunk keeps a true
  heading path and page number. Chunks are numbered through the whole document.
- Tested on the sample documents and fixtures with several sizes: no chunk is longer than
  `CHUNK_SIZE` and no sentence is lost (checked against an independent sentence splitter).

Known limitations:

- Sentence boundaries are found with a simple rule. An abbreviation before a capital letter
  (`Mr. Smith`) looks like a sentence end; the text is kept, but an overlap may start there.
- Lists and tables without full stops that are longer than a chunk are split by words, not by
  rows.
- Sizes are measured in characters, not tokens.

## Storage and the documents API

Each uploaded file becomes a row in `documents` and its chunks become rows in `chunks`, with:

- `embedding vector(1024)`: the embedding of the chunk's heading path and text. The heading path
  (`Employee Handbook > Vacation > Carry-over`) gives the vector the context the chunk itself may
  not mention; the stored text stays an exact slice of the document for citation checks.
  Indexed with HNSW for cosine distance.
- `text_search tsvector`: generated by PostgreSQL from the text (`english` configuration), with a
  GIN index, for full-text search in stage 3.

**Idempotent uploads.** A document is identified by its file name. A new upload of the same name
is compared by the SHA-256 of the file, the embedding model and the chunk sizes:

| Upload | Status | What happens |
| --- | --- | --- |
| New name | `created` (201) | Parsed, chunked, embedded, stored. |
| Same name, same content and settings | `unchanged` (200) | Nothing: no parsing, no embeddings request, no write. |
| Same name, other content or settings | `updated` (200) | All old chunks are replaced by the new ones in one transaction. |

The embeddings request runs before the database transaction, not inside it, and the write
re-checks the document under a per-name lock, so two parallel uploads of the same file neither
duplicate it nor fail.

**API:**

| Request | Result |
| --- | --- |
| `POST /documents` (multipart, field `file`) | 201/200 with the status and the document. 413 over `MAX_UPLOAD_SIZE`, 415 for an unsupported type, 422 for a file that cannot be read, 502 if the embeddings provider fails, 503 if the database is unavailable. Only the file name is kept, never a client's path. |
| `GET /documents` | All documents, sorted by name. |
| `DELETE /documents/{id}` | 204; the chunks are deleted with the document. 404 if there is no such id. |

```bash
curl -F "file=@test_data/sample_docs/expense-policy.md" localhost:8000/documents
```

**Command line**, in the container or with `uv run` on the host:

```bash
rag-docs migrate                          # create or upgrade the schema
rag-docs ingest test_data/sample_docs     # upload every .md, .txt, .pdf in a folder
rag-docs ingest --force test_data/sample_docs   # re-process unchanged files too
```

The folder command uses the same code as the API: a file ingested from a folder is `unchanged`
when uploaded through the API, and the other way round.

Known limitations:

- A document is identified by its name: the same file under two names is stored twice, and two
  different files with the same name replace each other.
- Unchanged-detection does not cover changes in the parsing or chunking code; use `--force`.
- Changing the embedding dimension needs a new migration and a new upload of every document.
- The upload size is checked after the request body is received; a reverse proxy should limit
  the body size as well.

## Project layout

```
src/rag_docs/
  main.py              FastAPI app: lifespan (pool, migrations), error handlers, GET /health
  cli.py               rag-docs migrate | ingest FOLDER
  core/config.py       settings from the environment and .env
  embeddings.py        OpenAI-compatible embeddings client, batching and checks
  api/
    documents.py       POST/GET/DELETE /documents
    dependencies.py    connection, embedder and settings for the endpoints
  storage/
    migrations/        numbered SQL files: the database schema
    schema.py          applies migrations, checks the vector dimension
    documents.py       SQL for documents and chunks
  ingestion/
    pipeline.py        file → stored document: hash check, parse, chunk, embed, save
    models.py          Document, Section, Chunk
    pdf.py             PDF → sections
    markdown.py        Markdown → sections with heading paths
    text.py            plain text → one section; line handling shared with Markdown
    loaders.py         file name + bytes → Document: picks the parser, decodes UTF-8
    chunking.py        Document → chunks of at most CHUNK_SIZE characters, with overlap
    errors.py          DocumentLoadError, UnsupportedFileTypeError: a file that cannot be read
tests/                 unit and integration tests, small fixture files
test_data/
  sample_docs/         four policy documents of a fictional company
  eval/questions.jsonl 19 evaluation questions (16 answerable, 3 out of scope)
docker/db/init/        first start of the database: pgvector, the rag_test database
```

## License

MIT, see [LICENSE](LICENSE).
