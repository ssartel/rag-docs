# rag-docs

Question answering over company documents (RAG) with code-verified citations and honest refusals.

> **Status: work in progress.** The service skeleton (stage 0) is done. Document loading and
> chunking (stage 1) is in progress. The sections below describe what exists today; planned
> parts are marked as such.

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
| 1. Loading and chunking | `.md`, `.txt`, `.pdf` files become chunks with heading paths and page numbers | 🚧 In review: loaders and chunking done |
| 2. Embeddings and storage | Chunks with vectors in pgvector, idempotent re-upload, documents API | Planned |
| 3. Retrieval and evaluation | Hybrid search (vectors + full text, Reciprocal Rank Fusion), hit@k and MRR on a question set | Planned |
| 4. Answers with citations | `POST /ask` with verified citations and refusals | Planned |
| 5. Quality and release | Integration tests in CI, real metrics in this README | Planned |

## Tech stack

| Part | Choice |
| --- | --- |
| Language and API | Python 3.15, FastAPI, pydantic-settings |
| Storage | PostgreSQL 19 + pgvector (one database for vectors, text and metadata) |
| PDF | pypdf |
| Models (planned) | Any OpenAI-compatible provider, configured through environment variables |
| Tooling | uv, Docker Compose, GitHub Actions, ruff, pytest |

No LangChain or LlamaIndex: chunking, retrieval and citation checks are written by hand, so every
step can be inspected, tested and fixed when the defaults are not good enough.

## Quick start

Requirements: Docker with Compose v2.

```bash
git clone <repository-url> rag-docs
cd rag-docs
cp .env.example .env      # optional: without .env the defaults are used
docker compose up -d --build
curl localhost:8000/health
# {"status":"ok"}
```

Interactive API docs: <http://localhost:8000/docs>.

The API waits for the database to pass its health check before it starts. Both ports are bound
to `127.0.0.1`, so neither the API nor the database is reachable from your local network.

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

## Local development

Requirements: [uv](https://docs.astral.sh/uv/) 0.13.10 (pinned in `pyproject.toml`).
uv installs Python 3.15 if it is missing.

```bash
uv sync                   # create .venv with all dependencies, including dev tools
uv run pytest             # unit tests: no network and no database needed
uv run ruff check         # lint
uv run ruff format --check
```

The same three checks run in GitHub Actions on pushes to `main` and on pull requests into `main`.

While the stack runs, source changes in `src/` are reloaded automatically: the project folder is
mounted into the container. Rebuild the image (`docker compose up -d --build`) only after changing
dependencies.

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

## Project layout

```
src/rag_docs/
  main.py              FastAPI app, GET /health
  core/config.py       settings from the environment and .env
  ingestion/
    models.py          Document, Section, Chunk
    pdf.py             PDF → sections
    markdown.py        Markdown → sections with heading paths
    text.py            plain text → one section; line handling shared with Markdown
    loaders.py         file name + bytes → Document: picks the parser, decodes UTF-8
    chunking.py        Document → chunks of at most CHUNK_SIZE characters, with overlap
    errors.py          DocumentLoadError: a file that cannot be read
tests/                 unit tests and small fixture files
test_data/
  sample_docs/         four policy documents of a fictional company
  eval/questions.jsonl 19 evaluation questions (16 answerable, 3 out of scope)
docker/db/init/        enables the pgvector extension on the first start
```

## License

MIT, see [LICENSE](LICENSE).
