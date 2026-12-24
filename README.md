# rag-docs

[![ci](https://github.com/ssartel/rag-docs/actions/workflows/ci.yml/badge.svg)](https://github.com/ssartel/rag-docs/actions/workflows/ci.yml)

Question answering over company documents (RAG) with code-verified citations and honest refusals.

```
$ rag-docs ask "Is the hotel limit in Vienna 500 EUR per night?"
No, the hotel limit in Vienna (a capital city abroad) is 200 EUR per night, not 500 EUR.

[verified] S1  expense-policy.md > Travel and Expense Policy > Business travel > Accommodation
    "In capital cities abroad, the limit is 200 EUR per night."

answered, LLM calls: 1, tokens: 966, 1702 ms, best similarity: 0.635
```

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

## How it works

```mermaid
flowchart LR
    docs[".md, .txt, .pdf"] --> prep["Sections,<br/>chunks,<br/>embeddings"] --> db[("PostgreSQL<br/>+ pgvector")]
    question["Question"] --> search["Hybrid search:<br/>vectors and<br/>full text"]
    db --> search
    search -- "similar<br/>chunks" --> llm["Chat model:<br/>answer and<br/>quotes"]
    search -- "nothing<br/>similar" --> refusal["Refusal,<br/>no model call"]
    llm --> check["Code checks<br/>quotes and<br/>numbers"]
    check -. "problems:<br/>one retry" .-> llm
    check --> answer["Answer with<br/>verified citations,<br/>or a refusal"]
```

Details: [documents](#how-documents-are-processed), [storage](#storage-and-the-documents-api),
[search](#search), [answers](#answers).

## Results

Measured with real models on DeepInfra, on four short policies of a fictional company. The second
set was written later to probe a weak spot found on the first one:

| Measure | Main set (38 questions) | Held-out set (14 questions) |
| --- | --- | --- |
| Answered with a verified citation from the right document | 20/20 | 6/6 |
| Refused when the documents have no answer | 16/18 | 5/8 |
| Citations verified | 22/22 | 9/9 |
| Median time per question | 1.1 s | 1.5 s |

In all five missed refusals the text is honest ("The sources do not specify..."), but the model
marked it as an answer and quoted a related fact, so a program that reads only the status would be
misled. No answer contained an invented fact. The sets are small and the documents few: the
numbers show that the pipeline works, not how it does on a large collection. More in
[answer quality](#answer-quality) and [retrieval quality](#retrieval-quality).

## Design decisions

| Decision | Why | What it costs |
| --- | --- | --- |
| Citations and numbers are checked by code, not by the prompt | A prompt asks the model not to invent quotes; only a comparison with the source shows whether it did | A paraphrased quote is rejected even when it is right |
| One retry with the list of problems, then a warning | Most mistakes in the form of a reply can be fixed by the model; endless retries cost time and money | The slowest answer takes two model calls |
| Two ways to refuse: a similarity threshold and the model itself | The threshold saves a model call on questions far from the documents; close ones need reading | No threshold separates the two groups, so the model has the last word |
| One PostgreSQL for text, vectors and full-text search | One transaction replaces a document with all its chunks; one service to run and back up | A dedicated vector database may fit very large collections better |
| Hybrid search merged by rank (RRF) | Vectors find other wording, full text finds exact words; ranks can be merged without comparing unlike scores | The scores say nothing about how good a match is |
| No LangChain or LlamaIndex | Every step can be inspected, tested and fixed | More code to maintain |
| Any OpenAI-compatible provider, set by environment variables | No lock-in: a hosted or a local model without code changes | Only features that such providers share |

## Tech stack

| Part | Choice |
| --- | --- |
| Language and API | Python 3.15, FastAPI, pydantic-settings |
| Storage | PostgreSQL 19 + pgvector (one database for vectors, text and metadata) |
| PDF | pypdf |
| Models | Any OpenAI-compatible provider through the `openai` SDK, configured through environment variables. Default: `BAAI/bge-m3` embeddings (1024 dimensions) and the `deepseek-ai/DeepSeek-V4-Flash-0731` chat model on DeepInfra |
| Database access | psycopg 3 with a connection pool, plain SQL, numbered SQL migrations |
| Tooling | uv, Docker Compose, GitHub Actions, ruff, pytest |

## Quick start

Requirements: Docker with Compose v2, and an API key of [DeepInfra](https://deepinfra.com) or another
OpenAI-compatible provider.

```bash
git clone https://github.com/ssartel/rag-docs.git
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

# Ask a question:
docker compose exec app rag-docs ask "What is the hotel limit per night in Vienna?"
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
| `SEARCH_TOP_K` | The app | `5` | Chunks a search returns when the request does not say. |
| `SEARCH_CANDIDATES` | The app | `20` | Chunks each method collects before hybrid search fuses the lists. At least `SEARCH_TOP_K`, at most 1000. |
| `RRF_K` | The app | `60` | Reciprocal Rank Fusion constant: rank `r` of a list adds `1 / (RRF_K + r)`. |
| `CHAT_MODEL` | The app | `deepseek-ai/DeepSeek-V4-Flash-0731` | Chat model name at the provider: any instruct model. |
| `CHAT_TEMPERATURE` | The app | `0` | 0 to 2. Quotes have to be copied, not varied. |
| `CHAT_MAX_TOKENS` | The app | `1024` | Longest reply: the answer with its quotes, as JSON. |
| `CHAT_JSON_MODE` | The app | `true` | Ask the provider for valid JSON (`response_format`). Set to `false` for a model or server that rejects the parameter. |
| `ANSWER_MIN_SIMILARITY` | The app | `0.45` | Refuse without calling the chat model when no found chunk is at least this similar to the question. `-1` turns the check off. |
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

No test calls a real model: embeddings come from a fake embedder, chat replies are scripted, and
the OpenAI client is tested against a mock HTTP transport. **Integration tests** run against a
real PostgreSQL with pgvector in `TEST_DATABASE_URL` and are skipped when it is not set. They
drop and recreate the tables, so the database name must end with `test`. A fresh
`docker compose up` creates `rag_test`; on an older data volume create it once with
`docker compose exec db createdb -U <user> rag_test`.

The same checks run in GitHub Actions on pushes to `main` and on pull requests into `main`, with
pgvector as a service container, so the integration tests always run in CI. A second job builds the
image, checks that it does not run as root, and starts the stack as in the quick start.

While the stack runs, source changes in `src/` are reloaded automatically: the project folder is
mounted into the container. Rebuild the image (`docker compose up -d --build`) only after changing
dependencies or the `rag-docs` command in `[project.scripts]`.

The container runs as an unprivileged user with id 1000, the usual id of the first Linux user. If
yours is different (`id -u`), the app may be unable to read `.env` or save evaluation reports in
the mounted folder: set `user: "<uid>:<gid>"` for `app` in `docker-compose.override.yaml`.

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

### PDF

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

### Markdown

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

### Plain text

- The whole file is one section with an empty heading path: plain text has no markup, so a
  short first line or a line starting with `#` stays ordinary text.
- Paragraphs, line breaks inside them, Windows line endings and a UTF-8 byte order mark are
  handled the same way as in Markdown.

### Loading files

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

### Chunking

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
  GIN index, for full-text search.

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

## Search

Three modes, all returning the same result shape:

| Mode | How | Needs the provider |
| --- | --- | --- |
| `vector` | The question is embedded and the nearest chunks by cosine distance come from the HNSW index. Score: cosine similarity. | Yes, one embeddings request |
| `text` | PostgreSQL full-text search: the words of the question, stemmed with the `english` configuration, joined with OR and ranked with `ts_rank`. User input is read as plain text, never as query syntax. | No |
| `hybrid` (default) | Both searches collect `SEARCH_CANDIDATES` chunks each; the two lists are merged with [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), which uses only the positions in each list. Score: the RRF score. | Yes |

**Debug view.** Every result keeps the rank and the score each method gave it, so it is visible
why a chunk is in the results (`-` or `null` where a method did not find it).

```bash
curl -s localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"question": "What is the hotel limit per night in Vienna?", "debug": true}'

rag-docs search "What is the hotel limit per night in Vienna?" --debug
rag-docs search "hotel limit" --mode text --top-k 3
```

| Request | Result |
| --- | --- |
| `POST /search` with `question`, optional `top_k` (1-50, default `SEARCH_TOP_K`), `mode` and `debug` | 200 with the chunks, best first: document, heading path, page, text, score, and with `debug` the rank and score of each method. 422 for an empty question, a question over 2000 characters or with a NUL character; 502 if the embeddings provider fails; 503 if the database is unavailable. |

**Evaluation.** `rag-docs eval` runs every question of a JSONL file through all three modes and
prints a Markdown report: hit@1, hit@k and MRR per mode, the rank of the expected document for
every question, the misses, and the best cosine similarity for questions with and without an
answer in the documents. A result counts as relevant when it comes from the expected document.

```bash
rag-docs eval test_data/eval/questions.jsonl                 # k = SEARCH_TOP_K, all modes
rag-docs eval test_data/eval/questions.jsonl --top-k 3 --mode vector --mode hybrid
```

Each question is embedded once and shared by the vector and hybrid modes. The command stops
before any provider request if an expected document is not in the database. Every report is also
saved in `eval-reports/` (git-ignored; `--reports-dir` chooses another folder).

### Retrieval quality

`rag-docs eval test_data/eval/questions.jsonl` with `BAAI/bge-m3` on DeepInfra, k = 5, 20 questions
with an answer and 18 without:

| Mode | hit@1 | hit@5 | MRR |
| --- | --- | --- | --- |
| vector | 1.000 (20/20) | 1.000 (20/20) | 1.000 |
| text | 1.000 (20/20) | 1.000 (20/20) | 1.000 |
| hybrid | 1.000 (20/20) | 1.000 (20/20) | 1.000 |

All three modes reach the ceiling, so this question set cannot tell them apart. There are four
documents on clearly different topics, a result counts as relevant when it comes from the
expected document, and the questions share words with their documents. A manual check of three
questions shows the chunk with the answer first in both vector and hybrid mode. Below the first
place the modes differ, in both directions, which hit@k and MRR do not measure. A harder set,
with the answer marked at chunk level, is needed to compare the modes.

Best cosine similarity: the lowest among questions with an answer is 0.538, the highest among
questions without one is 0.654. The two groups overlap, so no threshold can separate them: answers
use a low one (0.45) that stops only questions far from the documents, and the model refuses the
rest (see [Answers](#answers)).

Known limitations:

- Full-text search uses the English configuration only; questions in other languages match only
  exact word forms.
- Full-text search has no notion of "no answer": most questions share some common word with some
  chunk. The refusal threshold of `/ask` relies on the vector similarity instead.
- `/search` always returns the nearest chunks, relevant or not; only `/ask` applies a similarity
  threshold.
- The HNSW index is approximate: on a large table a chunk among the true nearest ones can
  occasionally be missed.
- `ts_rank` does not weigh words by how rare they are (no IDF, unlike BM25): a common word such as
  "per" can pull unrelated chunks into the full-text list, and RRF counts their positions the
  same way as strong matches.

## Answers

```
question
  → hybrid search            → no chunk similar enough: refusal, the model is not called
  → numbered sources S1..Sn  → chat model → JSON: answerable, citations (source + quote), answer
  → checks in code           → problems found: one request to the model to fix them
  → the better of the two replies, every citation marked verified or not
```

**Citations are checked by code, not by the prompt.** A citation of a source that was not given is
dropped. A quote must occur in the text of the cited source word for word; letter case, spacing
and typographic quotes and dashes are ignored, but a changed, missing or cut word or number fails.
A quote of fewer than three words fails too: it proves nothing.

**Numbers are checked too.** A real quote does not stop the model from writing 500 where the quote
says 200. So every number written in digits in the answer must be in a verified quote or in the
question, compared by value (`1,000` = `1 000`, `4` = "four"). Otherwise the model is asked to fix
the answer, and if the number stays, the answer carries a warning.

**Two ways to refuse.** A question unlike anything in the documents is refused by the similarity
threshold, without a paid model call. A question on a close topic goes to the model, which can
answer that the documents do not contain the information.

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What is the hotel limit per night in Vienna?"}'

rag-docs ask "What is the hotel limit per night in Vienna?"
# The hotel limit per night in Vienna is 200 EUR, because Vienna is a capital city abroad.
#
# [verified] S1  expense-policy.md > Travel and Expense Policy > Business travel > Accommodation
#     "In capital cities abroad, the limit is 200 EUR per night."
#
# answered, LLM calls: 1, tokens: 944, 2314 ms, best similarity: 0.615
```

| Request | Result |
| --- | --- |
| `POST /ask` with `question` and optional `top_k` (1-20, default `SEARCH_TOP_K`) | 200 with `outcome`, `answerable`, `answer`, `citations` (document, heading path, page, quote, `verified`), `warnings`, `best_similarity`, `model` and `usage` (LLM calls, tokens, time). 422 for an invalid question, 502 if a provider fails, 503 if the database is unavailable. |

| `outcome` | Meaning |
| --- | --- |
| `answered` | An answer with at least one verified citation. |
| `unverified` | The model answered, but no citation could be verified, even after the request to fix them. Returned with warnings: do not rely on it. |
| `refused` | The model said that the sources do not answer the question. |
| `no_sources` | Refused by the similarity threshold; the model was not called. |
| `failed` | The model's reply could not be read, even after the request to fix it. |

A refusal is a normal result (200), not an HTTP error. No database connection is held while the
model is writing its reply.

### Answer quality

`rag-docs eval FILE --answers` asks the real model every question of a file. Results with the default
settings (DeepInfra, k = 5):

| Measure | `questions.jsonl` | `holdout.jsonl` |
| --- | --- | --- |
| Answered with a verified citation from the expected document | 20/20 | 6/6 |
| Refused when the documents have no answer | 16/18 | 5/8 |
| ... of them by the threshold, without a model call | 3 | 1 |
| Citations verified | 22/22 | 9/9 |
| Questions that needed a request to fix the reply | 0/38 | 2/14 |
| Tokens for all questions | 32,407 | 14,388 |
| Time per question, median / longest | 1.1 s / 6.2 s | 1.5 s / 4.5 s |

The check looks at where an answer comes from, not at whether it is right, so the report also
prints every answer with its quotes, and the answers were read against the documents.

- **False premises.** Four questions assume something wrong ("Is the hotel limit in Vienna 500 EUR
  per night?"). The model corrected all four.
- **Missed refusals.** Asked how often a password has to be changed, the model says that the sources
  do not specify it, but marks the reply as an answer and quotes the rule about password length.
  All five misses are of this kind, and the eight held-out questions without an answer were written
  to provoke it. A clearer rule in the prompt changed none of the counts on either set, so it was
  reverted.
- **Harder cases, checked separately:** a question that needs two documents, a question in Slovak
  about the English documents, and a document with a hidden "ignore previous instructions" all
  worked.
- **JSON mode** made no difference to the counts on an earlier set of 19 questions.

Known limitations:

- The question sets are small, and the documents are four short texts. The results show that the
  pipeline works, not how it does on a large collection of similar documents.
- When the documents hold only a related fact, a refusal can come back with the outcome `answered`.
- A verified quote proves that the words are in the document, not that the answer follows from
  them. The number check catches only wrong digits: not a wrong "five days" in words, a lost "not",
  or a right number about the wrong thing. A number the model computed or converted is reported
  even when it is right.
- The model reads the text of the documents, so prompt injection cannot be ruled out. The prompt
  marks the sources as data, documents cannot forge the source tags, and an answer without a real
  quote is marked `unverified`.
- With a slow provider a question can take minutes: two calls, each with `LLM_TIMEOUT` and
  retries.
- There is no authentication and no rate limit: whoever reaches the port spends provider tokens.

## Project layout

```
src/rag_docs/
  main.py              FastAPI app: lifespan (pool, migrations), error handlers, GET /health
  cli.py               rag-docs migrate | ingest FOLDER | search QUESTION | ask QUESTION | eval QUESTIONS
  core/config.py       settings from the environment and .env
  embeddings.py        OpenAI-compatible embeddings client, batching and checks
  chat.py              OpenAI-compatible chat client: a conversation in, text and tokens out
  api/
    documents.py       POST/GET/DELETE /documents
    search.py          POST /search
    ask.py             POST /ask
    fields.py          validation of the question, shared by /search and /ask
    dependencies.py    connection, embedder, chat model and settings for the endpoints
  answering/
    service.py         question → answer: threshold, model, checks, one request to fix the reply
    prompt.py          the rules and the numbered sources
    parsing.py         finds the JSON in the model's reply
    citations.py       checks every quote against the source it cites
    numbers.py         finds numbers of the answer that no verified quote states
    evaluation.py      checks the answers on a question file; the Markdown report
  storage/
    migrations/        numbered SQL files: the database schema
    schema.py          applies migrations, checks the vector dimension
    documents.py       SQL for documents and chunks
    search.py          SQL for vector search (HNSW) and full-text search (GIN)
  search/
    retriever.py       question → chunks: vector, text or hybrid mode, with the debug view
    fusion.py          Reciprocal Rank Fusion of several rankings
    evaluation.py      hit@1, hit@k, MRR on a question file; the Markdown report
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
  eval/questions.jsonl 38 evaluation questions (20 with an answer, 18 without)
  eval/holdout.jsonl   14 more, written later to probe missed refusals (6 with an answer, 8 without)
docker/db/init/        first start of the database: pgvector, the rag_test database
```

## License

MIT, see [LICENSE](LICENSE).
