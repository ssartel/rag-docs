-- Documents and their chunks with embeddings and full-text vectors (stage 2).

-- Also in docker/db/init, but that script runs only on an empty data volume: here the
-- extension is guaranteed in every database the app migrates, the test database included.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id              bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- The original file name: uploading the same name again replaces the document.
    source_name     text        NOT NULL UNIQUE,
    -- SHA-256 of the raw file, hex. Together with the three columns below it decides
    -- whether a new upload changes anything.
    content_hash    text        NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    size_bytes      bigint      NOT NULL CHECK (size_bytes >= 0),
    -- How the chunks were made: other values mean other chunks or other vectors.
    embedding_model text        NOT NULL,
    chunk_size      integer     NOT NULL CHECK (chunk_size > 0),
    chunk_overlap   integer     NOT NULL CHECK (chunk_overlap >= 0),
    -- Kept here so that listing documents does not count chunks; written in the same
    -- transaction as the chunks, so it cannot drift.
    chunk_count     integer     NOT NULL CHECK (chunk_count >= 0),
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id           bigint       GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  bigint       NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    number       integer      NOT NULL CHECK (number >= 0),
    text         text         NOT NULL,
    heading_path text[]       NOT NULL,
    page         integer      CHECK (page >= 1),
    -- The dimension must match EMBEDDING_DIMENSIONS: the app checks it when it starts.
    embedding    vector(1024) NOT NULL,
    -- Computed by PostgreSQL from the text on every insert or update, never by the app.
    -- The configuration name is explicit: the one-argument to_tsvector depends on a
    -- server setting and is not allowed in a generated column.
    text_search  tsvector     GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    -- Also the index for "the chunks of a document": deletes by document_id and the
    -- ON DELETE CASCADE above use it.
    UNIQUE (document_id, number)
);

-- Approximate nearest neighbours by cosine distance: the <=> operator (stage 3).
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text search: the @@ operator on text_search (stage 3).
CREATE INDEX chunks_text_search_idx ON chunks USING gin (text_search);
