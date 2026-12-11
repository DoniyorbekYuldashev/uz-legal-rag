"""Postgres + pgvector schema. Vectors are halfvec (16-bit), half the storage of vector."""


def schema_sql(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id            text PRIMARY KEY,
    parent_id     text NOT NULL,
    doc_id        bigint NOT NULL,
    law           text NOT NULL,
    doc_type      text,
    doc_number    text,
    doc_date      text,
    article       text,
    article_title text,
    chunk_index   int NOT NULL,
    text          text NOT NULL,
    url           text,
    search_text   text NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED,
    embedding     halfvec({int(dim)}) NOT NULL
);

CREATE TABLE IF NOT EXISTS index_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);
"""


# Built after loading: creating an HNSW index on a full table is much faster than updating it per row.
INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_parent ON chunks (parent_id, chunk_index);
"""


def vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vector) + "]"
