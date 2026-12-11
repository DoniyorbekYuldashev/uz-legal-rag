"""Step 2 of indexing (no GPU needed): put data/index/ into Postgres and build the search indexes.

    python -m indexing.load             # into an empty database
    python -m indexing.load --replace   # delete the existing chunks and load again
"""
import argparse
import asyncio
import json

import asyncpg
import numpy as np

from app.config import ROOT, settings
from app.db import INDEXES_SQL, schema_sql, vector_literal
from app.normalize import search_fold
from indexing.superseded import acts_from_chunks, find_superseded

INDEX_DIR = ROOT / "data" / "index"
BATCH = 500
_INSERT = """
INSERT INTO chunks (id, parent_id, doc_id, law, doc_type, doc_number, doc_date, article, article_title,
                    chunk_index, text, url, search_text, embedding)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14::halfvec)
"""


def row_for(chunk: dict, vector) -> tuple:
    return (chunk["id"], chunk["parent_id"], chunk["doc_id"], chunk["law"], chunk["doc_type"], chunk["doc_number"],
            chunk["doc_date"], chunk["article"], chunk["article_title"], chunk["chunk_index"],
            chunk["text"], chunk["url"], search_fold(chunk["embed_text"]), vector_literal(vector))


async def load(replace: bool) -> None:
    if not settings.database_url:
        raise SystemExit("DATABASE_URL is not set")
    meta = json.loads((INDEX_DIR / "meta.json").read_text())
    if meta["embed_model"] != settings.embed_model:
        raise SystemExit(f"data/index was built with {meta['embed_model']}, but EMBED_MODEL is {settings.embed_model}")
    vectors = np.load(INDEX_DIR / "embeddings.npy", mmap_mode="r")
    chunks = [json.loads(line) for line in (INDEX_DIR / "chunks.jsonl").open(encoding="utf-8")]
    if len(chunks) != len(vectors):
        raise SystemExit(f"{len(chunks)} chunks but {len(vectors)} vectors: re-run indexing.embed")
    replaced = find_superseded(acts_from_chunks(chunks))
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] not in replaced]
    print(f"skipping {len(chunks) - len(keep)} chunks of {len(replaced)} replaced acts", flush=True)
    chunks, vectors = [chunks[i] for i in keep], vectors[keep]

    conn = await asyncpg.connect(settings.database_url)
    try:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        exists = await conn.fetchval("SELECT to_regclass('chunks') IS NOT NULL")
        if exists and not replace and await conn.fetchval("SELECT EXISTS (SELECT 1 FROM chunks)"):
            raise SystemExit("chunks table already has data; use --replace to delete and reload it")
        await conn.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS index_meta;")
        await conn.execute(schema_sql(meta["embed_dim"]))

        for i in range(0, len(chunks), BATCH):
            rows = [row_for(c, v) for c, v in zip(chunks[i:i + BATCH], vectors[i:i + BATCH])]
            await conn.executemany(_INSERT, rows)
            print(f"  {i + len(rows)}/{len(chunks)}", flush=True)

        print("building search indexes...", flush=True)
        await conn.execute("SET maintenance_work_mem = '512MB'")
        await conn.execute(INDEXES_SQL)
        await conn.executemany("INSERT INTO index_meta VALUES ($1, $2)",
                               [("embed_model", meta["embed_model"]), ("embed_dim", str(meta["embed_dim"]))])
        print(f"loaded {len(chunks)} chunks")
    finally:
        await conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace", action="store_true", help="delete existing chunks first")
    asyncio.run(load(ap.parse_args().replace))
