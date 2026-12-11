"""Load the Uzbek law vectors into Chroma, then (optionally) ask a test question.

    pip install chromadb numpy
    python import_to_chroma.py --db ./chroma_db
    python import_to_chroma.py --db ./chroma_db --ask "Yillik mehnat taʼtili necha kun?"   # needs sentence-transformers

The vectors are already computed with BAAI/bge-m3 (1024 dims, unit length): Chroma must not embed them again,
and questions must be embedded with the same model (see README.md).
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLLECTION = "uz_legal_bge_m3"


def metadata(chunk: dict) -> dict:
    """Chroma metadata can't hold None: empty fields are left out."""
    keys = ("doc_id", "law", "doc_type", "doc_number", "doc_date", "article", "article_title", "chunk_index", "url")
    return {k: chunk[k] for k in keys if chunk.get(k) is not None}


def load(db: Path, limit: int | None) -> None:
    import chromadb

    chunks = [json.loads(line) for line in (HERE / "chunks.jsonl").open(encoding="utf-8")]
    vectors = np.load(HERE / "embeddings.npy", mmap_mode="r")
    if len(chunks) != len(vectors):
        raise SystemExit(f"{len(chunks)} chunks but {len(vectors)} vectors")
    if limit:
        chunks = chunks[:limit]

    client = chromadb.PersistentClient(path=str(db))
    collection = client.get_or_create_collection(
        COLLECTION, embedding_function=None,
        metadata={"hnsw:space": "cosine", "embed_model": "BAAI/bge-m3"})
    step = min(5000, client.get_max_batch_size())
    for start in range(0, len(chunks), step):
        part = chunks[start:start + step]
        collection.upsert(ids=[c["id"] for c in part],
                          embeddings=np.asarray(vectors[start:start + len(part)], dtype=np.float32),
                          documents=[c["text"] for c in part],
                          metadatas=[metadata(c) for c in part])
        print(f"  {start + len(part)}/{len(chunks)}", flush=True)
    print(f"collection '{COLLECTION}' has {collection.count()} chunks in {db}")


def ask(db: Path, question: str, k: int) -> None:
    import chromadb
    from sentence_transformers import SentenceTransformer

    from normalize_uz import normalize_uz

    model = SentenceTransformer("BAAI/bge-m3")
    vector = model.encode([normalize_uz(question)], normalize_embeddings=True)
    collection = chromadb.PersistentClient(path=str(db)).get_collection(COLLECTION, embedding_function=None)
    found = collection.query(query_embeddings=vector, n_results=k)
    for doc, meta, distance in zip(found["documents"][0], found["metadatas"][0], found["distances"][0]):
        article = f", {meta['article']}-modda" if "article" in meta else ""
        print(f"\n{1 - distance:.3f}  {meta['law']}{article}\n{meta.get('url', '')}\n{doc[:300]}…")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("chroma_db"))
    ap.add_argument("--limit", type=int, help="load only the first N chunks (quick try)")
    ap.add_argument("--ask", help="after loading, search for this question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--skip-load", action="store_true", help="only --ask, the collection is already loaded")
    args = ap.parse_args()
    if not args.skip_load:
        load(args.db, args.limit)
    if args.ask:
        ask(args.db, args.ask, args.k)


if __name__ == "__main__":
    main()
