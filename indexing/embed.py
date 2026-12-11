"""Step 1 of indexing (run on the GPU): corpus -> chunks + vectors, saved to data/index/.

    python -m indexing.embed                     # whole corpus
    python -m indexing.embed --limit 2000        # quick test on a slice
    python -m indexing.embed --batch-size 16     # if the shared GPU runs out of memory

No database is needed here; indexing.load puts the result into Postgres on any machine.
"""
import argparse
import json
import time

from app.config import DATASET, DATASET_REVISION, ROOT, settings  # first: sets HF_HOME before the HF libraries read it
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from app.embedder import encode, load_model
from app.normalize import normalize_uz
from indexing.chunker import chunk_row
from indexing.superseded import find_superseded

INDEX_DIR = ROOT / "data" / "index"
BLOCK_SIZE = 4096


def load_chunks(limit: int | None) -> list[dict]:
    path = hf_hub_download(DATASET, "articles/train-00000-of-00001.parquet", repo_type="dataset",
                           revision=DATASET_REVISION)
    df = pd.read_parquet(path)
    df = df[df.quality_flag.fillna("") != "too-short"].drop_duplicates(["id", "article_text"])
    acts = df.groupby("doc_id").agg(title=("doc_title", "first"), date=("doc_date", "first"),
                                    type=("doc_type", "first"), rows=("id", "size")).reset_index()
    replaced = find_superseded([{**a, "doc_id": int(a["doc_id"])} for a in acts.to_dict("records")])
    df = df[~df.doc_id.astype(int).isin(replaced)]
    chunks = []
    for row_number, row in enumerate(df.to_dict("records")):
        chunks.extend(chunk_row(row, row_number))
        if limit and len(chunks) >= limit:
            return chunks[:limit]
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="embed only the first N chunks")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(args.limit)
    print(f"{len(chunks)} chunks; embedding with {settings.embed_model}", flush=True)
    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    model = load_model()
    vectors = np.lib.format.open_memmap(INDEX_DIR / "embeddings.npy", mode="w+", dtype=np.float16,
                                        shape=(len(chunks), settings.embed_dim))
    start = time.perf_counter()
    for i in range(0, len(chunks), BLOCK_SIZE):
        texts = [normalize_uz(c["embed_text"]) for c in chunks[i:i + BLOCK_SIZE]]
        vectors[i:i + len(texts)] = encode(model, texts, batch_size=args.batch_size)
        vectors.flush()
        done = i + len(texts)
        elapsed = time.perf_counter() - start
        print(f"  {done}/{len(chunks)}  {elapsed / 60:.1f} min, ~{elapsed / done * (len(chunks) - done) / 60:.1f} min left",
              flush=True)

    (INDEX_DIR / "meta.json").write_text(json.dumps({
        "embed_model": settings.embed_model, "embed_dim": settings.embed_dim, "chunks": len(chunks)}, indent=1))
    print(f"saved to {INDEX_DIR}. Next: python -m indexing.load")


if __name__ == "__main__":
    main()
