"""Make a portable copy of the index for other vector databases (Chroma, etc.).

    python scripts/export_package.py            # data/index/ -> export/uz-legal-vectors/

Keeps only acts in force (drops the replaced ones, like indexing.load does), drops the embedding-only text,
and adds the Chroma import script, the query spelling normalizer and a README.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from indexing.superseded import acts_from_chunks, find_superseded  # noqa: E402

FIELDS = ("id", "doc_id", "law", "doc_type", "doc_number", "doc_date", "article", "article_title",
          "chunk_index", "text", "url")


def main():
    source, out = ROOT / "data" / "index", ROOT / "export" / "uz-legal-vectors"
    out.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(line) for line in (source / "chunks.jsonl").open(encoding="utf-8")]
    vectors = np.load(source / "embeddings.npy", mmap_mode="r")
    replaced = find_superseded(acts_from_chunks(chunks))
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] not in replaced]

    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for i in keep:
            f.write(json.dumps({k: chunks[i][k] for k in FIELDS}, ensure_ascii=False) + "\n")
    np.save(out / "embeddings.npy", np.asarray(vectors[keep], dtype=np.float16))
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    meta.update(chunks=len(keep), acts=len({chunks[i]["doc_id"] for i in keep}), dtype="float16",
                normalized=True, distance="cosine", query_prefix="")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copy(ROOT / "app" / "normalize.py", out / "normalize_uz.py")
    for name in ("import_to_chroma.py", "README.md"):
        shutil.copy(ROOT / "scripts" / "export_files" / name, out / name)
    print(f"{len(keep)} chunks of {meta['acts']} acts -> {out}")


if __name__ == "__main__":
    main()
