"""Remove replaced acts from a database that is already loaded (no re-embedding needed).

    python -m indexing.prune            # show what would be removed
    python -m indexing.prune --apply    # remove it
"""
import argparse
import asyncio
import json

import asyncpg

from app.config import ROOT, settings
from indexing.superseded import acts_from_chunks, find_superseded

INDEX_DIR = ROOT / "data" / "index"


async def prune(apply: bool) -> None:
    chunks = [json.loads(line) for line in (INDEX_DIR / "chunks.jsonl").open(encoding="utf-8")]
    acts = {a["doc_id"]: a for a in acts_from_chunks(chunks)}
    replaced = find_superseded(list(acts.values()))
    for old, new in sorted(replaced.items(), key=lambda kv: acts[kv[0]]["title"]):
        print(f"  {acts[old]['date']} {acts[old]['title'][:70]}  ->  replaced by {acts[new]['date']}")
    print(f"{len(replaced)} replaced acts")
    if not apply:
        print("dry run: add --apply to delete them")
        return
    conn = await asyncpg.connect(settings.database_url)
    try:
        deleted = await conn.execute("DELETE FROM chunks WHERE doc_id = ANY($1::bigint[])", list(replaced))
        print(f"deleted: {deleted}")
    finally:
        await conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    asyncio.run(prune(ap.parse_args().apply))
