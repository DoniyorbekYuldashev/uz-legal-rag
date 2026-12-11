"""Saved /v1 batch results: the same batch_id returns the stored answer instead of asking OpenAI again."""
import datetime
import json
from dataclasses import dataclass

TABLE_SQL = """
CREATE TABLE IF NOT EXISTS rag_batches (
    batch_id     text PRIMARY KEY,
    key_id       text NOT NULL,
    request_hash text NOT NULL,
    status       text NOT NULL,
    response     jsonb,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
)
"""


@dataclass
class BatchRecord:
    batch_id: str
    key_id: str
    request_hash: str
    status: str  # processing | completed | failed
    response: dict | None


def interrupted(batch_id: str) -> dict:
    return {"batch_id": batch_id, "status": "failed",
            "error": {"code": "INTERRUPTED", "message": "Server restarted while processing", "retryable": True}}


class MemoryBatchStore:
    """For tests and runs without a database."""

    def __init__(self):
        self.records: dict[str, BatchRecord] = {}

    async def init(self, retention_days: int) -> None:
        pass

    async def ping(self) -> None:
        pass

    async def get(self, batch_id: str) -> BatchRecord | None:
        return self.records.get(batch_id)

    async def create(self, batch_id: str, key_id: str, request_hash: str) -> bool:
        if batch_id in self.records:
            return False
        self.records[batch_id] = BatchRecord(batch_id, key_id, request_hash, "processing", None)
        return True

    async def restart(self, batch_id: str) -> bool:
        record = self.records.get(batch_id)
        if record is None or record.status == "processing":
            return False
        record.status = "processing"
        return True

    async def finish(self, batch_id: str, status: str, response: dict) -> None:
        record = self.records[batch_id]
        record.status, record.response = status, response


class PgBatchStore:
    def __init__(self, pool):
        self.pool = pool

    async def init(self, retention_days: int) -> None:
        """Create the table, drop results older than the retention period, and fail batches a restart cut off."""
        await self.pool.execute(TABLE_SQL)
        cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=retention_days)
        await self.pool.execute("DELETE FROM rag_batches WHERE created_at < $1", cutoff)
        for row in await self.pool.fetch("SELECT batch_id FROM rag_batches WHERE status = 'processing'"):
            await self.finish(row["batch_id"], "failed", interrupted(row["batch_id"]))

    async def ping(self) -> None:
        await self.pool.fetchval("SELECT 1")

    async def get(self, batch_id: str) -> BatchRecord | None:
        row = await self.pool.fetchrow(
            "SELECT batch_id, key_id, request_hash, status, response FROM rag_batches WHERE batch_id = $1", batch_id)
        if row is None:
            return None
        return BatchRecord(row["batch_id"], row["key_id"], row["request_hash"], row["status"],
                           json.loads(row["response"]) if row["response"] else None)

    async def create(self, batch_id: str, key_id: str, request_hash: str) -> bool:
        created = await self.pool.fetchval(
            """INSERT INTO rag_batches (batch_id, key_id, request_hash, status) VALUES ($1, $2, $3, 'processing')
               ON CONFLICT (batch_id) DO NOTHING RETURNING batch_id""", batch_id, key_id, request_hash)
        return created is not None

    async def restart(self, batch_id: str) -> bool:
        """Marks a finished batch as processing again; False if another request already did."""
        restarted = await self.pool.fetchval(
            """UPDATE rag_batches SET status = 'processing', updated_at = now()
               WHERE batch_id = $1 AND status <> 'processing' RETURNING batch_id""", batch_id)
        return restarted is not None

    async def finish(self, batch_id: str, status: str, response: dict) -> None:
        await self.pool.execute(
            "UPDATE rag_batches SET status = $2, response = $3::jsonb, updated_at = now() WHERE batch_id = $1",
            batch_id, status, json.dumps(response, ensure_ascii=False))
