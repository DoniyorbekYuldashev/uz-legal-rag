"""Search the law chunks: by meaning (pgvector), by keywords (Postgres full text), or both."""
import asyncio
from dataclasses import asdict, dataclass, replace

from app.db import vector_literal
from app.normalize import keyword_tokens

_COLUMNS = "id, parent_id, chunk_index, law, doc_date, article, article_title, text, url, doc_id, doc_type"

_VECTOR_SQL = f"""
SELECT {_COLUMNS}, 1 - (embedding <=> $1::halfvec) AS score FROM chunks
ORDER BY embedding <=> $1::halfvec
LIMIT $2
"""

# 'simple' config: Postgres has no Uzbek stemmer. Words are OR-ed; ranking prefers more matches.
_KEYWORD_SQL = f"""
SELECT {_COLUMNS}, ts_rank_cd(tsv, query) AS score FROM chunks, to_tsquery('simple', $1) AS query
WHERE tsv @@ query
ORDER BY ts_rank_cd(tsv, query) DESC
LIMIT $2
"""

_NEIGHBORS_SQL = """
SELECT text FROM chunks
WHERE parent_id = $1 AND chunk_index BETWEEN $2 AND $3
ORDER BY chunk_index
"""


@dataclass(frozen=True)
class Source:
    id: str
    parent_id: str
    chunk_index: int
    law: str
    doc_date: str | None
    article: str | None
    article_title: str | None
    text: str
    url: str | None
    context: str | None = None  # the match plus its adjacent chunks; this is what the LLM reads
    doc_id: int | None = None  # lex.uz document number
    doc_type: str | None = None
    score: float | None = None  # cosine similarity (vector) or text rank (keyword); hybrid keeps the vector one

    @property
    def title(self) -> str:
        return f"{self.law}, {self.article}-modda" if self.article else self.law

    @property
    def chunk_id(self) -> str:
        """Stable across re-indexing of the same dataset: lex.uz document, article, piece."""
        if self.doc_id is None:
            return self.id
        article = f"art-{self.article}" if self.article else "whole"
        return f"lex:{self.doc_id}#{article}#p{self.chunk_index}"

    def public(self, n: int) -> dict:
        """What the client sees: the source number used in citations, without the full text."""
        data = asdict(self)
        data.update(n=n, title=self.title, snippet=self.text[:300])
        del data["text"], data["context"]
        return data


def rrf(ranked_lists: list[list[Source]], weights: list[float], k: int = 60) -> list[Source]:
    """Reciprocal Rank Fusion: each list votes weight / (k + rank); high in both lists wins."""
    scores: dict[str, float] = {}
    by_id: dict[str, Source] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, source in enumerate(ranked, 1):
            scores[source.id] = scores.get(source.id, 0.0) + weight / (k + rank)
            by_id.setdefault(source.id, source)
    return [by_id[i] for i in sorted(scores, key=lambda i: -scores[i])]


class Retriever:
    def __init__(self, pool, mode: str, top_k: int, candidates: int, keyword_weight: float,
                 neighbor_top_n: int = 0):
        if mode not in ("vector", "keyword", "hybrid"):
            raise ValueError(f"SEARCH_MODE must be vector, keyword or hybrid, not {mode!r}")
        self.pool = pool
        self.mode = mode
        self.top_k = top_k
        self.candidates = candidates
        self.keyword_weight = keyword_weight
        self.neighbor_top_n = neighbor_top_n

    async def _with_neighbors(self, source: Source) -> Source:
        rows = await self.pool.fetch(_NEIGHBORS_SQL, source.parent_id, source.chunk_index - 1, source.chunk_index + 1)
        return replace(source, context="\n\n".join(r["text"] for r in rows))

    async def _add_context(self, sources: list[Source]) -> list[Source]:
        best = await asyncio.gather(*(self._with_neighbors(s) for s in sources[:self.neighbor_top_n]))
        return list(best) + sources[self.neighbor_top_n:]

    async def _vector(self, vector) -> list[Source]:
        rows = await self.pool.fetch(_VECTOR_SQL, vector_literal(vector), self.candidates)
        return [Source(**dict(r)) for r in rows]

    async def _keyword(self, question: str) -> list[Source]:
        tokens = keyword_tokens(question)  # only \w+ tokens, so the tsquery syntax is always valid
        if not tokens:
            return []
        rows = await self.pool.fetch(_KEYWORD_SQL, " | ".join(tokens), self.candidates)
        return [Source(**dict(r)) for r in rows]

    async def search(self, question: str, vector, top_k: int | None = None) -> list[Source]:
        if self.mode == "vector":
            found = await self._vector(vector)
        elif self.mode == "keyword":
            found = await self._keyword(question)
        else:
            by_meaning, by_keyword = await asyncio.gather(self._vector(vector), self._keyword(question))
            found = rrf([by_meaning, by_keyword], [1.0, self.keyword_weight])
        return await self._add_context(found[:top_k or self.top_k])
