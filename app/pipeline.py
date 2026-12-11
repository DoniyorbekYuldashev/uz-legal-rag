"""Answer many questions at once and merge their progress into one ordered stream of events.

Each question is its own task: (rewrite with chat history) -> embed (shared batches) -> search ->
generate -> suggest follow-ups. Tasks push events into one queue, so the client sees all answers
grow together, each piece tagged with its qid.
"""
import asyncio
import json
import logging
import time
from typing import AsyncIterator

from app.generator import NOT_FOUND
from app.retriever import Source

log = logging.getLogger("legal_rag")
_FINISHED = object()
HELPER_TIMEOUT = 15  # seconds for the small rewrite / suggestion calls; they are optional


class RetrievalError(Exception):
    """Search failed (database down, embedding error); the cause is chained."""


class Pipeline:
    def __init__(self, batcher, retriever, generator, max_parallel_answers: int, answer_timeout: float,
                 followups: int = 0):
        self.batcher = batcher
        self.retriever = retriever
        self.generator = generator
        self.answer_timeout = answer_timeout
        self.followups = followups
        # Shared by all users: questions above the limit wait their turn instead of failing.
        self.answer_slots = asyncio.Semaphore(max_parallel_answers)
        self.system: dict = {}  # versions of the parts, reported by the JSON API

    async def search_query(self, question: str, history: list[dict]) -> str:
        """A follow-up like "Uni boʻlib olsa boʻladimi?" finds nothing on its own: make it standalone."""
        if not history:
            return question
        try:
            return await asyncio.wait_for(self.generator.rewrite(question, history), HELPER_TIMEOUT)
        except Exception:
            log.warning("rewrite failed, searching with the question as asked", exc_info=True)
            return question

    async def retrieve(self, question: str, history: list[dict] = (),
                       top_k: int | None = None) -> tuple[list[Source], dict, str]:
        start = time.perf_counter()
        query = await self.search_query(question, history)
        rewritten = time.perf_counter()
        vector = await self.batcher.embed(query)
        embedded = time.perf_counter()
        sources = await (self.retriever.search(query, vector, top_k=top_k) if top_k
                         else self.retriever.search(query, vector))
        return sources, {"rewrite_ms": round(1000 * (rewritten - start)),
                         "embed_ms": round(1000 * (embedded - rewritten)),
                         "search_ms": round(1000 * (time.perf_counter() - embedded))}, query

    async def answer_once(self, question: str, *, top_k: int | None = None, language: str = "uz-Latn",
                          temperature: float | None = None, seed: int | None = None) -> dict:
        """Not streamed, for the JSON API: sources plus the model's JSON answer. Shares the answer slots
        with the chat, so test runs and users together stay under MAX_PARALLEL_ANSWERS."""
        start = time.perf_counter()
        try:
            sources, timings, query = await self.retrieve(question, top_k=top_k)
        except Exception as e:
            raise RetrievalError(str(e)) from e
        retrieval_ms = round(1000 * (time.perf_counter() - start))
        output, generation_ms = None, None
        if sources:
            async with self.answer_slots:
                generating = time.perf_counter()
                async with asyncio.timeout(self.answer_timeout):
                    output = await self.generator.answer(question, sources, language, temperature, seed)
                generation_ms = round(1000 * (time.perf_counter() - generating))
        return {"sources": sources, "query": query, "output": output,
                "timing": {**timings, "retrieval_ms": retrieval_ms, "rerank_ms": None, "generation_ms": generation_ms,
                           "total_ms": round(1000 * (time.perf_counter() - start))}}

    async def _suggestions(self, question: str, answer: str) -> list[str]:
        try:
            return await asyncio.wait_for(self.generator.suggest(question, answer, self.followups), HELPER_TIMEOUT)
        except Exception:
            log.warning("follow-up suggestions failed", exc_info=True)
            return []

    async def _answer(self, qid: int, question: str, history: list[dict], emit) -> None:
        start = time.perf_counter()
        sources, timings, query = await self.retrieve(question, history)
        await emit("sources", {"qid": qid, "search_query": query,
                               "sources": [s.public(n) for n, s in enumerate(sources, 1)]})

        usage, first_token_ms, answer = None, None, ""
        if not sources:
            answer = NOT_FOUND
            await emit("token", {"qid": qid, "text": NOT_FOUND})
        else:
            async with self.answer_slots:
                async with asyncio.timeout(self.answer_timeout):
                    async for kind, value in self.generator.stream(question, sources, history):
                        if kind == "usage":
                            usage = value
                            continue
                        if first_token_ms is None:
                            first_token_ms = round(1000 * (time.perf_counter() - start))
                        answer += value
                        await emit("token", {"qid": qid, "text": value})

        if self.followups and sources and answer.strip() != NOT_FOUND:
            suggestions = await self._suggestions(question, answer)
            if suggestions:
                await emit("suggestions", {"qid": qid, "questions": suggestions})

        stats = {**timings, "first_token_ms": first_token_ms,
                 "total_ms": round(1000 * (time.perf_counter() - start)), "usage": usage}
        await emit("done", {"qid": qid, **stats})
        log.info(json.dumps({"event": "answered", "qid": qid, "question": question, "search_query": query,
                             "history_turns": len(history), "sources": [s.id for s in sources], **stats},
                            ensure_ascii=False))

    async def stream(self, questions: list[str], history: list[dict] = ()) -> AsyncIterator[tuple[str, dict]]:
        """Yields (event, data). One failing question only produces an `error` for that qid."""
        queue: asyncio.Queue = asyncio.Queue()

        async def emit(event: str, data: dict) -> None:
            await queue.put((event, data))

        async def run(qid: int, question: str) -> None:
            try:
                await self._answer(qid, question, list(history), emit)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.exception("question %s failed", qid)
                detail = "Vaqt tugadi" if isinstance(e, TimeoutError) else "Javob olishda xatolik yuz berdi"
                await emit("error", {"qid": qid, "message": detail})
            finally:
                queue.put_nowait(_FINISHED)

        yield "start", {"questions": [{"qid": i, "question": q} for i, q in enumerate(questions)]}
        tasks = [asyncio.create_task(run(i, q)) for i, q in enumerate(questions)]
        try:
            remaining = len(tasks)
            while remaining:
                item = await queue.get()
                if item is _FINISHED:
                    remaining -= 1
                else:
                    yield item
            yield "end", {}
        finally:  # client disconnected: stop paying for answers nobody will read
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
