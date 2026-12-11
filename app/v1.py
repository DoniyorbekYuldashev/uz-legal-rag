"""JSON test API (/v1), following the "RAG API — test spetsifikatsiyasi (lex.uz)" spec.

POST /v1/rag/batch            1-10 questions -> answers, citations with verified quotes, retrieved contexts
GET  /v1/rag/batch/{batch_id} a stored result (idempotency, and the async mode for slow batches)
POST /v1/rag/query            one question, for debugging
GET  /v1/meta, /v1/health

Not supported by the data (said in /v1/meta): edition history (as_of_date), article parts, a reranker.
"""
import asyncio
import datetime
import hashlib
import hmac
import json
import logging
import re

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.batch_store import BatchRecord
from app.config import settings
from app.generator import NOT_FOUND_BY_LANGUAGE
from app.limits import DailyLimiter, RateLimiter
from app.normalize import detect_language, search_fold
from app.pipeline import RetrievalError
from app.questions import mask_personal_data
from app.retriever import Source

log = logging.getLogger("legal_rag")
LANGUAGES = ("uz-Latn", "uz-Cyrl", "ru")
TASHKENT = datetime.timezone(datetime.timedelta(hours=5))
UNSUPPORTED = {
    "as_of_date": "Ignored: the index holds one snapshot of acts in force, without edition history.",
    "edition_date": "The act's adoption date; the dataset has no edition dates.",
    "part": "Always null: the dataset has no article parts.",
    "doc_status": "Always 'amalda': replaced acts are removed from the index, not kept and marked.",
    "rerank_score": "Always null: there is no reranker.",
    "confidence": "Always null: not estimated.",
}
_REF = re.compile(r"\[(\d{1,2})\]")
_MIN_QUOTE = 12  # folded characters; shorter "quotes" prove nothing


class Options(BaseModel):
    top_k: int = Field(5, ge=1, le=20)
    return_contexts: bool = True
    return_debug: bool = False
    temperature: float | None = Field(None, ge=0, le=2)
    seed: int | None = None
    as_of_date: str | None = None
    answer_language: str = "auto"


class Item(BaseModel):
    id: str
    question: str
    language: str | None = None


class BatchRequest(BaseModel):
    run_id: str
    batch_id: str
    batch_index: int | None = None
    total_batches: int | None = None
    options: Options = Options()
    items: list[Item]


class QueryRequest(BaseModel):
    question: str
    id: str = "q"
    language: str | None = None
    options: Options = Options()


def bad_request(message: str):
    raise HTTPException(400, {"code": "VALIDATION", "message": message})


def check_items(items: list[Item], options: Options, max_items: int, max_chars: int) -> None:
    if not 1 <= len(items) <= max_items:
        bad_request(f"items must hold 1-{max_items} questions, got {len(items)}")
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        bad_request("item ids must be unique within a batch")
    for item in items:
        if not item.id.strip():
            bad_request("item id is empty")
        if not item.question.strip():
            bad_request(f"{item.id}: question is empty")
        if len(item.question) > max_chars:
            bad_request(f"{item.id}: question is longer than {max_chars} characters")
        if item.language is not None and item.language not in LANGUAGES:
            bad_request(f"{item.id}: language must be one of {', '.join(LANGUAGES)}")
    if options.answer_language not in ("auto", *LANGUAGES):
        bad_request(f"answer_language must be auto or one of {', '.join(LANGUAGES)}")


def request_hash(body: BaseModel) -> str:
    canonical = json.dumps(body.model_dump(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def now_iso() -> str:
    return datetime.datetime.now(TASHKENT).isoformat(timespec="seconds")


# ---------- turning a pipeline answer into the spec's result object ----------

def _fold(text: str) -> str:
    return re.sub(r"[^\w]+", " ", search_fold(text)).strip()


def verify_quote(quote: str, source_text: str) -> bool:
    """True when the quote really is in the source (ignoring case, apostrophe style, punctuation, spacing).
    "..." in a quote is allowed: each piece must be there."""
    pieces = [_fold(p) for p in re.split(r"\.{3}|…", quote or "")]
    pieces = [p for p in pieces if p]
    folded_source = _fold(source_text)
    return (sum(len(p) for p in pieces) >= _MIN_QUOTE
            and all(p in folded_source for p in pieces))


def _article_label(source: Source) -> str | None:
    return f"{source.article}-modda" if source.article else None


def build_citations(output: dict, sources: list[Source]) -> tuple[str, list[dict], list[int]]:
    """Citations for the [n] used in the answer and listed by the model. Numbers that point to no
    source are removed from the answer and reported, so the response never cites what wasn't retrieved."""
    answer = output["answer"]
    quotes: dict[int, list[str]] = {}
    listed: list[int] = []
    for c in output["citations"]:
        try:
            ref = int(c.get("ref"))
        except (TypeError, ValueError):
            continue
        listed.append(ref)
        if c.get("quote"):
            quotes.setdefault(ref, []).append(str(c["quote"]))

    refs = list(dict.fromkeys([int(n) for n in _REF.findall(answer)] + listed))
    invalid = [n for n in refs if not 1 <= n <= len(sources)]
    for n in invalid:
        answer = answer.replace(f"[{n}]", "")
    answer = re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", answer)).strip()

    citations = []
    for n in refs:
        if n in invalid:
            continue
        source = sources[n - 1]
        seen = source.context or source.text
        verified = next((q for q in quotes.get(n, []) if verify_quote(q, seen)), None)
        citations.append({
            "ref": n, "doc_id": f"lex:{source.doc_id}" if source.doc_id is not None else None,
            "doc_title": source.law, "doc_type": source.doc_type, "url": source.url,
            "article": _article_label(source), "part": None, "edition_date": source.doc_date,
            "doc_status": "amalda", "chunk_id": source.chunk_id,
            "quote": verified, "quote_verified": verified is not None,
        })
    return answer, citations, invalid


def build_contexts(sources: list[Source], cited: set[int]) -> list[dict]:
    return [{"rank": n, "chunk_id": s.chunk_id, "doc_id": f"lex:{s.doc_id}" if s.doc_id is not None else None,
             "doc_title": s.law, "article": _article_label(s), "url": s.url,
             "text": s.context or s.text, "includes_neighbors": s.context is not None,
             "retrieval_score": round(s.score, 4) if s.score is not None else None,
             "rerank_score": None, "used_in_answer": n in cited}
            for n, s in enumerate(sources, 1)]


def error_result(item_id: str, status: str, code: str, message: str, retryable: bool, **extra) -> dict:
    return {"id": item_id, "status": status, "answer": None, "no_answer": False, "citations": [], "contexts": [],
            "error": {"code": code, "message": message, "retryable": retryable}, **extra}


def _classify(e: Exception) -> tuple[str, str, str, bool]:
    """(status, code, message, retryable). Messages are generic: upstream details stay in the log."""
    if isinstance(e, RetrievalError):
        cause = e.__cause__
        down = isinstance(cause, (OSError, ConnectionError)) or "Connection" in type(cause).__name__
        return ("error", "INDEX_UNAVAILABLE", "Search index unavailable", True) if down else \
            ("error", "RETRIEVAL_FAILED", "Search failed", True)
    if isinstance(e, TimeoutError):
        return "timeout", "LLM_TIMEOUT", f"Generation exceeded {settings.answer_timeout_seconds}s", True
    text = str(e).lower()
    if "context_length" in text or "maximum context" in text:
        return "error", "CONTEXT_TOO_LONG", "Question and sources exceed the model's context", False
    return "error", "LLM_ERROR", "Answer generation failed", True


async def answer_item(pipeline, item: Item, options: Options) -> dict:
    """Never raises: a failing question becomes a result with status error/timeout."""
    language = item.language or detect_language(item.question)
    answer_language = language if options.answer_language == "auto" else options.answer_language
    question = mask_personal_data(item.question.strip())
    try:
        found = await pipeline.answer_once(question, top_k=options.top_k, language=answer_language,
                                           temperature=options.temperature, seed=options.seed)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log.exception("v1 question %s failed", item.id)
        status, code, message, retryable = _classify(e)
        return error_result(item.id, status, code, message, retryable, question_language=language)

    sources, output = found["sources"], found["output"]
    if output is None or output["no_answer"]:
        answer, citations, invalid = (output or {}).get("answer") or NOT_FOUND_BY_LANGUAGE[answer_language], [], []
        no_answer = True
    else:
        answer, citations, invalid = build_citations(output, sources)
        no_answer = False
    cited = {c["ref"] for c in citations}
    result = {
        "id": item.id, "status": "no_answer" if no_answer else "ok", "answer": answer,
        "question_language": language, "answer_language": answer_language, "no_answer": no_answer,
        "confidence": None, "citations": citations,
        "contexts": build_contexts(sources, cited) if options.return_contexts else [],
        "timing": found["timing"],
        "usage": (output or {}).get("usage"),
        "error": None,
    }
    if options.return_debug:
        result["debug"] = {"rewritten_query": found["query"], "retrieved_total": len(sources),
                           "candidates": settings.search_candidates, "invalid_refs": invalid,
                           "quotes_verified": sum(c["quote_verified"] for c in citations),
                           "format_error": (output or {}).get("format_error", False),
                           "sampling_applied": (output or {}).get("sampling_applied")}
    return result


def summarize(results: list[dict]) -> dict:
    statuses = [r["status"] for r in results]
    return {"total": len(results), "ok": statuses.count("ok"), "no_answer": statuses.count("no_answer"),
            "error": statuses.count("error"), "timeout": statuses.count("timeout")}


def warnings_for(options: Options) -> list[str]:
    return [UNSUPPORTED["as_of_date"]] if options.as_of_date else []


def needs_retry(result: dict) -> bool:
    return bool((result.get("error") or {}).get("retryable"))


def retry_wanted(record: BatchRecord) -> bool:
    """A resent batch_id is answered again only where the last attempt failed in a retryable way."""
    if record.status == "failed":
        return True
    return record.status == "completed" and any(needs_retry(r) for r in (record.response or {}).get("results", []))


async def run_batch(pipeline, body: BatchRequest, previous: dict | None = None) -> dict:
    """Answers every item; with `previous`, keeps its good results and redoes only the retryable failures."""
    received, start = now_iso(), asyncio.get_running_loop().time()
    kept = {r["id"]: r for r in (previous or {}).get("results", []) if not needs_retry(r)}

    async def one(item: Item) -> dict:
        return kept[item.id] if item.id in kept else await answer_item(pipeline, item, body.options)

    results = await asyncio.gather(*(one(item) for item in body.items))
    return {"run_id": body.run_id, "batch_id": body.batch_id, "batch_index": body.batch_index,
            "total_batches": body.total_batches, "status": "completed", "system": pipeline.system,
            "timing": {"received_at": received, "completed_at": now_iso(),
                       "total_ms": round(1000 * (asyncio.get_running_loop().time() - start))},
            "summary": summarize(results), "warnings": warnings_for(body.options), "results": results}


# ---------- routes ----------

def register(app: FastAPI) -> None:
    rate = RateLimiter(settings.api_batches_per_minute)
    daily = DailyLimiter(settings.api_daily_question_limit, 10 ** 9)
    running: dict[str, asyncio.Task] = {}

    def api_key(request: Request) -> str:
        """Returns a short id of the key (never the key itself) for logs and batch ownership."""
        header = request.headers.get("authorization", "")
        scheme, _, key = header.partition(" ")
        if scheme.lower() != "bearer" or not key.strip():
            raise HTTPException(401, {"code": "UNAUTHORIZED", "message": "Authorization: Bearer <API_KEY> required"})
        key = key.strip()
        if not any(hmac.compare_digest(key, k) for k in settings.api_keys):
            raise HTTPException(403, {"code": "FORBIDDEN", "message": "Invalid API key"})
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    def throttle(key_id: str, questions: int) -> None:
        wait = rate.retry_after(key_id)
        if wait:
            raise HTTPException(429, {"code": "RATE_LIMITED", "message": "Too many requests"},
                                headers={"Retry-After": str(wait)})
        if not daily.allow(key_id, questions):
            raise HTTPException(429, {"code": "DAILY_LIMIT", "message": "Daily question limit reached"},
                                headers={"Retry-After": "3600"})

    def processing(batch_id: str, run_id: str | None = None) -> JSONResponse:
        return JSONResponse({"run_id": run_id, "batch_id": batch_id, "status": "processing"}, status_code=202)

    def stored(record: BatchRecord) -> JSONResponse:
        if record.status == "processing":
            return processing(record.batch_id)
        return JSONResponse(record.response, status_code=200)

    async def wait_for(task: asyncio.Task, batch_id: str, run_id: str) -> JSONResponse:
        # shield: if the client gives up, the batch still finishes and is saved for GET.
        done, _ = await asyncio.wait({asyncio.shield(task)}, timeout=settings.batch_sync_seconds)
        if done:
            return JSONResponse(task.result(), status_code=200)
        return processing(batch_id, run_id)

    async def process(body: BatchRequest, previous: dict | None = None) -> dict:
        store = app.state.batch_store
        try:
            response = await run_batch(app.state.pipeline, body, previous)
            status = "completed"
        except Exception:
            log.exception("batch %s failed", body.batch_id)
            response = {"run_id": body.run_id, "batch_id": body.batch_id, "status": "failed",
                        "error": {"code": "BATCH_FAILED", "message": "Batch processing failed", "retryable": True}}
            status = "failed"
        try:
            await store.finish(body.batch_id, status, response)
        except Exception:
            log.exception("could not save batch %s", body.batch_id)
        finally:
            running.pop(body.batch_id, None)
        log.info(json.dumps({"event": "batch", "run_id": body.run_id, "batch_id": body.batch_id, "status": status,
                             **({"summary": response["summary"]} if "summary" in response else {})}))
        return response

    @app.post("/v1/rag/batch")
    async def batch(body: BatchRequest, key_id: str = Depends(api_key)):
        check_items(body.items, body.options, 10, settings.api_max_question_chars)
        if not body.batch_id.strip() or not body.run_id.strip():
            bad_request("run_id and batch_id are required")
        store, digest = app.state.batch_store, request_hash(body)

        for _ in range(2):  # a second pass covers two identical requests racing to create the batch
            record = await store.get(body.batch_id)
            if record is not None:
                if record.key_id != key_id or record.request_hash != digest:
                    raise HTTPException(409, {"code": "CONFLICT",
                                              "message": "batch_id was already used with different content"})
                if record.status == "processing" and body.batch_id in running:
                    return await wait_for(running[body.batch_id], body.batch_id, body.run_id)
                if retry_wanted(record):
                    throttle(key_id, len(body.items))
                if retry_wanted(record) and await store.restart(body.batch_id):
                    task = asyncio.create_task(process(body, record.response))
                    running[body.batch_id] = task
                    return await wait_for(task, body.batch_id, body.run_id)
                return stored(record)
            throttle(key_id, len(body.items))
            if await store.create(body.batch_id, key_id, digest):
                task = asyncio.create_task(process(body))
                running[body.batch_id] = task
                return await wait_for(task, body.batch_id, body.run_id)
        raise HTTPException(409, {"code": "CONFLICT", "message": "batch_id is being created by another request"})

    @app.get("/v1/rag/batch/{batch_id}")
    async def get_batch(batch_id: str, key_id: str = Depends(api_key)):
        record = await app.state.batch_store.get(batch_id)
        if record is None or record.key_id != key_id:
            raise HTTPException(404, {"code": "NOT_FOUND", "message": "No such batch"})
        return stored(record)

    @app.post("/v1/rag/query")
    async def query(body: QueryRequest, key_id: str = Depends(api_key)):
        item = Item(id=body.id, question=body.question, language=body.language)
        check_items([item], body.options, 1, settings.api_max_question_chars)
        throttle(key_id, 1)
        result = await answer_item(app.state.pipeline, item, body.options)
        return {"system": app.state.pipeline.system, "warnings": warnings_for(body.options), "result": result}

    @app.get("/v1/meta")
    async def meta():
        return {**app.state.pipeline.system,
                "limits": {"max_items": 10, "max_question_chars": settings.api_max_question_chars,
                           "sync_timeout_seconds": settings.batch_sync_seconds,
                           "batches_per_minute": settings.api_batches_per_minute,
                           "daily_questions_per_key": settings.api_daily_question_limit,
                           "result_retention_days": settings.batch_retention_days},
                "languages": list(LANGUAGES), "not_supported": UNSUPPORTED}

    @app.get("/v1/health")
    async def health():
        try:
            await app.state.batch_store.ping()
        except Exception:
            return JSONResponse({"status": "unavailable", "database": "down"}, status_code=503)
        return {"status": "ok", "database": "ok"}
