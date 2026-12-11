"""HTTP API: /ask streams answers (SSE) for the chat, /search returns sources only, /v1 is the JSON test
API (app/v1.py), / and /chat serve the pages."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from app import v1
from app.batch_store import MemoryBatchStore, PgBatchStore
from app.config import DATASET, DATASET_REVISION, PIPELINE_VERSION, ROOT, settings
from app.limits import DailyLimiter
from app.questions import mask_personal_data, split_questions

logging.basicConfig(level=logging.INFO, format="%(message)s")


class HistoryTurn(BaseModel):
    question: str
    answer: str


class QuestionsRequest(BaseModel):
    """Either a free-form message (split automatically) or an explicit list of questions.

    `history` holds the chat's earlier questions and answers, oldest first; only the last
    CONTEXT_TURNS are used. Chats live in the browser, so the client sends them each time.
    """
    message: str | None = None
    questions: list[str] | None = None
    history: list[HistoryTurn] | None = None


def resolve_history(request: QuestionsRequest, turns: int) -> list[dict]:
    recent = (request.history or [])[-turns:] if turns > 0 else []
    return [{"question": mask_personal_data(t.question.strip())[:1000],
             "answer": mask_personal_data(t.answer.strip())[:2000]}
            for t in recent if t.question.strip() and t.answer.strip()]


def resolve_questions(request: QuestionsRequest, max_questions: int, max_chars: int) -> list[str]:
    raw = request.questions if request.questions is not None else split_questions(request.message or "")
    questions = [mask_personal_data(q.strip()) for q in raw if q.strip()]
    if not questions:
        raise HTTPException(422, "Savol kiritilmadi")
    if len(questions) > max_questions:
        raise HTTPException(422, f"Bir martada koʻpi bilan {max_questions} ta savol yuborish mumkin")
    if any(len(q) > max_chars for q in questions):
        raise HTTPException(422, f"Savol {max_chars} belgidan oshmasligi kerak")
    return questions


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def system_info(pool) -> dict:
    """Versions reported with every /v1 answer, so test runs can be compared."""
    meta = {r["key"]: r["value"] for r in await pool.fetch("SELECT key, value FROM index_meta")}
    chunks = await pool.fetchval("SELECT count(*) FROM chunks")
    acts = await pool.fetchval("SELECT count(DISTINCT doc_id) FROM chunks")
    return {"pipeline_version": PIPELINE_VERSION, "llm_model": settings.llm_model,
            "embedding_model": settings.embed_model, "reranker": None, "search_mode": settings.search_mode,
            "top_k_default": settings.top_k, "neighbor_top_n": settings.neighbor_top_n,
            "index_version": meta.get("index_version") or f"{DATASET_REVISION[:7]}-{chunks}",
            "lex_snapshot_date": settings.lex_snapshot_date, "dataset": f"{DATASET}@{DATASET_REVISION[:7]}",
            "chunks": chunks, "acts": acts}


async def build_pipeline():
    """Connect the real parts. Refuses to start if the index was built with another model."""
    import asyncpg

    from app.embedder import MicroBatcher, load_model, query_encoder
    from app.generator import OpenAIGenerator
    from app.pipeline import Pipeline
    from app.retriever import Retriever

    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    pool = await asyncpg.create_pool(settings.database_url, min_size=2, max_size=10)
    indexed_model = await pool.fetchval("SELECT value FROM index_meta WHERE key = 'embed_model'")
    if indexed_model != settings.embed_model:
        raise RuntimeError(f"Index was built with {indexed_model}, but EMBED_MODEL is {settings.embed_model}")

    model = await asyncio.to_thread(load_model)
    batcher = MicroBatcher(query_encoder(model), settings.embed_batch_size, settings.embed_max_wait_ms / 1000)
    batcher.start()
    retriever = Retriever(pool, settings.search_mode, settings.top_k, settings.search_candidates,
                          settings.keyword_weight, settings.neighbor_top_n)
    generator = OpenAIGenerator(settings.openai_api_key, settings.llm_model, settings.openai_base_url,
                                settings.llm_temperature)
    pipeline = Pipeline(batcher, retriever, generator, settings.max_parallel_answers,
                        settings.answer_timeout_seconds, settings.followup_suggestions)
    pipeline.system = await system_info(pool)

    async def close():
        await batcher.stop()
        await pool.close()

    return pipeline, close


def create_app(pipeline=None, batch_store=None) -> FastAPI:
    """Pass a pipeline (and a batch store) to run without a database or model (tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        close = None
        app.state.pipeline = pipeline
        app.state.batch_store = batch_store or MemoryBatchStore()
        if pipeline is None:
            app.state.pipeline, close = await build_pipeline()
            app.state.batch_store = PgBatchStore(app.state.pipeline.retriever.pool)
        await app.state.batch_store.init(settings.batch_retention_days)
        yield
        if close:
            await close()

    app = FastAPI(title="Uzbek Legal RAG", lifespan=lifespan)
    limiter = DailyLimiter(settings.daily_question_limit, settings.global_daily_question_limit)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        """The /v1 spec wants 400 for a malformed request; the chat API keeps FastAPI's 422."""
        if request.url.path.startswith("/v1/"):
            first = exc.errors()[0] if exc.errors() else {}
            where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
            return JSONResponse({"detail": {"code": "VALIDATION", "message": f"{where}: {first.get('msg', 'invalid')}"}},
                                status_code=400)
        return await request_validation_exception_handler(request, exc)

    v1.register(app)

    def checked_questions(body: QuestionsRequest, request: Request) -> list[str]:
        questions = resolve_questions(body, settings.max_questions, settings.max_question_chars)
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client, len(questions)):
            raise HTTPException(429, "Bugungi savollar limiti tugadi")
        return questions

    @app.post("/ask")
    async def ask(body: QuestionsRequest, request: Request):
        questions = checked_questions(body, request)
        history = resolve_history(body, settings.context_turns)

        async def events():
            async for event, data in app.state.pipeline.stream(questions, history):
                yield sse(event, data)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/search")
    async def search(body: QuestionsRequest, request: Request):
        questions = checked_questions(body, request)
        history = resolve_history(body, settings.context_turns)
        found = await asyncio.gather(*(app.state.pipeline.retrieve(q, history) for q in questions))
        return {"results": [{"qid": i, "question": q, "search_query": query,
                             "sources": [s.public(n) for n, s in enumerate(sources, 1)]}
                            for i, (q, (sources, _, query)) in enumerate(zip(questions, found))]}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/")
    async def about():
        return FileResponse(ROOT / "web" / "about.html")

    @app.get("/chat")
    async def chat():
        return FileResponse(ROOT / "web" / "chat.html")

    @app.get("/theme.css")
    async def theme():
        return FileResponse(ROOT / "web" / "theme.css", media_type="text/css")

    return app


app = create_app()
