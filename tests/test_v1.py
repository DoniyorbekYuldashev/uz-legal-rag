"""The /v1 JSON test API: auth, validation, citations with verified quotes, errors, idempotency, async mode."""
import asyncio
import dataclasses
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import v1
from app.embedder import MicroBatcher
from app.generator import NOT_FOUND_BY_LANGUAGE, parse_answer_json
from app.limits import RateLimiter
from app.main import create_app
from app.normalize import detect_language, normalize_query
from app.pipeline import Pipeline
from app.retriever import Source

KEY = "test-key-123"
AUTH = {"Authorization": f"Bearer {KEY}"}
LAW_TEXT = "Xodimlarga kamida yigirma bir kalendar kunidan iborat yillik asosiy taʼtil beriladi."


def law_source(n=1, doc_id=12345, article="161", context=None):
    return Source(id=f"x{n}", parent_id=f"p{n}", chunk_index=0, law="Mehnat kodeksi", doc_date="2022-10-28",
                  article=article, article_title="Yillik taʼtil", text=LAW_TEXT, url=f"https://lex.uz/docs/{doc_id}",
                  context=context, doc_id=doc_id, doc_type="Kodeks", score=0.8123456)


class Retriever:
    def __init__(self, empty_for=()):
        self.empty_for = empty_for
        self.top_ks = []

    async def search(self, question, vector, top_k=None):
        self.top_ks.append(top_k)
        return [] if question in self.empty_for else [law_source(1), law_source(2, doc_id=999, article="162")]


class Generator:
    """Returns the JSON the real model is asked for. `quote` decides whether it copies the source exactly."""

    def __init__(self, delay=0.0, fail_for=(), hang_for=(), quote=LAW_TEXT[:60], no_answer_for=()):
        self.delay, self.fail_for, self.hang_for, self.quote = delay, fail_for, hang_for, quote
        self.no_answer_for = no_answer_for
        self.calls = []

    async def answer(self, question, sources, language="uz-Latn", temperature=None, seed=None):
        self.calls.append({"question": question, "language": language, "temperature": temperature, "seed": seed})
        await asyncio.sleep(self.delay)
        if question in self.fail_for:
            raise RuntimeError("secret upstream detail")
        if question in self.hang_for:
            await asyncio.sleep(60)
        if question in self.no_answer_for:
            return {"answer": "yoʻq", "no_answer": True, "citations": [], "format_error": False,
                    "usage": None, "sampling_applied": None}
        return {"answer": "Kamida 21 kun [1]. Yana bir gap [7].", "no_answer": False,
                "citations": [{"ref": 1, "quote": self.quote}, {"ref": 7, "quote": "toʻqilgan"}],
                "format_error": False, "usage": {"input_tokens": 100, "output_tokens": 20}, "sampling_applied": True}


class LazyPipeline:
    """A real Pipeline whose batcher starts inside the TestClient's event loop."""

    def __init__(self, generator=None, retriever=None, timeout=5):
        self.generator = generator or Generator()
        self.retriever = retriever or Retriever()
        self.timeout = timeout
        self.inner = None
        self.system = {"pipeline_version": "test", "llm_model": "fake"}

    async def answer_once(self, *args, **kwargs):
        if self.inner is None:
            batcher = MicroBatcher(lambda texts: np.ones((len(texts), 3), dtype=np.float32), 32, 0.005)
            batcher.start()
            self.inner = Pipeline(batcher, self.retriever, self.generator, 10, self.timeout)
        return await self.inner.answer_once(*args, **kwargs)


@pytest.fixture
def configure(monkeypatch):
    def apply(**overrides):
        monkeypatch.setattr(v1, "settings", dataclasses.replace(v1.settings, **{"api_keys": (KEY,), **overrides}))
    apply()
    return apply


def batch(batch_id="run-b01", items=None, **options):
    items = items if items is not None else [{"id": "q001", "question": "Yillik asosiy taʼtil necha kun?"},
                      {"id": "q002", "question": "Какой срок ежегодного отпуска?"}]
    return {"run_id": "run", "batch_id": batch_id, "batch_index": 1, "total_batches": 10,
            "options": {"return_debug": True, **options}, "items": items}


def client_for(pipeline=None):
    return TestClient(create_app(pipeline or LazyPipeline()))


def test_auth_is_required(configure):
    with client_for() as client:
        assert client.post("/v1/rag/batch", json=batch()).status_code == 401
        assert client.post("/v1/rag/batch", json=batch(), headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert client.get("/v1/rag/batch/x").status_code == 401
        assert client.get("/v1/health").json()["status"] == "ok"  # health and meta stay public
        assert client.get("/v1/meta").json()["not_supported"]["rerank_score"]


def test_batch_returns_spec_shaped_results_with_verified_citations(configure):
    pipeline = LazyPipeline()
    with client_for(pipeline) as client:
        response = client.post("/v1/rag/batch", json=batch(top_k=3, temperature=0, seed=42), headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed" and data["system"]["llm_model"] == "fake"
    assert data["summary"] == {"total": 2, "ok": 2, "no_answer": 0, "error": 0, "timeout": 0}
    assert [r["id"] for r in data["results"]] == ["q001", "q002"]

    first, russian = data["results"]
    assert first["status"] == "ok" and first["no_answer"] is False and first["error"] is None
    assert first["answer"] == "Kamida 21 kun [1]. Yana bir gap."  # [7] pointed to no source: removed
    assert first["debug"]["invalid_refs"] == [7]
    [citation] = first["citations"]
    assert citation["doc_id"] == "lex:12345" and citation["article"] == "161-modda"
    assert citation["chunk_id"] == "lex:12345#art-161#p0" and citation["quote_verified"] is True
    assert citation["doc_status"] == "amalda" and citation["edition_date"] == "2022-10-28" and citation["part"] is None
    contexts = first["contexts"]
    assert [c["rank"] for c in contexts] == [1, 2] and contexts[0]["used_in_answer"] and not contexts[1]["used_in_answer"]
    assert contexts[0]["retrieval_score"] == 0.8123 and contexts[0]["text"] == LAW_TEXT
    assert {c["chunk_id"] for c in first["citations"]} <= {c["chunk_id"] for c in contexts}
    assert first["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert first["timing"]["retrieval_ms"] is not None and first["timing"]["generation_ms"] is not None

    assert russian["question_language"] == "ru" and russian["answer_language"] == "ru"
    calls = {c["question"]: c for c in pipeline.generator.calls}
    assert calls["Какой срок ежегодного отпуска?"]["language"] == "ru"
    assert calls["Yillik asosiy taʼtil necha kun?"] == {"question": "Yillik asosiy taʼtil necha kun?",
                                                        "language": "uz-Latn", "temperature": 0, "seed": 42}
    assert pipeline.retriever.top_ks == [3, 3]


def test_a_quote_not_in_the_source_is_not_returned(configure):
    pipeline = LazyPipeline(generator=Generator(quote="Xodimlarga oʻttiz kun taʼtil beriladi"))
    with client_for(pipeline) as client:
        result = client.post("/v1/rag/batch", json=batch(), headers=AUTH).json()["results"][0]
    assert result["citations"][0]["quote"] is None and result["citations"][0]["quote_verified"] is False


def test_validation_errors_are_400(configure):
    with client_for() as client:
        too_many = [{"id": f"q{i}", "question": "Savol?"} for i in range(11)]
        assert client.post("/v1/rag/batch", json=batch(items=too_many), headers=AUTH).status_code == 400
        duplicate = [{"id": "q1", "question": "a?"}, {"id": "q1", "question": "b?"}]
        assert client.post("/v1/rag/batch", json=batch(items=duplicate), headers=AUTH).status_code == 400
        empty = [{"id": "q1", "question": "  "}]
        assert client.post("/v1/rag/batch", json=batch(items=empty), headers=AUTH).status_code == 400
        assert client.post("/v1/rag/batch", json=batch(items=[]), headers=AUTH).status_code == 400
        missing = client.post("/v1/rag/batch", json={"batch_id": "x", "items": []}, headers=AUTH)
        assert missing.status_code == 400 and missing.json()["detail"]["code"] == "VALIDATION"
        bad_language = batch(answer_language="en")
        assert client.post("/v1/rag/batch", json=bad_language, headers=AUTH).status_code == 400
        assert client.post("/ask", json={"questions": "not a list"}).status_code == 422  # the chat API is unchanged


def test_same_batch_id_returns_the_stored_result_and_different_content_conflicts(configure):
    pipeline = LazyPipeline()
    with client_for(pipeline) as client:
        first = client.post("/v1/rag/batch", json=batch(), headers=AUTH).json()
        again = client.post("/v1/rag/batch", json=batch(), headers=AUTH).json()
        assert again == first and len(pipeline.generator.calls) == 2  # not answered twice
        changed = batch(items=[{"id": "q001", "question": "Boshqa savol?"}])
        assert client.post("/v1/rag/batch", json=changed, headers=AUTH).status_code == 409
        assert client.get("/v1/rag/batch/run-b01", headers=AUTH).json() == first
        assert client.get("/v1/rag/batch/nope", headers=AUTH).status_code == 404


def test_other_keys_cannot_read_a_batch(configure):
    configure(api_keys=(KEY, "second-key"))
    with client_for() as client:
        client.post("/v1/rag/batch", json=batch(), headers=AUTH)
        assert client.get("/v1/rag/batch/run-b01", headers={"Authorization": "Bearer second-key"}).status_code == 404


def test_one_failing_question_does_not_fail_the_batch_and_a_resend_redoes_only_it(configure):
    generator = Generator(fail_for={"Yomon savol?"})
    pipeline = LazyPipeline(generator=generator)
    items = [{"id": "q1", "question": "Yaxshi savol?"}, {"id": "q2", "question": "Yomon savol?"}]
    with client_for(pipeline) as client:
        response = client.post("/v1/rag/batch", json=batch(items=items), headers=AUTH)
        assert response.status_code == 200
        good, bad = response.json()["results"]
        assert good["status"] == "ok"
        assert bad["status"] == "error" and bad["error"] == {"code": "LLM_ERROR", "message": "Answer generation failed",
                                                             "retryable": True}
        assert "secret" not in response.text and bad["answer"] is None and bad["citations"] == []

        generator.fail_for = set()
        retried = client.post("/v1/rag/batch", json=batch(items=items), headers=AUTH).json()
    assert [r["status"] for r in retried["results"]] == ["ok", "ok"]
    assert [c["question"] for c in generator.calls].count("Yaxshi savol?") == 1  # kept, not asked again


def test_slow_answer_times_out_as_its_own_status(configure):
    pipeline = LazyPipeline(generator=Generator(hang_for={"Sekin?"}), timeout=0.2)
    items = [{"id": "q1", "question": "Tez?"}, {"id": "q2", "question": "Sekin?"}]
    with client_for(pipeline) as client:
        results = client.post("/v1/rag/batch", json=batch(items=items), headers=AUTH).json()["results"]
    assert results[0]["status"] == "ok"
    assert results[1]["status"] == "timeout" and results[1]["error"]["code"] == "LLM_TIMEOUT"


def test_nothing_found_is_no_answer_without_calling_the_llm(configure):
    generator = Generator(no_answer_for={"Qonunda yoʻq?"})
    pipeline = LazyPipeline(generator=generator, retriever=Retriever(empty_for={"Topilmaydi?"}))
    items = [{"id": "q1", "question": "Topilmaydi?"}, {"id": "q2", "question": "Qonunda yoʻq?"}]
    with client_for(pipeline) as client:
        data = client.post("/v1/rag/batch", json=batch(items=items), headers=AUTH).json()
    empty, refused = data["results"]
    assert empty["status"] == "no_answer" and empty["no_answer"] and empty["citations"] == []
    assert empty["answer"] == NOT_FOUND_BY_LANGUAGE["uz-Latn"]
    assert refused["status"] == "no_answer" and refused["citations"] == []
    assert data["summary"]["no_answer"] == 2 and [c["question"] for c in generator.calls] == ["Qonunda yoʻq?"]


def test_slow_batch_switches_to_async_mode(configure):
    configure(batch_sync_seconds=0.05)
    pipeline = LazyPipeline(generator=Generator(delay=0.3))
    with client_for(pipeline) as client:
        accepted = client.post("/v1/rag/batch", json=batch(), headers=AUTH)
        assert accepted.status_code == 202 and accepted.json()["status"] == "processing"
        assert client.get("/v1/rag/batch/run-b01", headers=AUTH).status_code == 202
        deadline = time.time() + 5
        while (done := client.get("/v1/rag/batch/run-b01", headers=AUTH)).status_code == 202 and time.time() < deadline:
            time.sleep(0.05)
    assert done.status_code == 200 and done.json()["status"] == "completed"
    assert len(pipeline.generator.calls) == 2


def test_rate_limit_answers_429_with_retry_after(configure):
    configure(api_batches_per_minute=1)
    with client_for() as client:
        assert client.post("/v1/rag/batch", json=batch("b1"), headers=AUTH).status_code == 200
        limited = client.post("/v1/rag/batch", json=batch("b2"), headers=AUTH)
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) > 0


def test_single_query_endpoint(configure):
    with client_for() as client:
        data = client.post("/v1/rag/query", json={"question": "Taʼtil necha kun?", "options": {"as_of_date": "2026-11-01"}},
                           headers=AUTH).json()
    assert data["result"]["status"] == "ok" and data["warnings"] and data["system"]["pipeline_version"] == "test"


def test_quote_verification():
    assert v1.verify_quote("kamida yigirma bir kalendar kunidan", LAW_TEXT)
    assert v1.verify_quote("KAMIDA  yigirma bir, kalendar kunidan", LAW_TEXT)  # case, spacing, punctuation
    assert v1.verify_quote("Xodimlarga kamida ... yillik asosiy ta'til beriladi", LAW_TEXT)  # "..." and apostrophe
    assert not v1.verify_quote("kamida oʻttiz kalendar kunidan", LAW_TEXT)
    assert not v1.verify_quote("taʼtil", LAW_TEXT)  # too short to prove anything
    assert not v1.verify_quote("", LAW_TEXT)


def test_language_detection_and_russian_is_not_transliterated():
    assert detect_language("Yillik taʼtil necha kun?") == "uz-Latn"
    assert detect_language("Ишдан бўшатишда компенсация бериладими?") == "uz-Cyrl"
    assert detect_language("Какой срок исковой давности установлен Гражданским кодексом?") == "ru"
    assert normalize_query("Какой  срок   давности?") == "Какой срок давности?"
    assert normalize_query("Ишдан бўшатиш") == "Ishdan boʻshatish"


def test_answer_json_parsing():
    assert parse_answer_json('```json\n{"answer": "A [1]", "citations": [{"ref": 1, "quote": "q"}, "x"]}\n```') == {
        "answer": "A [1]", "no_answer": False, "citations": [{"ref": 1, "quote": "q"}], "format_error": False}
    broken = parse_answer_json("Oddiy matn [1]")
    assert broken["answer"] == "Oddiy matn [1]" and broken["format_error"] and broken["citations"] == []


def test_rate_limiter_window():
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert limiter.retry_after("k") == 0 and limiter.retry_after("k") == 0
    assert limiter.retry_after("k") > 0 and limiter.retry_after("other") == 0
    now[0] = 61
    assert limiter.retry_after("k") == 0


def test_chunk_id_is_stable_and_readable():
    assert law_source().chunk_id == "lex:12345#art-161#p0"
    assert law_source(article=None).chunk_id == "lex:12345#whole#p0"
    assert dataclasses.replace(law_source(), doc_id=None).chunk_id == "x1"


def test_eval_script_sends_batches_and_scores_them(configure, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_run", "scripts/eval_run.py")
    eval_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_run)

    cases = [{"id": "q1", "category": "faktik", "question": "Taʼtil necha kun?", "expected_doc_id": "lex:12345",
              "expected_article": "161-modda", "answerable": True},
             {"id": "q2", "category": "faktik", "question": "Boshqa?", "expected_doc_id": "lex:999",
              "expected_article": "162", "answerable": True},
             {"id": "q3", "category": "javobsiz", "question": "Qonunda yoʻq?", "expected_doc_id": "",
              "expected_article": "", "answerable": False}]
    pipeline = LazyPipeline(generator=Generator(no_answer_for={"Qonunda yoʻq?"}))
    with client_for(pipeline) as client:
        client.headers.update(AUTH)
        body = {"run_id": "r", "batch_id": "r-b01", "options": {"return_debug": True},
                "items": [{"id": c["id"], "question": c["question"]} for c in cases]}
        data = eval_run.send(client, body)
    (tmp_path / "b01.json").write_text(__import__("json").dumps(data), encoding="utf-8")
    overall = eval_run.score(cases, tmp_path, 5)["overall"]
    assert overall["hit5_doc"] == 1.0 and overall["hit5_article"] == 1.0
    assert overall["mrr_article"] == 0.75  # q1 at rank 1, q2 at rank 2
    assert overall["no_answer_correct"] == "1/1" and overall["false_no_answer"] == "0/2"
    assert overall["invented_sources"] == 2  # the fake answer cites [7] twice
    assert overall["error_rate"] == 0.0


def test_generator_answer_retries_without_sampling_options_the_model_rejects():
    import httpx
    from openai import BadRequestError
    from types import SimpleNamespace

    from app.generator import OpenAIGenerator

    class Completions:
        def __init__(self):
            self.requests = []

        async def create(self, **request):
            self.requests.append(request)
            if "temperature" in request:
                raise BadRequestError("Unsupported value: 'temperature'", body=None,
                                      response=httpx.Response(400, request=httpx.Request("POST", "http://x")))
            message = SimpleNamespace(content='{"answer": "21 kun [1]", "citations": [{"ref": 1, "quote": "q"}]}')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                   usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))

    generator = OpenAIGenerator("key", "m")
    completions = Completions()
    generator.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    result = asyncio.run(generator.answer("Savol?", [law_source()], "ru", temperature=0, seed=42))
    assert result["answer"] == "21 kun [1]" and result["sampling_applied"] is False
    assert result["usage"] == {"input_tokens": 10, "output_tokens": 2}
    assert completions.requests[0]["seed"] == 42 and "seed" not in completions.requests[1]
    assert completions.requests[1]["response_format"] == {"type": "json_object"}
    assert "rus tilida" in completions.requests[1]["messages"][0]["content"]
