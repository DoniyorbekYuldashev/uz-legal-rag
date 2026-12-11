"""Batching, parallel streaming and failure isolation, with fake search and a fake LLM."""
import asyncio
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from app.embedder import MicroBatcher
from app.generator import NOT_FOUND, build_messages
from app.main import create_app
from app.pipeline import Pipeline
from app.retriever import Retriever, Source, rrf


def source(i="a", url="https://lex.uz/uz/docs/-1"):
    return Source(id=i, parent_id="p" + i, chunk_index=0, law="Mehnat kodeksi", doc_date=None, article="161",
                  article_title="T", text="Matn " + i, url=url)


class FakeRetriever:
    def __init__(self, empty_for=()):
        self.empty_for = empty_for

    async def search(self, question, vector):
        return [] if question in self.empty_for else [source()]


class FakeGenerator:
    def __init__(self, delay=0.01, fail_for=(), hang_for=(), rewrite_fails=False, suggest_fails=False):
        self.delay, self.fail_for, self.hang_for = delay, fail_for, hang_for
        self.rewrite_fails, self.suggest_fails = rewrite_fails, suggest_fails
        self.running = 0
        self.peak = 0
        self.cancelled = 0
        self.histories = []
        self.rewrites = 0

    async def rewrite(self, question, history):
        self.rewrites += 1
        if self.rewrite_fails:
            raise RuntimeError("rewrite down")
        return f"{history[-1]['question']} -> {question}"

    async def suggest(self, question, answer, n):
        if self.suggest_fails:
            raise RuntimeError("suggest down")
        return [f"Keyingi {i}?" for i in range(n)]

    async def stream(self, question, sources, history=()):
        self.histories.append(list(history))
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            if question in self.fail_for:
                raise RuntimeError("secret upstream detail")
            if question in self.hang_for:
                await asyncio.sleep(60)
            for piece in ("a", "b", "c"):
                await asyncio.sleep(self.delay)
                yield "token", f"{question}:{piece} "
            yield "usage", {"prompt_tokens": 5, "completion_tokens": 3}
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.running -= 1


def fake_encoder(calls):
    def encode_fn(texts):
        calls.append(list(texts))
        return np.ones((len(texts), 3), dtype=np.float32)
    return encode_fn


def make_pipeline(generator=None, retriever=None, calls=None, parallel=10, timeout=5, followups=0):
    batcher = MicroBatcher(fake_encoder(calls if calls is not None else []), max_size=32, max_wait=0.02)
    batcher.start()
    return Pipeline(batcher, retriever or FakeRetriever(), generator or FakeGenerator(), parallel, timeout,
                    followups), batcher


async def collect(pipeline, questions, history=()):
    return [item async for item in pipeline.stream(questions, history)]


HISTORY = [{"question": "Yillik taʼtil necha kun?", "answer": "Kamida 21 kun [1]."}]


def test_follow_up_is_rewritten_for_search_and_the_answer_sees_the_history():
    async def scenario():
        calls, generator = [], FakeGenerator()
        pipeline, batcher = make_pipeline(generator=generator, calls=calls)
        events = await collect(pipeline, ["Uni boʻlib olsa boʻladimi?"], HISTORY)
        await batcher.stop()
        return calls, generator, events

    calls, generator, events = asyncio.run(scenario())
    query = "Yillik taʼtil necha kun? -> Uni boʻlib olsa boʻladimi?"
    assert calls == [[query]]  # the standalone question is what gets embedded
    assert next(d for e, d in events if e == "sources")["search_query"] == query
    assert generator.histories == [HISTORY]
    assert events[0][1]["questions"][0]["question"] == "Uni boʻlib olsa boʻladimi?"  # shown as asked


def test_without_history_there_is_no_rewrite_call():
    async def scenario():
        generator = FakeGenerator()
        pipeline, batcher = make_pipeline(generator=generator)
        events = await collect(pipeline, ["q"])
        await batcher.stop()
        return generator.rewrites, events

    rewrites, events = asyncio.run(scenario())
    assert rewrites == 0 and next(d for e, d in events if e == "sources")["search_query"] == "q"


def test_failed_rewrite_falls_back_to_the_question_as_asked():
    async def scenario():
        calls = []
        pipeline, batcher = make_pipeline(generator=FakeGenerator(rewrite_fails=True), calls=calls)
        events = await collect(pipeline, ["Uni?"], HISTORY)
        await batcher.stop()
        return calls, events

    calls, events = asyncio.run(scenario())
    assert calls == [["Uni?"]] and [e for e, _ in events].count("done") == 1


def test_follow_up_suggestions_arrive_before_done_and_failures_are_silent():
    async def scenario(generator):
        pipeline, batcher = make_pipeline(generator=generator, followups=2)
        events = await collect(pipeline, ["q"])
        await batcher.stop()
        return [e for e, _ in events], events

    names, events = asyncio.run(scenario(FakeGenerator()))
    assert names.index("suggestions") < names.index("done")
    assert next(d for e, d in events if e == "suggestions") == {"qid": 0, "questions": ["Keyingi 0?", "Keyingi 1?"]}
    names, _ = asyncio.run(scenario(FakeGenerator(suggest_fails=True)))
    assert "suggestions" not in names and "error" not in names and "done" in names


def test_no_suggestions_when_nothing_was_found():
    async def scenario():
        pipeline, batcher = make_pipeline(retriever=FakeRetriever(empty_for={"q"}), followups=2)
        events = await collect(pipeline, ["q"])
        await batcher.stop()
        return [e for e, _ in events]

    assert "suggestions" not in asyncio.run(scenario())


def test_prompt_puts_history_between_system_and_sources():
    messages = build_messages("Uni?", [source("a")], HISTORY)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == HISTORY[0]["question"] and messages[3]["content"].endswith("Savol: Uni?")


def test_helper_output_parsing():
    from app.generator import first_line, parse_suggestions

    assert first_line('\n "Yillik taʼtilni boʻlib olish mumkinmi?"\nIzoh', "x") == "Yillik taʼtilni boʻlib olish mumkinmi?"
    assert first_line("  ", "asl savol") == "asl savol"
    assert parse_suggestions("1. Birinchi savolmi?\n- Ikkinchi savolmi?\n\n3) Uchinchi?", 2) == [
        "Birinchi savolmi?", "Ikkinchi savolmi?"]


def test_questions_share_one_embedding_batch_and_answers_interleave():
    async def scenario():
        calls = []
        pipeline, batcher = make_pipeline(calls=calls)
        events = await collect(pipeline, ["q1", "q2", "q3"])
        await batcher.stop()
        return calls, events

    calls, events = asyncio.run(scenario())
    assert len(calls) == 1 and sorted(calls[0]) == ["q1", "q2", "q3"]

    names = [e for e, _ in events]
    assert names[0] == "start" and names[-1] == "end"
    assert names.count("sources") == names.count("done") == 3 and names.count("token") == 9
    tokens = [d["qid"] for e, d in events if e == "token"]
    assert tokens[:3] != [tokens[0]] * 3  # a question doesn't finish before the others begin
    text = {q: "".join(d["text"] for e, d in events if e == "token" and d["qid"] == q) for q in range(3)}
    assert text[1] == "q2:a q2:b q2:c "
    done = next(d for e, d in events if e == "done")
    assert done["usage"] == {"prompt_tokens": 5, "completion_tokens": 3} and done["first_token_ms"] is not None


def test_many_questions_take_about_as_long_as_one():
    async def scenario():
        pipeline, batcher = make_pipeline(generator=FakeGenerator(delay=0.1))
        start = time.perf_counter()
        await collect(pipeline, [f"q{i}" for i in range(10)])
        elapsed = time.perf_counter() - start
        await batcher.stop()
        return elapsed

    assert asyncio.run(scenario()) < 1.0  # 3 pieces x 0.1 s each; one at a time would take 3 s


def test_one_failure_only_affects_its_own_question():
    async def scenario():
        pipeline, batcher = make_pipeline(generator=FakeGenerator(fail_for={"bad"}))
        events = await collect(pipeline, ["ok", "bad"])
        await batcher.stop()
        return events

    events = asyncio.run(scenario())
    errors = [d for e, d in events if e == "error"]
    assert [d["qid"] for d in errors] == [1]
    assert "secret" not in errors[0]["message"]
    assert [d["qid"] for e, d in events if e == "done"] == [0]
    assert events[-1][0] == "end"


def test_embedding_failure_reports_error_and_batcher_keeps_working():
    async def scenario():
        state = {"fail": True}

        def encode_fn(texts):
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("model crashed")
            return np.ones((len(texts), 3), dtype=np.float32)

        batcher = MicroBatcher(encode_fn, 32, 0.005)
        batcher.start()
        pipeline = Pipeline(batcher, FakeRetriever(), FakeGenerator(), 10, 5)
        first = await collect(pipeline, ["q"])
        second = await collect(pipeline, ["q"])
        await batcher.stop()
        return first, second

    first, second = asyncio.run(scenario())
    assert [e for e, _ in first] == ["start", "error", "end"]
    assert "done" in [e for e, _ in second]


def test_parallel_answers_stay_under_the_limit():
    async def scenario():
        generator = FakeGenerator()
        pipeline, batcher = make_pipeline(generator=generator, parallel=2)
        events = await collect(pipeline, [f"q{i}" for i in range(6)])
        await batcher.stop()
        return generator.peak, events

    peak, events = asyncio.run(scenario())
    assert peak <= 2
    assert [e for e, _ in events].count("done") == 6


def test_slow_answer_times_out_without_blocking_others():
    async def scenario():
        pipeline, batcher = make_pipeline(generator=FakeGenerator(hang_for={"slow"}), timeout=0.2)
        events = await collect(pipeline, ["ok", "slow"])
        await batcher.stop()
        return events

    events = asyncio.run(scenario())
    assert [d["qid"] for e, d in events if e == "done"] == [0]
    assert [d["message"] for e, d in events if e == "error"] == ["Vaqt tugadi"]


def test_no_sources_says_not_found_without_calling_the_llm():
    async def scenario():
        generator = FakeGenerator()
        pipeline, batcher = make_pipeline(generator=generator, retriever=FakeRetriever(empty_for={"q"}))
        events = await collect(pipeline, ["q"])
        await batcher.stop()
        return generator.peak, events

    peak, events = asyncio.run(scenario())
    assert peak == 0
    assert [d["text"] for e, d in events if e == "token"] == [NOT_FOUND]


def test_disconnect_cancels_running_answers():
    async def scenario():
        generator = FakeGenerator(hang_for={"slow"})
        pipeline, batcher = make_pipeline(generator=generator)
        stream = pipeline.stream(["slow"])
        async for event, _ in stream:
            if event == "sources":
                await asyncio.sleep(0.01)  # let the answer start
                break
        await stream.aclose()
        await batcher.stop()
        return generator.cancelled

    assert asyncio.run(scenario()) == 1


def test_rrf_rewards_being_high_in_both_lists_and_respects_weight():
    a, b, c = source("a"), source("b"), source("c")
    assert [s.id for s in rrf([[a, b], [b, c]], [1.0, 1.0])][0] == "b"
    assert [s.id for s in rrf([[a], [c]], [1.0, 0.1])] == ["a", "c"]
    assert [s.id for s in rrf([[a], [c]], [0.1, 1.0])] == ["c", "a"]


class FakePool:
    def __init__(self):
        self.calls = []

    async def fetch(self, sql, *args):
        self.calls.append((sql, args))
        if "BETWEEN" in sql:
            return [{"text": "oldingi"}, {"text": "t"}, {"text": "keyingi"}]
        return [{"id": f"x{i}", "parent_id": f"p{i}", "chunk_index": 4, "law": "L", "doc_date": None, "article": "1",
                 "article_title": None, "text": "t", "url": None} for i in range(3)]


def test_retriever_modes_use_the_right_searches():
    async def run(mode, question="To'g'ri 161-modda"):
        pool = FakePool()
        found = await Retriever(pool, mode, 6, 30, 1.0).search(question, [0.1, 0.2])
        return pool.calls, found

    calls, found = asyncio.run(run("vector"))
    assert len(calls) == 1 and "<=>" in calls[0][0] and calls[0][1] == ("[0.100000,0.200000]", 30) and found[0].id == "x0"
    calls, _ = asyncio.run(run("keyword"))
    assert "tsv @@" in calls[0][0] and calls[0][1][0] == "togri | 161 | modda"
    assert len(asyncio.run(run("hybrid"))[0]) == 2
    assert asyncio.run(run("keyword", "?!"))[0] == []


def test_only_the_best_results_get_their_neighbors():
    async def run():
        pool = FakePool()
        found = await Retriever(pool, "vector", 3, 30, 1.0, neighbor_top_n=2).search("q", [0.1])
        return pool.calls, found

    calls, found = asyncio.run(run())
    neighbor_calls = [args for sql, args in calls if "BETWEEN" in sql]
    assert neighbor_calls == [("p0", 3, 5), ("p1", 3, 5)]
    assert found[0].context == "oldingi\n\nt\n\nkeyingi" and found[2].context is None
    assert "context" not in found[0].public(1) and found[0].public(1)["snippet"] == "t"
    prompt = build_messages("Savol?", found)[1]["content"]
    assert "oldingi\n\nt\n\nkeyingi" in prompt and "[3] L, 1-modda\nt" in prompt


def test_global_daily_limit_counts_all_clients():
    from app.main import DailyLimiter

    limiter = DailyLimiter(limit=3, global_limit=4)
    assert limiter.allow("a", 3) and not limiter.allow("a", 1)
    assert limiter.allow("b", 1) and not limiter.allow("c", 1)


def test_prompt_contains_numbered_sources_and_question():
    messages = build_messages("Savol?", [source("a"), source("b")])
    assert "[1] Mehnat kodeksi, 161-modda\nMatn a" in messages[1]["content"]
    assert "[2] Mehnat kodeksi, 161-modda\nMatn b" in messages[1]["content"]
    assert messages[1]["content"].endswith("Savol: Savol?")
    assert NOT_FOUND in messages[0]["content"]


def test_temperature_is_sent_only_when_configured():
    from app.generator import OpenAIGenerator

    assert OpenAIGenerator("key", "m").options == {}
    assert OpenAIGenerator("key", "m", temperature=0).options == {"temperature": 0}


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        events.append((lines[0][len("event: "):], json.loads(lines[1][len("data: "):])))
    return events


class AppPipeline:
    """A real Pipeline whose batcher starts inside the TestClient's event loop."""

    def __init__(self):
        self.inner = None

    def _ready(self):
        if self.inner is None:
            self.inner, _ = make_pipeline()
        return self.inner

    def stream(self, questions, history=()):
        self.last_history = history
        return self._ready().stream(questions, history)

    async def retrieve(self, question, history=()):
        return await self._ready().retrieve(question, history)


def test_api_uses_only_the_last_turns_of_history_and_masks_them():
    app_pipeline = AppPipeline()
    history = [{"question": f"Savol {i}? Tel 901234567", "answer": f"Javob {i}"} for i in range(6)]
    with TestClient(create_app(app_pipeline)) as client:
        response = client.post("/ask", json={"questions": ["Uni?"], "history": history})
    assert response.status_code == 200
    sent = app_pipeline.last_history
    assert [t["answer"] for t in sent] == ["Javob 2", "Javob 3", "Javob 4", "Javob 5"]
    assert all("901234567" not in t["question"] for t in sent)


def test_api_ask_streams_sse_and_masks_personal_data():
    with TestClient(create_app(AppPipeline())) as client:
        response = client.post("/ask", json={"message": "1) Tel 901234567 nima? 2) Ikkinchi?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    events = parse_sse(response.text)
    assert events[0][1]["questions"] == [{"qid": 0, "question": "Tel [telefon] nima?"},
                                         {"qid": 1, "question": "Ikkinchi?"}]
    assert "901234567" not in response.text
    assert events[-1][0] == "end"
    sources = next(d for e, d in events if e == "sources")["sources"][0]
    assert sources["n"] == 1 and sources["title"] == "Mehnat kodeksi, 161-modda" and "text" not in sources


def test_api_search_and_validation():
    with TestClient(create_app(AppPipeline())) as client:
        found = client.post("/search", json={"questions": ["a", "b"]}).json()["results"]
        assert [r["qid"] for r in found] == [0, 1] and found[0]["sources"][0]["n"] == 1
        assert client.post("/ask", json={"message": "  "}).status_code == 422
        assert client.post("/ask", json={"questions": ["q"] * 11}).status_code == 422
        assert client.post("/ask", json={"questions": ["x" * 1001]}).status_code == 422
        assert client.get("/health").json() == {"status": "ok"}
        assert "Uzbek Legal RAG" in client.get("/").text
        assert "Qonun yordamchisi" in client.get("/chat").text
        assert client.get("/theme.css").headers["content-type"].startswith("text/css")


def test_api_daily_limit(monkeypatch):
    import dataclasses

    from app import main
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, daily_question_limit=3))
    with TestClient(create_app(AppPipeline())) as client:
        assert client.post("/ask", json={"questions": ["a", "b", "c"]}).status_code == 200
        response = client.post("/ask", json={"questions": ["d"]})
    assert response.status_code == 429 and "limit" in response.json()["detail"]
