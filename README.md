# Uzbek Legal RAG

Ask questions about Uzbekistan's legislation in plain Uzbek and get answers that cite the law
articles they come from. Several questions can be asked at once; every answer streams word by word.

## Architecture

```
OFFLINE (run once, on a GPU)
  uzbek-legal-corpus -> chunk (short texts whole, long acts by numbered points, ~600 words)
                     -> embed with bge-m3 -> data/index/ -> load into Postgres + pgvector

ONLINE (CPU is enough)
  browser / API client
    -> FastAPI: split the message, hide personal data
       1. embed all questions in one batch (micro-batcher, also shared between users)
       2. search for each question in parallel (pgvector; keyword/hybrid optional)
          the best results also bring their adjacent chunks, for context
       3. OpenAI writes each answer in parallel, at most MAX_PARALLEL_ANSWERS at a time
       4. merge everything into one SSE stream, each piece tagged with its question number
```

| Part | File |
|---|---|
| Spelling: Cyrillic, new 2026 alphabet, apostrophes -> one form | `app/normalize.py` |
| Split messages, mask phones / passports / JShShIR / emails | `app/questions.py` |
| Model loading and the micro-batcher | `app/embedder.py` |
| Vector, keyword and hybrid (RRF) search | `app/retriever.py` |
| Prompt and OpenAI streaming | `app/generator.py` |
| Parallel questions merged into one event stream | `app/pipeline.py` |
| HTTP API and limits | `app/main.py`, `app/limits.py` |
| JSON test API (/v1) and its stored batches | `app/v1.py`, `app/batch_store.py` |
| Chunking, embedding, loading | `indexing/` |
| Demo page | `web/index.html` |

## API

`POST /ask` with `{"message": "1) ... 2) ..."}` or `{"questions": ["...", "..."]}` streams
server-sent events:

```
event: start    data: {"questions":[{"qid":0,"question":"..."}]}
event: sources  data: {"qid":0,"sources":[{"n":1,"title":"Mehnat kodeksi, 161-modda","url":"https://lex.uz/..."}]}
event: token    data: {"qid":0,"text":"..."}
event: done     data: {"qid":0,"embed_ms":40,"search_ms":8,"first_token_ms":900,"total_ms":5400,"usage":{...}}
event: error    data: {"qid":1,"message":"..."}
event: end      data: {}
```

`POST /search` takes the same body and returns only the sources. `GET /health` is a liveness check.

## Test API (`/v1`)

A JSON API for evaluation, following the "RAG API — test spetsifikatsiyasi (lex.uz)" spec ([app/v1.py](app/v1.py)).
It needs `Authorization: Bearer <key>`, with keys listed in `API_KEYS`.

| Endpoint | What it does |
|---|---|
| `POST /v1/rag/batch` | 1–10 questions → per question: `status`, `answer`, `citations` (doc_id, url, article, chunk_id, verified `quote`), `contexts` (text, `retrieval_score`, `used_in_answer`), `timing`, `usage`, `debug` |
| `GET /v1/rag/batch/{batch_id}` | The stored result: same batch_id = same answer, not recomputed. 202 while still processing |
| `POST /v1/rag/query` | One question, for debugging |
| `GET /v1/meta`, `GET /v1/health` | Versions (model, index, snapshot), limits, unsupported fields; liveness with a database check |

- **Languages:** Uzbek Latin, Uzbek Cyrillic and Russian. The answer comes in the question's language (`answer_language: auto`). Russian questions are embedded as they are; bge-m3 matches them to the Uzbek articles.
- **Quotes:** the model returns the sentence that supports each citation, and the code checks that it really appears in the retrieved text. A quote that doesn't is returned as `null` with `quote_verified: false`. Citation numbers that point to no retrieved source are removed from the answer and listed in `debug.invalid_refs`.
- **Errors:** one failing question gets `status: error` or `timeout` and an `error` object (`LLM_TIMEOUT`, `LLM_ERROR`, `RETRIEVAL_FAILED`, `INDEX_UNAVAILABLE`, `CONTEXT_TOO_LONG`); the batch still returns 200. Resending the same batch_id redoes only the questions with `retryable: true`.
- **Async:** a batch slower than `BATCH_SYNC_SECONDS` (120) answers `202 {"status": "processing"}`; `GET` returns it when done. Results are kept in Postgres (`rag_batches`) for 30 days.
- **Limits:** 400 for invalid requests (more than 10 questions, repeated ids, empty questions), 409 for a reused batch_id with different content, 429 + `Retry-After` above `API_BATCHES_PER_MINUTE` or the per-key daily limit. The chat's 25-a-day limit doesn't apply to keys.
- **`temperature` and `seed`** are passed to OpenAI. If the model rejects them, the answer is generated without them and `debug.sampling_applied` is `false`. Search itself is deterministic.

What the data can't give (also in `/v1/meta` → `not_supported`), which answers the spec's open questions:

| Spec | Here |
|---|---|
| Snapshot date and updates | One snapshot of lex.uz (June 2026, dataset revision `c69bbd5`); not updated automatically |
| Chunking | By article: short articles whole, long ones cut at numbered points (≤ 600 words). `article` is exact; `part` is always `null` |
| Repealed acts | Removed from the index (66 acts replaced by a newer act with the same title), so `doc_status` is always `amalda`. Acts repealed without a same-title successor are not detected |
| `as_of_date`, `edition_date` | No edition history: `as_of_date` is ignored with a warning, `edition_date` is the adoption date |
| `rerank_score`, `confidence` | No reranker, no confidence estimate: both `null` |

**Running a test set:** `scripts/eval_run.py` reads a CSV in the spec's format (see `eval/questions.example.csv`),
sends the batches one by one with the spec's retry rules, saves `runs/<run_id>/b01.json …`, and scores Hit@5
(document and article), MRR, no-answer accuracy, verified quotes, invented sources, latency p50/p95 and the error
rate against the spec's targets. Answer correctness and faithfulness still need a person or an LLM judge.

```bash
RAG_API_KEY=<key> python scripts/eval_run.py --csv eval/questions.csv --base-url https://<DOMAIN> --run-id eval-1
```

## Run it

**1. On the GPU machine, embed the corpus** (no database needed):

```bash
python3 -m venv .venv && source .venv/bin/activate
```
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```
```bash
pip install -r requirements.txt
```
```bash
python -m indexing.embed
```

Output goes to `data/index/`. Add `--limit 2000` for a quick try, or `--batch-size 16` if a shared
GPU runs out of memory.

**2. Copy `data/index/` to the machine that will serve the API, then:**

```bash
cp .env.example .env
```

In `.env`, set `OPENAI_API_KEY`, a letters-and-digits `POSTGRES_PASSWORD`, and `DOMAIN` (the VM's IP as
`1-2-3-4.sslip.io`). Then start the database, load the index and start everything:

```bash
docker compose up -d db
```
```bash
docker compose run --rm api python -m indexing.load
```
```bash
docker compose up -d --build
```

The site is at `https://<DOMAIN>` (report at `/`, chat at `/chat`). Ports 80 and 443 must be open; Caddy
gets the HTTPS certificate on first start. The first API start downloads bge-m3 (~2.3 GB).
`python -m indexing.prune --apply` removes replaced acts from an already loaded database.

## Tests

```bash
pip install pytest
```
```bash
python -m pytest
```

The tests use a fake search and a fake LLM, so they need no GPU, database or API key.
`python scripts/load_test.py --clients 1,10,50` measures a running server (and spends OpenAI tokens).

## Choosing the embedding model

Tested on 5,000 articles with 1,000 article-title queries, on an RTX 5080:

| Model | Recall@10 | MRR@10 | Time to embed 5,000 |
|---|---|---|---|
| **bge-m3** | **96.7** | **0.872** | 12.6 s |
| bge-m3 + BM25 | 95.8 | 0.843 | |
| granite-311m + BM25 | 92.5 | 0.754 | |
| qwen3-0.6b + BM25 | 92.4 | 0.744 | |
| BM25 alone | 91.0 | 0.751 | |
| granite-311m | 84.0 | 0.643 | 11.7 s |
| qwen3-0.6b | 83.6 | 0.638 | 47.9 s |

Title queries share the legal wording of the articles, so this test is easier than real questions.
Real-style questions are still to be tested. `SEARCH_MODE` and `EMBED_MODEL` are settings, so the choice can change.

## Data and legal notes

Text comes from [sukhrobnurali/uzbek-legal-corpus](https://huggingface.co/datasets/sukhrobnurali/uzbek-legal-corpus),
a snapshot of [lex.uz](https://lex.uz) (Uzbek Latin script only, about half of the acts). Official legal
texts are not protected by copyright (Law O‘RQ-42, Article 8). lex.uz remains the authoritative source: answers
here can be out of date or wrong and are **not legal advice**.
