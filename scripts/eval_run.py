"""Run a test set against /v1/rag/batch the way the spec describes, then score it.

    python scripts/eval_run.py --csv eval/questions.csv --base-url https://172-198-71-95.sslip.io --run-id eval-2026-11-06
    python scripts/eval_run.py --csv eval/questions.csv --run-id eval-2026-11-06 --score-only   # re-score saved files

The CSV has the spec's columns: id,batch,category,question,expected_answer,expected_doc_id,expected_article,answerable.
Expected answers and sources never leave this script. The API key comes from the RAG_API_KEY variable.

Batches go one after another (b01, then b02, ...). 429 waits for Retry-After, 5xx retries after 5, 15 and 45 s,
202 polls GET until the batch is done, and retryable question errors resend the same batch_id (the API then
redoes only those). Each response is saved to runs/<run_id>/bNN.json; the scores go to runs/<run_id>/summary.json.

Scored automatically: Hit@5 (document and article), MRR, no-answer accuracy, verified quotes, invented
sources, latency p50/p95, error rate. Answer correctness and faithfulness need a person or an LLM judge.
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

BACKOFF = (5, 15, 45)


def read_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f))
    for case in cases:
        case["answerable"] = case.get("answerable", "true").strip().lower() not in ("false", "0", "no", "")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        sys.exit("question ids in the CSV must be unique")
    return cases


def group_batches(cases: list[dict], size: int) -> list[list[dict]]:
    if all(c.get("batch") for c in cases):
        groups = defaultdict(list)
        for case in cases:
            groups[case["batch"]].append(case)
        return [groups[k] for k in sorted(groups)]
    return [cases[i:i + size] for i in range(0, len(cases), size)]


def send(client: httpx.Client, body: dict) -> dict:
    """One batch, with the spec's retry rules. Returns the completed response."""
    attempt = 0
    while True:
        try:
            response = client.post("/v1/rag/batch", json=body)
        except httpx.TransportError as e:
            response, error = None, e
        if response is not None and response.status_code == 200:
            data = response.json()
            if data.get("status") == "completed" and attempt < len(BACKOFF) and any(
                    (r.get("error") or {}).get("retryable") for r in data["results"]):
                print(f"    retryable question errors, resending in {BACKOFF[attempt]} s")
                time.sleep(BACKOFF[attempt])
                attempt += 1
                continue
            return data
        if response is not None and response.status_code == 202:
            return poll(client, body["batch_id"])
        if response is not None and response.status_code == 429:
            wait = int(response.headers.get("retry-after", "10"))
            print(f"    rate limited, waiting {wait} s")
            time.sleep(wait)
            continue
        retryable = response is None or response.status_code >= 500
        if not retryable or attempt >= len(BACKOFF):
            detail = response.text[:500] if response is not None else repr(error)
            sys.exit(f"batch {body['batch_id']} failed: {detail}")
        print(f"    {'no response' if response is None else response.status_code}, retrying in {BACKOFF[attempt]} s")
        time.sleep(BACKOFF[attempt])
        attempt += 1


def poll(client: httpx.Client, batch_id: str) -> dict:
    while True:
        time.sleep(5)
        response = client.get(f"/v1/rag/batch/{batch_id}")
        if response.status_code == 200:
            return response.json()
        if response.status_code != 202:
            sys.exit(f"polling {batch_id} failed: {response.status_code} {response.text[:300]}")


def run(args, cases: list[dict], out: Path) -> None:
    key = os.environ.get("RAG_API_KEY")
    if not key:
        sys.exit("set RAG_API_KEY to the test API key")
    batches = group_batches(cases, args.batch_size)
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(base_url=args.base_url.rstrip("/"), headers=headers, timeout=180) as client:
        meta = client.get("/v1/meta")
        if meta.status_code == 200:
            (out / "meta.json").write_text(json.dumps(meta.json(), ensure_ascii=False, indent=2), encoding="utf-8")
        for index, group in enumerate(batches, 1):
            name = f"b{index:02d}"
            body = {"run_id": args.run_id, "batch_id": f"{args.run_id}-{name}", "batch_index": index,
                    "total_batches": len(batches),
                    "options": {"top_k": args.top_k, "return_contexts": True, "return_debug": True,
                                "temperature": 0, "seed": 42, "answer_language": "auto"},
                    "items": [{"id": c["id"], "question": c["question"]} for c in group]}
            print(f"{name}: {len(group)} questions", flush=True)
            data = send(client, body)
            (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"    {data.get('summary')}  {data.get('timing', {}).get('total_ms')} ms", flush=True)


# ---------- scoring ----------

def doc_key(value) -> str:
    return re.sub(r"^lex:", "", str(value or "").strip().lower())


def article_key(value) -> str:
    match = re.search(r"\d+(?:[-.]\d+)?", str(value or ""))
    return match.group(0).replace(".", "-") if match else ""


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def score_one(case: dict, result: dict, k: int) -> dict:
    contexts = sorted(result.get("contexts") or [], key=lambda c: c["rank"])[:k]
    want_doc, want_article = doc_key(case.get("expected_doc_id")), article_key(case.get("expected_article"))
    doc_rank = next((i for i, c in enumerate(contexts, 1) if want_doc and doc_key(c["doc_id"]) == want_doc), None)
    article_rank = next((i for i, c in enumerate(contexts, 1) if want_doc and doc_key(c["doc_id"]) == want_doc
                         and want_article and article_key(c.get("article")) == want_article), None)
    citations = result.get("citations") or []
    context_ids = {c["chunk_id"] for c in result.get("contexts") or []}
    return {
        "id": case["id"], "category": case.get("category", ""), "answerable": case["answerable"],
        "status": result.get("status"), "no_answer": bool(result.get("no_answer")),
        "has_doc": bool(want_doc), "has_article": bool(want_doc and want_article),
        "hit_doc": doc_rank is not None, "hit_article": article_rank is not None,
        "rr": 1 / article_rank if article_rank else 0.0,
        "citations": len(citations), "quotes_verified": sum(bool(c.get("quote_verified")) for c in citations),
        "invented_sources": len((result.get("debug") or {}).get("invalid_refs") or [])
                            + sum(c["chunk_id"] not in context_ids for c in citations),
        "total_ms": (result.get("timing") or {}).get("total_ms"),
    }


def share(rows: list[dict], field: str) -> float | None:
    return round(sum(r[field] for r in rows) / len(rows), 3) if rows else None


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"] and r["status"] not in ("error", "timeout")]
    with_doc = [r for r in answerable if r["has_doc"]]
    with_article = [r for r in answerable if r["has_article"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    latencies = [r["total_ms"] for r in rows if r["total_ms"] is not None]
    citations = sum(r["citations"] for r in rows)
    return {
        "questions": len(rows),
        "hit5_doc": share(with_doc, "hit_doc"), "hit5_article": share(with_article, "hit_article"),
        "mrr_article": share(with_article, "rr"),
        "no_answer_correct": f"{sum(r['no_answer'] for r in unanswerable)}/{len(unanswerable)}",
        "false_no_answer": f"{sum(r['no_answer'] for r in answerable)}/{len(answerable)}",
        "quotes_verified": round(sum(r["quotes_verified"] for r in rows) / citations, 3) if citations else None,
        "invented_sources": sum(r["invented_sources"] for r in rows),
        "latency_ms_p50": percentile(latencies, 0.5), "latency_ms_p95": percentile(latencies, 0.95),
        "error_rate": round(sum(r["status"] in ("error", "timeout") for r in rows) / len(rows), 3) if rows else None,
    }


TARGETS = {"hit5_doc": ">= 0.90", "hit5_article": ">= 0.80", "mrr_article": ">= 0.70", "no_answer_correct": ">= 9/10",
           "invented_sources": "0", "latency_ms_p50": "<= 5000", "latency_ms_p95": "<= 12000", "error_rate": "<= 0.02"}


def score(cases: list[dict], out: Path, k: int) -> dict:
    results = {}
    for path in sorted(out.glob("b[0-9][0-9].json")):
        for result in json.loads(path.read_text(encoding="utf-8")).get("results", []):
            results[result["id"]] = result
    missing = [c["id"] for c in cases if c["id"] not in results]
    rows = [score_one(c, results[c["id"]], k) for c in cases if c["id"] in results]
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    summary = {"overall": summarize(rows), "targets": TARGETS, "missing": missing,
               "by_category": {name: summarize(group) for name, group in sorted(by_category.items())},
               "questions": rows}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def print_summary(summary: dict) -> None:
    overall = summary["overall"]
    print("\nmetric               value     target")
    for name, value in overall.items():
        print(f"{name:20} {str(value):9} {TARGETS.get(name, '')}")
    print("\nby category: hit5_article / mrr / no_answer_correct / errors")
    for name, s in summary["by_category"].items():
        print(f"  {name or '-':28} {s['hit5_article']}  {s['mrr_article']}  {s['no_answer_correct']}  {s['error_rate']}")
    if summary["missing"]:
        print(f"\nno result for: {', '.join(summary['missing'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--score-only", action="store_true", help="score the saved responses without calling the API")
    args = ap.parse_args()

    cases = read_cases(args.csv)
    out = args.out / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        run(args, cases, out)
    print_summary(score(cases, out, args.top_k))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
