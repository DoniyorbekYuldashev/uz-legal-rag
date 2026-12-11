"""Measure the running API under load: N clients send questions at the same time.

    python scripts/load_test.py --clients 1,10,50

Each request costs real OpenAI tokens when the API runs against OpenAI.
"""
import argparse
import asyncio
import json
import statistics
import time

import httpx

QUESTIONS = [
    "Ishdan boʻshatilganda kompensatsiya toʻlanadimi?",
    "Yillik mehnat taʼtili necha kun?",
    "Sinov muddati qancha boʻlishi mumkin?",
    "Fuqaro sudga qanday ariza beradi?",
    "Yer uchastkasini xususiylashtirish mumkinmi?",
]


async def one_request(client: httpx.AsyncClient, url: str, question: str) -> dict:
    start = time.perf_counter()
    first_token = None
    errors = 0
    async with client.stream("POST", f"{url}/ask", json={"questions": [question]}) as response:
        if response.status_code != 200:
            return {"first": None, "total": time.perf_counter() - start, "errors": 1}
        event = ""
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                json.loads(line[6:])
                if event == "token" and first_token is None:
                    first_token = time.perf_counter() - start
                errors += event == "error"
    return {"first": first_token, "total": time.perf_counter() - start, "errors": errors}


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


async def run(url: str, clients: int) -> None:
    async with httpx.AsyncClient(timeout=180) as client:
        results = await asyncio.gather(*(one_request(client, url, QUESTIONS[i % len(QUESTIONS)])
                                         for i in range(clients)))
    first = [r["first"] for r in results if r["first"] is not None]
    total = [r["total"] for r in results]
    print(f"{clients:>4} clients | first word: median {statistics.median(first) if first else 0:5.2f}s, "
          f"p95 {percentile(first, .95) if first else 0:5.2f}s | total: median {statistics.median(total):5.2f}s, "
          f"p95 {percentile(total, .95):5.2f}s | errors {sum(r['errors'] for r in results)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--clients", default="1,10")
    args = ap.parse_args()
    for n in args.clients.split(","):
        asyncio.run(run(args.url, int(n)))
