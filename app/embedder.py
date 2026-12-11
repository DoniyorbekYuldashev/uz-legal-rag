"""Question embedding: the model, plus a micro-batcher that shares one model call between requests."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from app.config import settings
from app.normalize import normalize_query


def load_model(device: str | None = None):
    """Load the embedding model: GPU in bf16 when available, otherwise CPU in fp32."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(settings.embed_model, device=device)
    # Some checkpoints load as bf16, which is very slow on CPUs without bf16 support.
    model.to(torch.bfloat16 if device == "cuda" else torch.float32)
    model.max_seq_length = min(model.max_seq_length or settings.embed_max_seq_length,
                               settings.embed_max_seq_length)
    return model


def encode(model, texts: list[str], prompt: str = "", batch_size: int = 32) -> np.ndarray:
    """Unit-length float32 vectors, so cosine similarity is a dot product."""
    vectors = model.encode(texts, prompt=prompt or None, batch_size=batch_size,
                           normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    return vectors.float().cpu().numpy()


class MicroBatcher:
    """Collects questions for up to max_wait seconds (or max_size), then embeds them in one call.

    The model runs on its own thread, so heavy encoding never freezes the event loop and
    the answers that are already streaming keep flowing.
    """

    def __init__(self, encode_fn: Callable[[list[str]], np.ndarray], max_size: int, max_wait: float):
        self._encode = encode_fn
        self._max_size = max_size
        self._max_wait = max_wait
        self._queue: asyncio.Queue = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedder")
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def embed(self, text: str) -> np.ndarray:
        future = asyncio.get_running_loop().create_future()
        await self._queue.put((text, future))
        return await future

    async def _next_batch(self) -> list:
        loop = asyncio.get_running_loop()
        batch = [await self._queue.get()]
        deadline = loop.time() + self._max_wait
        while len(batch) < self._max_size:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [item for item in await self._next_batch() if not item[1].done()]
            if not batch:  # every waiting client has already gone
                continue
            try:
                vectors = await loop.run_in_executor(self._executor, self._encode, [t for t, _ in batch])
            except Exception as e:  # fail this batch's questions, keep serving the next ones
                for _, future in batch:
                    if not future.done():
                        future.set_exception(e)
                continue
            for (_, future), vector in zip(batch, vectors):
                if not future.done():
                    future.set_result(vector)


def query_encoder(model) -> Callable[[list[str]], np.ndarray]:
    """What the batcher calls: normalize Uzbek spelling (Russian stays as is), add the model's query prefix, embed."""
    def encode_fn(texts: list[str]) -> np.ndarray:
        return encode(model, [normalize_query(t) for t in texts], settings.embed_query_prefix,
                      settings.embed_batch_size)
    return encode_fn
