"""Dynamic micro-batching with a bounded queue (backpressure).

Requests are queued; one worker drains up to ``max_batch_size`` of them,
waiting at most ``max_wait_ms`` for the batch to fill, then runs a single
batched forward pass in a worker thread. A full queue raises
:class:`QueueFullError` immediately (-> HTTP 429) instead of letting latency
grow without bound.

This is the poor man's version of what vLLM does with continuous batching:
static batches per step rather than per-token scheduling, which is fine for a
CPU fallback with short JSON outputs.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field

from ftl.inference import GenOutput
from ftl.serve.engine import Engine
from ftl.serve.metrics import BATCH_SIZE, INFERENCE_SECONDS, QUEUE_DEPTH


class QueueFullError(Exception):
    pass


@dataclass
class _Job:
    prompt: str
    max_new_tokens: int
    future: asyncio.Future[GenOutput] = field(repr=False)


class MicroBatcher:
    def __init__(self, engine: Engine, max_batch_size: int = 8, max_wait_ms: int = 10,
                 max_queue: int = 64) -> None:
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000
        self._queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=max_queue)
        self._worker: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="micro-batcher")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    @property
    def depth(self) -> int:
        return self._queue.qsize()

    async def submit(self, prompt: str, max_new_tokens: int) -> GenOutput:
        fut: asyncio.Future[GenOutput] = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Job(prompt, max_new_tokens, fut))
        except asyncio.QueueFull as exc:
            raise QueueFullError from exc
        QUEUE_DEPTH.set(self._queue.qsize())
        return await fut

    async def _collect(self) -> list[_Job]:
        batch = [await self._queue.get()]
        deadline = time.monotonic() + self.max_wait_s
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), timeout=remaining))
            except TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        while True:
            batch = await self._collect()
            QUEUE_DEPTH.set(self._queue.qsize())
            live = [j for j in batch if not j.future.cancelled()]
            if not live:
                continue
            BATCH_SIZE.observe(len(live))
            max_new = max(j.max_new_tokens for j in live)
            start = time.perf_counter()
            try:
                outs = await asyncio.to_thread(self.engine.generate, [j.prompt for j in live], max_new)
            except Exception as exc:
                for j in live:
                    if not j.future.done():
                        j.future.set_exception(exc)
                continue
            finally:
                INFERENCE_SECONDS.observe(time.perf_counter() - start)
            for j, out in zip(live, outs, strict=True):
                if not j.future.done():
                    j.future.set_result(out)
