"""FIFO, per-event-loop admission for physical requests. No cumulative quotas."""
import asyncio
from contextlib import asynccontextmanager
from math import isfinite
from time import monotonic


class RequestLimiter:
    def __init__(self, *, concurrency=None, requests_per_second=None, clock=monotonic, sleep=asyncio.sleep):
        if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
            raise ValueError('Expected positive concurrency')
        if requests_per_second is not None and (requests_per_second <= 0 or not isfinite(requests_per_second)):
            raise ValueError('Expected a positive rate')
        self._slots = asyncio.Semaphore(concurrency) if concurrency else None
        self._queue = asyncio.Lock()
        self._interval = 1 / requests_per_second if requests_per_second else 0
        self._next = None
        self._clock, self._sleep = clock, sleep

    @asynccontextmanager
    async def permit(self):
        acquired = False
        try:
            async with self._queue:
                if self._slots:
                    await self._slots.acquire()
                    acquired = True
                if self._interval:
                    while self._next is not None and (delay := self._next - self._clock()) > 0:
                        await self._sleep(delay)
                    self._next = self._clock() + self._interval
            yield
        finally:
            if acquired:
                self._slots.release()
