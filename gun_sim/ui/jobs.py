"""Background calls whose results land on the UI thread.

A job runs on a thread, which mostly sits waiting on a worker process (parallel.py). Its result is queued, and poll(),
called once a frame, hands it to the callback there, so panels never need a lock. A new job of a kind supersedes the
one before it: the old one finishes unheard.
"""

from __future__ import annotations

import itertools
import queue
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: int
    kind: str
    label: str
    started: float = field(default_factory=time.monotonic)


class Jobs:
    def __init__(self, workers: int = 16):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        self._done: queue.SimpleQueue = queue.SimpleQueue()
        self._ids = itertools.count(1)
        self._latest: dict[str, int] = {}
        self.running: dict[int, Job] = {}

    def start(self, kind: str, fn: Callable, *args, done: Callable | None = None, failed: Callable | None = None,
              label: str = "", **kwargs) -> Job:
        job = Job(next(self._ids), kind, label or kind)
        self._latest[kind] = job.id
        self.running[job.id] = job

        def work():
            try:
                self._done.put((job, True, fn(*args, **kwargs), done, failed))
            except BaseException as e:   # reported on the UI thread
                self._done.put((job, False, e, done, failed))

        self._pool.submit(work)
        return job

    def poll(self) -> int:
        """Run the callbacks of what has finished. Returns how many there were."""
        n = 0
        while True:
            try:
                job, ok, value, done, failed = self._done.get_nowait()
            except queue.Empty:
                return n
            n += 1
            self.running.pop(job.id, None)
            if self._latest.get(job.kind) != job.id:
                continue
            if ok:
                if done:
                    done(value)
            elif failed:
                failed(value)
            else:
                traceback.print_exception(value)

    def busy(self, kind: str) -> bool:
        """Is the latest job of this kind still out?"""
        return self._latest.get(kind) in self.running

    def cancel(self, kind: str) -> None:
        """Stop listening for this kind's result. The work itself runs on to its end."""
        self._latest.pop(kind, None)

    def active(self) -> list[Job]:
        """Jobs someone is still waiting on, oldest first."""
        return sorted((j for j in self.running.values() if self._latest.get(j.kind) == j.id), key=lambda j: j.id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
