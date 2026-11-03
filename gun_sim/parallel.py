"""Worker processes, so a shot's separate solves run at the same time.

Python threads share one interpreter lock, so the flash, the sound and the recoil
would take turns on a single core. Each kind of job runs in a lane of its own
instead: one worker process per lane, kept alive so the caches inside it (the
sound's blast, the plume) stay warm between calls.

The fluid shot the others build on is solved once and handed to each job as its
seed, which fills that worker's shot cache before the job runs.

Only the lanes that run a compiled solver load the compiled kernels, which cost a
few hundred MB per process. The others stay light (about 30 MB), and any lane that
sits idle can be shut down with reap(), so a window left open gives its memory back.

Set GUN_SIM_WORKERS=0 to run everything inline on the calling thread instead.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

INLINE = os.environ.get("GUN_SIM_WORKERS", "").strip() == "0"

COMPILED = frozenset({"bore", "sound", "plume"})    # the lanes whose jobs step a compiled solver

_lanes: dict[str, ProcessPoolExecutor] = {}
_last_used: dict[str, float] = {}
_busy: dict[str, int] = {}
_lock = threading.Lock()


def _init(compiled: bool) -> None:
    # Import the whole simulator and compile its kernels up front, so the first job doesn't pay for them.
    from .ui import api  # noqa: F401
    if compiled:
        from . import kernels
        kernels.warm()


def _job(seed, fn, args, kwargs):
    if seed is not None:
        from . import shots
        shots.remember(*seed)
    return fn(*args, **kwargs)


def _lane(name: str, fresh: bool = False) -> ProcessPoolExecutor:
    with _lock:
        if fresh or name not in _lanes:
            old = _lanes.pop(name, None)
            if old is not None:
                old.shutdown(wait=False, cancel_futures=True)
            _lanes[name] = ProcessPoolExecutor(max_workers=1, initializer=_init, initargs=(name in COMPILED,))
            _busy[name] = 0
        _last_used[name] = time.monotonic()
        _busy[name] += 1
        return _lanes[name]


def _finished(name: str, pool: ProcessPoolExecutor) -> None:
    with _lock:
        if _lanes.get(name) is pool:
            _busy[name] -= 1
            _last_used[name] = time.monotonic()


def submit(lane: str, fn, *args, seed: tuple | None = None, **kwargs) -> Future:
    """Run fn(*args, **kwargs) in the lane's worker. fn must be a module-level function.

    seed: (gun, blowdown_time, ambient_pressure, shot) to remember as that fluid run first.
    """
    if INLINE:
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as e:
            future.set_exception(e)
        return future
    pool = _lane(lane)
    try:
        future = pool.submit(_job, seed, fn, args, kwargs)
    except BrokenProcessPool:  # its worker died (out of memory, killed); start another
        pool = _lane(lane, fresh=True)
        future = pool.submit(_job, seed, fn, args, kwargs)
    future.add_done_callback(lambda _f: _finished(lane, pool))
    return future


def run(lane: str, fn, *args, seed: tuple | None = None, **kwargs):
    """submit() and wait for the result."""
    return submit(lane, fn, *args, seed=seed, **kwargs).result()


def warm(*lanes: str) -> None:
    """Start the lanes' workers now, so the first shot doesn't wait for them to boot."""
    if not INLINE:
        for name in lanes:
            submit(name, int)


def running() -> list[str]:
    """The lanes with a live worker."""
    with _lock:
        return list(_lanes)


def is_warm(lane: str) -> bool:
    """Does this lane have a worker up already?"""
    with _lock:
        return INLINE or lane in _lanes


def is_busy() -> bool:
    with _lock:
        return any(n > 0 for n in _busy.values())


def reap(max_idle: float) -> list[str]:
    """Shut down lanes that have done nothing for max_idle seconds. Returns their names."""
    now = time.monotonic()
    gone = []
    with _lock:
        for name in list(_lanes):
            if _busy.get(name, 0) <= 0 and now - _last_used.get(name, now) >= max_idle:
                _lanes.pop(name).shutdown(wait=False, cancel_futures=True)
                _busy.pop(name, None)
                gone.append(name)
    return gone


def shutdown() -> None:
    with _lock:
        for ex in _lanes.values():
            ex.shutdown(wait=False, cancel_futures=True)
        _lanes.clear()
        _busy.clear()
