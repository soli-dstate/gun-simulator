"""The last few fluid shots, remembered.

This module imports no solver, so a process that only needs the shots (the window, the workers that work out recoil
from a shot solved elsewhere) stays free of the compiled kernels, which cost a few hundred MB per process.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict

KEEP = 4

_cache: dict = {}
_lock = threading.Lock()


def key(gun, blowdown_time: float, ambient_pressure: float) -> str:
    data = asdict(gun)
    data.pop("feed", None)   # the magazine doesn't change the shot
    return json.dumps([data, blowdown_time, ambient_pressure], sort_keys=True)


def _store(k: str, shot) -> None:
    if k not in _cache and len(_cache) >= KEEP:
        _cache.pop(next(iter(_cache)))
    _cache[k] = shot


def cached(gun, blowdown_time: float, ambient_pressure: float, solve):
    """The shot, from solve() the first time.

    The firing range asks for the shot and its sound at the same moment; with a muzzle device the coupled 2D solution
    takes seconds, so the second caller waits for the first and shares its result.
    """
    k = key(gun, blowdown_time, ambient_pressure)
    with _lock:
        if k not in _cache:
            _store(k, solve())
        return _cache[k]


def remember(gun, blowdown_time: float, ambient_pressure: float, shot) -> None:
    """Hand over a shot solved elsewhere (another process), so it isn't solved again."""
    with _lock:
        _store(key(gun, blowdown_time, ambient_pressure), shot)
