"""What-if questions over a gun's parameters: goal seek and sweeps.

Each point is a whole simulation of a changed gun, so these run in worker processes. Nothing here draws or knows about
the window, so it can be scripted and tested.
"""

from __future__ import annotations

import copy
import math
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# Answers a study can read off a shot: key -> (label, display quantity for units.py or "" with its own unit).
METRICS = {
    "muzzle_velocity": ("Muzzle velocity", "velocity"),
    "muzzle_energy": ("Muzzle energy", "energy"),
    "peak_pressure": ("Peak breech pressure", "pressure"),
    "burnt": ("Powder burnt by the muzzle", "fraction"),
    "muzzle_time": ("Time in the barrel", "time_ms"),
    "stability": ("Stability factor", "number"),
    "impulse": ("Recoil impulse", "impulse"),
    "free_recoil_energy": ("Free recoil energy", "energy"),
    "cyclic_rate": ("Cyclic rate", "rpm"),
}


def set_path(gun: dict, path: str, value) -> dict:
    """A copy of the gun with one field changed."""
    section, key = path.split(".", 1)
    out = copy.deepcopy(gun)
    out.setdefault(section, {})[key] = value
    return out


def evaluate(gun: dict) -> dict:
    """The quick model's answers for a gun, or {"error": message} if it can't be simulated."""
    from .ui import api
    try:
        return api.estimate(gun)
    except Exception as e:   # a point of a sweep that doesn't work is a result, not a failure
        return {"error": str(e)}


def evaluate_full(gun: dict) -> dict:
    """The fluid model's answers for a gun."""
    from .ui import api
    try:
        return api.estimate(gun, model="fluid")
    except Exception as e:
        return {"error": str(e)}


def evaluator(full: bool) -> Callable:
    return evaluate_full if full else evaluate


def linspace(lo: float, hi: float, n: int, log: bool = False) -> list[float]:
    if n < 2:
        return [lo]
    if log and lo > 0 and hi > 0:
        return [float(v) for v in np.geomspace(lo, hi, n)]
    return [float(v) for v in np.linspace(lo, hi, n)]


@dataclass
class Seek:
    """Goal seek's outcome. value is the best found; status is "found", "closest" or "failed"."""
    path: str
    metric: str
    target: float
    status: str = "failed"
    value: float | None = None
    achieved: float | None = None
    message: str = ""
    trace: list = field(default_factory=list)   # (value, answer) of each simulation, in order


def goal_seek(gun: dict, path: str, metric: str, target: float, lo: float, hi: float, call: Callable[[dict], dict],
              tolerance: float = 0.002, max_runs: int = 28, progress: Callable | None = None,
              cancelled: Callable[[], bool] | None = None, integer: bool = False) -> Seek:
    """The value of a field in [lo, hi] that gives the target, by bracketing then false position.

    Starts from the gun's own value, so a nearby answer takes few runs. call(gun) returns the answers.
    """
    out = Seek(path, metric, target)
    section, key = path.split(".", 1)
    scale = abs(target) if target else 1.0

    def f(x: float) -> float | None:
        x = round(x) if integer else x
        r = call(set_path(gun, path, int(x) if integer else x))
        y = r.get(metric)
        y = None if y is None or not math.isfinite(y) else float(y)
        out.trace.append((x, y))
        if progress:
            progress(out)
        if y is not None and (out.achieved is None or abs(y - target) < abs(out.achieved - target)):
            out.value, out.achieved = x, y
        return y

    def stop() -> bool:
        return bool(cancelled and cancelled()) or len(out.trace) >= max_runs

    def close(y: float | None) -> bool:
        return y is not None and abs(y - target) <= tolerance * scale

    x0 = gun.get(section, {}).get(key)
    x0 = min(max(float(x0), lo), hi) if isinstance(x0, (int, float)) and not isinstance(x0, bool) else (lo + hi) / 2
    y0 = f(x0)
    if close(y0):
        out.status = "found"
        return out

    # Walk outward from the start until the answer crosses the target, or the range runs out.
    bracket = None
    a, ya = x0, y0
    below, above = x0, x0
    step = max(abs(x0) * 0.1, (hi - lo) * 0.02)
    while bracket is None and not stop() and (below > lo or above < hi):
        for side in (-1, 1):
            if side < 0 and below > lo:
                below = max(lo, below - step)
                x = below
            elif side > 0 and above < hi:
                above = min(hi, above + step)
                x = above
            else:
                continue
            y = f(x)
            if close(y):
                out.status = "found"
                return out
            if y is not None and ya is not None and (y - target) * (ya - target) < 0:
                bracket = (x, y, a, ya)
                break
            if y is not None:
                a, ya = x, y
            if stop():
                break
        step *= 1.8

    if bracket is None:
        out.status = "closest" if out.achieved is not None else "failed"
        out.message = "No value in that range reaches the target; this is as close as it gets." if out.achieved is not None \
            else "The gun can't be simulated anywhere in that range."
        return out

    # Illinois false position: safe like bisection, and about as quick as the secant method on a smooth curve.
    xa, ya, xb, yb = bracket
    side = 0
    while not stop():
        fa, fb = ya - target, yb - target
        x = (xa * fb - xb * fa) / (fb - fa) if fb != fa else (xa + xb) / 2
        if not min(xa, xb) <= x <= max(xa, xb):
            x = (xa + xb) / 2
        y = f(x)
        if y is None:
            xb, yb = x, yb   # a gap in the curve: pull the bracket in and go on
            x = (xa + xb) / 2
            continue
        if close(y) or (integer and abs(xa - xb) <= 1):
            out.status = "found" if close(y) else "closest"
            return out
        if (y - target) * fa < 0:
            xb, yb = x, y
            if side == -1:
                ya = target + (ya - target) / 2
            side = -1
        else:
            xa, ya = x, y
            if side == 1:
                yb = target + (yb - target) / 2
            side = 1
    out.status = "closest" if out.achieved is not None else "failed"
    if cancelled and cancelled():
        out.message = "Stopped."
    return out


@dataclass
class Sweep:
    """A grid of results. x (and y, for a two-parameter study) are in SI. points[(i, j)] = answers."""
    x_path: str
    x: list
    y_path: str | None = None
    y: list = field(default_factory=lambda: [0.0])
    points: dict = field(default_factory=dict)
    done: int = 0
    finished: bool = False
    cancelled: bool = False

    @property
    def total(self) -> int:
        return len(self.x) * len(self.y)

    def grid(self, metric: str) -> np.ndarray:
        """The metric over the grid, [j, i], NaN where a point failed or isn't in yet."""
        out = np.full((len(self.y), len(self.x)), np.nan)
        for (i, j), r in self.points.items():
            v = r.get(metric)
            if v is not None:
                out[j, i] = v
        return out

    def line(self, metric: str) -> np.ndarray:
        return self.grid(metric)[0]

    def best(self, metric: str, target: float | None = None) -> tuple | None:
        """Grid index closest to the target (or the largest answer)."""
        g = self.grid(metric)
        if not np.isfinite(g).any():
            return None
        j, i = np.unravel_index(np.nanargmin(np.abs(g - target)) if target is not None else np.nanargmax(g), g.shape)
        return int(i), int(j)


def _pool_size(full: bool) -> int:
    cpus = os.cpu_count() or 2
    return max(1, min(cpus - 1, 3 if full else 8))   # the fluid model's workers are ten times the size


def _integer_for(gun: dict, path: str) -> bool:
    section, key = path.split(".", 1)
    v = gun.get(section, {}).get(key)
    return isinstance(v, int) and not isinstance(v, bool)


def run_sweep(gun: dict, sweep: Sweep, full: bool = False, cancel: threading.Event | None = None) -> Sweep:
    """Fill in the sweep's points, as they finish, from a pool of workers that goes away afterwards."""
    from . import parallel

    def point(i: int, j: int) -> dict:
        g = gun
        for path, v in ((sweep.x_path, sweep.x[i]), (sweep.y_path, sweep.y[j] if sweep.y_path else None)):
            if path:
                g = set_path(g, path, int(round(v)) if _integer_for(gun, path) else v)
        return g

    call = evaluator(full)
    order = [(i, j) for j in range(len(sweep.y)) for i in range(len(sweep.x))]
    if parallel.INLINE:
        for i, j in order:
            if cancel is not None and cancel.is_set():
                sweep.cancelled = True
                break
            sweep.points[(i, j)] = call(point(i, j))
            sweep.done += 1
        sweep.finished = True
        return sweep

    size = _pool_size(full)
    with ProcessPoolExecutor(max_workers=size, initializer=parallel._init, initargs=(full,)) as pool:
        pending: dict = {}
        queue_ = list(reversed(order))
        while queue_ or pending:
            if cancel is not None and cancel.is_set():
                sweep.cancelled = True
                for f in pending:
                    f.cancel()
                break
            while queue_ and len(pending) < size * 2:
                i, j = queue_.pop()
                pending[pool.submit(call, point(i, j))] = (i, j)
            finished, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for f in finished:
                key = pending.pop(f)
                try:
                    sweep.points[key] = f.result()
                except Exception as e:
                    sweep.points[key] = {"error": str(e)}
                sweep.done += 1
    sweep.finished = True
    return sweep


__all__ = ["METRICS", "Seek", "Sweep", "evaluate", "evaluate_full", "evaluator", "goal_seek", "linspace", "run_sweep", "set_path"]
