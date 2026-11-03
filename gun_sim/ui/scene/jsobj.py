"""Loose records for the 3D scene code.

The scene's layouts and per-frame state are big bags of named values, many of them optional. `Obj` keeps
that code short: attributes are set freely, and reading one that was never set gives None rather than
raising, so "if it has one" checks read naturally.
"""

from __future__ import annotations

import keyword
import math


class Obj:
    """A record with attribute access; an attribute that was never set reads as None."""

    def __init__(self, *others, **fields):
        for o in others:
            if o is not None:
                self.__dict__.update(o.__dict__ if isinstance(o, Obj) else o)
        self.__dict__.update(fields)

    def __getattr__(self, name):
        if name.startswith("__"):           # copy and pickle probe for these
            raise AttributeError(name)
        return None

    def __getitem__(self, name):
        return self.__dict__.get(name)

    def __setitem__(self, name, value):
        self.__dict__[name] = value

    def __contains__(self, name):
        return name in self.__dict__

    def __iter__(self):
        return iter(self.__dict__)

    def __repr__(self):
        return "Obj(" + ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items()) + ")"

    def get(self, name, default=None):
        return self.__dict__.get(name, default)

    def entries(self):
        return self.__dict__.items()

    def names(self):
        return self.__dict__.keys()


def wrap(value):
    """Plain data (a gun's dict, a shot's result) as Obj, all the way down. A key that is a Python keyword gets a trailing _."""
    if isinstance(value, dict):
        out = Obj()
        for k, v in value.items():
            out.__dict__[k + "_" if keyword.iskeyword(k) else k] = wrap(v)
        return out
    if isinstance(value, list):
        return [wrap(v) for v in value]
    return value


def nz(*values):
    """The first value that is not None."""
    for v in values:
        if v is not None:
            return v
    return None


def clamp(v, lo, hi):
    return min(hi, max(lo, v))


def smooth(t):
    """Smoothstep of t clamped to 0..1."""
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def hypot(*v):
    return math.hypot(*v)
