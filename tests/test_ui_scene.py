"""The 3D scene builders against numbers frozen from the JavaScript view they were ported from.

Every gun in golden/scene.json.gz was built by the old view: each mesh's vertex and index counts, bounds, mean position
and normals, the layout, and the warnings. The port has to reproduce them to well under a pixel.
"""

import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from gun_sim.ui.scene.gun import build_rifle
from gun_sim.ui.scene.jsobj import Obj, wrap
from gun_sim.ui.scene.lathe import Mesh

GOLDEN = json.loads(gzip.decompress((Path(__file__).parent / "golden" / "scene.json.gz").read_bytes()))
GUNS, JS = GOLDEN["guns"], GOLDEN["js"]
# A spread of the 215 by default, as they take a while. GUN_SIM_ALL_GUNS=1 runs them all.
NAMES = sorted(GUNS) if os.environ.get("GUN_SIM_ALL_GUNS") else sorted(GUNS)[::9]


def summary(m: Mesh) -> dict:
    p = m.positions.astype(np.float64).reshape(-1, 3)
    n = m.normals.astype(np.float64).reshape(-1, 3)
    if len(p) == 0:
        return dict(nv=0, ni=int(m.indices.size), lo=[math.inf] * 3, hi=[-math.inf] * 3, mean=[0, 0, 0], nmean=[0, 0, 0], isum=0)
    return dict(nv=len(p), ni=int(m.indices.size), lo=p.min(0).tolist(), hi=p.max(0).tolist(), mean=p.mean(0).tolist(),
                nmean=np.abs(n).mean(0).tolist(), isum=int(m.indices.astype(np.int64).sum()))


def plain(v, seen=frozenset()):
    if isinstance(v, Mesh):
        return "mesh"
    if callable(v):
        return None
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (Obj, dict)):
        if id(v) in seen:
            return None
        seen = seen | {id(v)}
        items = v.entries() if isinstance(v, Obj) else v.items()
        return {k: plain(x, seen) for k, x in items}
    if isinstance(v, (list, tuple)):
        return [plain(x, seen) for x in v]
    return v


def differences(a, b, path, out) -> None:
    """a: JS, b: Python."""
    if a is None and b is None or len(out) > 8:
        return
    if isinstance(a, dict) or isinstance(b, dict):
        if (not isinstance(a, dict) and a is not None) or (not isinstance(b, dict) and b is not None):
            out.append(f"{path}: JS {str(a)[:60]} Py {str(b)[:60]}")
            return
        a, b = a or {}, b or {}
        for k in sorted(set(a) | set(b)):
            differences(a.get(k), b.get(k), f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length JS {len(a)} Py {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            differences(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if bool(a) != bool(b):
            out.append(f"{path}: JS {a} Py {b}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(a - b) > 1e-3 + 1e-4 * abs(a):
            out.append(f"{path}: JS {a} Py {b}")
    elif a != b:
        out.append(f"{path}: JS {str(a)[:60]} Py {str(b)[:60]}")


@pytest.mark.parametrize("name", NAMES)
def test_gun_matches_the_javascript_view(name):
    ref = JS[name]
    if "error" in ref:
        pytest.skip(f"the JS itself refused this gun: {ref['error']}")
    rifle = build_rifle(wrap(GUNS[name]))
    meshes = dict(rifle.meshes.entries())
    assert set(meshes) == set(ref["meshes"])
    for key, a in ref["meshes"].items():
        b = summary(meshes[key])
        assert (a["nv"], a["ni"], a["isum"]) == (b["nv"], b["ni"], b["isum"]), key
        for what, tol in (("lo", 0.02), ("hi", 0.02), ("mean", 0.02), ("nmean", 2e-3)):
            theirs = [math.inf if v is None else v for v in a[what]]
            assert all(abs(x - y) <= tol or (math.isinf(x) and math.isinf(y)) for x, y in zip(theirs, b[what])), (key, what, theirs, b[what])
    out: list = []
    differences(ref["layout"], plain(rifle.layout), "layout", out)
    assert not out, out
    assert list(rifle.warnings or []) == ref["warnings"]
