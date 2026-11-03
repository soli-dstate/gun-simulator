"""Mesh data, and surfaces of revolution.

Cartridges, cases and projectiles are all turned shapes, so each one is described by a 2D profile and
revolved about the x axis.

A profile is a list of parts. Each part is a polyline of [r, x] points that is shaded smoothly; where one
part ends and the next begins there is a hard edge. Parts run continuously (each starts where the previous
one ended) and the whole profile goes round the solid with the material on the left when walking along it
with x up and r to the right, i.e. "out along the base, up the outside, back down the inside". That makes
the outward normal of a segment (dx, -dr).
"""

from __future__ import annotations

import math

import numpy as np

TAU = 2 * math.pi


class Mesh:
    """Flat arrays: positions and normals (float32, x y z per vertex), indices (uint32, three per triangle)."""

    __slots__ = ("positions", "normals", "indices", "gpu", "__weakref__")

    def __init__(self, positions, normals, indices):
        self.positions = np.asarray(positions, dtype=np.float32)
        self.normals = np.asarray(normals, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.uint32)
        self.gpu = None     # set by the renderer once uploaded


def empty_mesh() -> Mesh:
    return Mesh(np.zeros(0), np.zeros(0), np.zeros(0))


def lathe(parts, segments=96, a0=0.0, a1=TAU) -> Mesh:
    """Revolve a profile into a mesh. a0..a1 revolves only part of the way round (radians from +y towards +z)."""
    ang = a0 + np.arange(segments + 1) / segments * (a1 - a0)
    cos, sin = np.cos(ang), np.sin(ang)
    ring = segments + 1
    # (a, d, b) and (b, d, c) for the quad a=(i,j) b=(i+1,j) c=(i+1,j+1) d=(i,j+1): counter-clockwise from outside.
    jj = np.arange(segments, dtype=np.int64)
    positions, normals, indices = [], [], []
    base = 0
    for part in parts:
        n = len(part)
        if n < 2:
            continue
        p = np.asarray(part, dtype=np.float64)
        r, x = p[:, 0], p[:, 1]
        dr, dx = np.diff(r), np.diff(x)
        length = np.hypot(dr, dx)
        length[length == 0] = 1
        seg_r, seg_x = dx / length, -dr / length
        i = np.arange(n)
        a, b = np.maximum(i - 1, 0), np.minimum(i, n - 2)
        nr, nx = seg_r[a] + seg_r[b], seg_x[a] + seg_x[b]
        length = np.hypot(nr, nx)
        length[length == 0] = 1
        nr, nx = nr / length, nx / length

        pos = np.empty((n * ring, 3))
        pos[:, 0] = np.repeat(x, ring)
        pos[:, 1] = np.outer(r, cos).ravel()
        pos[:, 2] = np.outer(r, sin).ravel()
        nor = np.empty((n * ring, 3))
        nor[:, 0] = np.repeat(nx, ring)
        nor[:, 1] = np.outer(nr, cos).ravel()
        nor[:, 2] = np.outer(nr, sin).ravel()
        positions.append(pos)
        normals.append(nor)

        ii = np.arange(n - 1, dtype=np.int64)
        qa = (base + ii[:, None] * ring + jj[None, :]).ravel()
        qb, qc, qd = qa + ring, qa + ring + 1, qa + 1
        indices.append(np.stack((qa, qd, qb, qb, qd, qc), axis=1).ravel())
        base += n * ring
    if not positions:
        return empty_mesh()
    return Mesh(np.concatenate(positions).ravel(), np.concatenate(normals).ravel(), np.concatenate(indices))


def profile_volume(parts) -> float:
    """Volume of the solid enclosed by a closed profile (all parts joined), via frustum sums."""
    pts = [pt for part in parts for pt in part]
    v = 0.0
    for i, (r0, x0) in enumerate(pts):
        r1, x1 = pts[(i + 1) % len(pts)]
        v += (r0 * r0 + r0 * r1 + r1 * r1) * (x1 - x0)
    return abs((math.pi / 3) * v)


def radius_at(points, x) -> float:
    if x <= points[0][1]:
        return points[0][0]
    for i in range(1, len(points)):
        r1, x1 = points[i]
        if x <= x1:
            r0, x0 = points[i - 1]
            return r0 + ((r1 - r0) * (x - x0)) / (x1 - x0) if x1 > x0 else r1
    return points[-1][0]


def radius_volume(points, x0, x1, steps=400) -> float:
    """Volume of revolution of r(x) between x0 and x1, where r is a polyline of [r, x] points sorted by x."""
    if x1 <= x0:
        return 0.0
    h = (x1 - x0) / steps
    v = 0.0
    for i in range(steps):
        r = radius_at(points, x0 + (i + 0.5) * h)
        v += r * r
    return math.pi * v * h
