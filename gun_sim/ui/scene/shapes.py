"""Simple solids that aren't turned along the gun's axis: boxes, and profiles for spheres and tori
(revolve them with lathe() and rotate into place)."""

from __future__ import annotations

import math

from .lathe import Mesh


def box(sx, sy, sz) -> Mesh:
    """Axis-aligned box centred on the origin, with flat-shaded faces."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    # Each face: normal, then its four corners counter-clockwise seen from outside.
    faces = [
        ((1, 0, 0), ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz))),
        ((-1, 0, 0), ((-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz))),
        ((0, 1, 0), ((-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz))),
        ((0, -1, 0), ((-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz))),
        ((0, 0, 1), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
        ((0, 0, -1), ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz))),
    ]
    positions, normals, indices = [], [], []
    for f, (n, corners) in enumerate(faces):
        for c in corners:
            positions.extend(c)
            normals.extend(n)
        b = f * 4
        indices.extend((b, b + 1, b + 2, b, b + 2, b + 3))
    return Mesh(positions, normals, indices)


def prism(points, sz) -> Mesh:
    """Convex polygon [[x, y], ...] in the xy-plane, extruded to a slab of width sz centred on z = 0."""
    area = 0.0
    n = len(points)
    for i, (x, y) in enumerate(points):
        x2, y2 = points[(i + 1) % n]
        area += x * y2 - x2 * y
    pts = list(reversed(points)) if area < 0 else list(points)  # counter-clockwise
    hz = sz / 2
    positions, normals, indices = [], [], []

    def face(corners, nrm):
        b = len(positions) // 3
        for c in corners:
            positions.extend(c)
            normals.extend(nrm)
        for k in range(1, len(corners) - 1):
            indices.extend((b, b + k, b + k + 1))

    face([(x, y, hz) for x, y in pts], (0, 0, 1))
    face([(x, y, -hz) for x, y in reversed(pts)], (0, 0, -1))
    for i, (x, y) in enumerate(pts):
        x2, y2 = pts[(i + 1) % n]
        length = math.hypot(x2 - x, y2 - y) or 1
        face([(x, y, -hz), (x2, y2, -hz), (x2, y2, hz), (x, y, hz)], ((y2 - y) / length, -(x2 - x) / length, 0))
    return Mesh(positions, normals, indices)


def sphere_profile(r, cx=0, n=24):
    """Sphere of radius r centred at x = cx, as a lathe profile."""
    pts = []
    for k in range(n + 1):
        a = -math.pi / 2 + (k / n) * math.pi
        pts.append([r * math.cos(a), cx + r * math.sin(a)])
    return [pts]


def torus_profile(R, r, n=24):
    """Ring of tube radius r whose centre line has radius R about the lathe axis (x)."""
    pts = []
    for k in range(n + 1):
        # Counter-clockwise in (r, x), so the outward normal (dx, -dr) points away from the tube's centre line.
        a = (k / n) * 2 * math.pi
        pts.append([R + r * math.cos(a), r * math.sin(a)])
    return [pts]


def rod_profile(r, x0, x1, chamfer=None):
    """Solid rod of radius r from x0 to x1 with small chamfers."""
    if chamfer is None:
        chamfer = min(r * 0.3, (x1 - x0) / 4)
    return [
        [[0, x0], [r - chamfer, x0]],
        [[r - chamfer, x0], [r, x0 + chamfer]],
        [[r, x0 + chamfer], [r, x1 - chamfer]],
        [[r, x1 - chamfer], [r - chamfer, x1]],
        [[r - chamfer, x1], [0, x1]],
    ]


def tube_profile(ri, ro, x0, x1, chamfer=None):
    """Thick-walled tube from x0 to x1, outer radius ro, inner radius ri, with chamfered outer edges."""
    if chamfer is None:
        chamfer = min(0.8, (ro - ri) / 3, (x1 - x0) / 4)
    return [
        [[ri, x0], [ro - chamfer, x0]],
        [[ro - chamfer, x0], [ro, x0 + chamfer]],
        [[ro, x0 + chamfer], [ro, x1 - chamfer]],
        [[ro, x1 - chamfer], [ro - chamfer, x1]],
        [[ro - chamfer, x1], [ri, x1]],
        [[ri, x1], [ri, x0]],
    ]
