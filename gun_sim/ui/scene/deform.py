"""Crumpling a projectile: the projectile's own (lathe) mesh, bent by one mapping that covers what a target does to it.

The front of it, from xs to its tip, is squashed into a cap h long and spread: a point at radius r goes out to
r * E, where E rises from `base` at xs to e towards the front. A nose's points close to the axis stay close to it
(they make the cap's face) and its shoulder becomes the cap's rim, which is how a hollow point or soft point
mushrooms. Then
  petals: the rim splits into n petals (jacketed hollow points, monolithics),
    or with n = 0 frays raggedly by `amp` (soft points, lead);
  curl: the rim folds back towards the base, petals most;
  jag: the cap's face is torn (a bullet broken at its cannelure, an eroded rod);
  bend: the body bows sideways (a ricochet).
The whole body, xs at its base, spread to e, is a bullet pancaked on steel; a long xs..tip squashed into a short h
is a rod eroded down to a stub.
Normals are carried through the map's Jacobian, so hard edges stay hard.
"""

from __future__ import annotations

import math

import numpy as np

from .cartridge import js_div, js_hypot
from .jsobj import Obj, nz
from .lathe import Mesh


def _or_one(v):
    """JS `v || 1`: a zero or a NaN becomes 1 (Python's `or` would keep a NaN)."""
    return 1 if (not v or v != v) else v


def hash(n):
    s = math.sin(n * 127.1 + 311.7) * 43758.5453
    return s - math.floor(s)


def _noise1(x):
    """Smooth 1D value noise, period-free."""
    i = math.floor(x)
    f = x - i
    u = f * f * (3 - 2 * f)
    return hash(i) * (1 - u) + hash(i + 1) * u


def _ring(theta, seed, k=7):
    """Ragged noise round a circle (periodic in theta)."""
    # JS % keeps the sign of its left side, which is math.fmod (Python's % would not).
    t = math.fmod(math.fmod(theta / (2 * math.pi), 1) + 1, 1)
    # Blend the two ends so it joins up at theta = 2 pi.
    a = _noise1(t * k + seed * 13.1)
    b = _noise1((t - 1) * k + seed * 13.1)
    return a * (1 - t) + b * t


def _smooth(a, b, x):
    """Smoothstep of x across the edges a..b. (Not jsobj.smooth, which takes one value already scaled to 0..1.)"""
    t = min(1, max(0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def crumpler(p):
    """The mapping. p: {x0, x1 (the mesh's base and tip), R (its radius), xs, h, e, base = 1, petals = 0, amp = 0,
    curl = 0, jag = 0, bend = 0, seed = 0}."""
    x0, x1, R, xs, h, e = p.x0, p.x1, p.R, p.xs, p.h, p.e
    base = nz(p.base, 1)
    n = nz(p.petals, 0)
    amp = nz(p.amp, 0)
    curl = nz(p.curl, 0)
    jag = nz(p.jag, 0)
    bend = nz(p.bend, 0)
    seed = nz(p.seed, 0)
    span = max(x1 - xs, 1e-6)
    L = max(x1 - x0, 1e-6)

    def f(x, y, z):
        r = js_hypot(y, z)
        th = math.atan2(z, y)
        X = x
        if x > xs:
            u = min(1, (x - xs) / span)
            E = base + (e - base) * _smooth(0, 0.55, u)
            front = _smooth(0.25, 1, u)
            if n > 0:
                # Petals: lobes round the rim, with splits between them that open as it spreads.
                lobe = 0.5 + 0.5 * math.cos(n * th + seed)
                E *= 1 + amp * (lobe ** 0.6 - 0.6) * front
            elif amp > 0:
                E *= 1 + amp * (_ring(th, seed) - 0.5) * 2 * front
            X = xs + h * (1 - (1 - u) * (1 - u))
            r *= E
            # Folding back: what has spread past the original radius curls towards the base.
            out = max(0, r - R)
            X -= curl * out * ((0.6 + 0.4 * math.cos(n * th + seed)) if n > 0 else 1) * front
            if jag > 0:
                X += jag * R * (_ring(th * 1.7, seed + 3, 11) - 0.5) * 2 * front * (1 - min(1, js_div(r, R * e)) * 0.5)
        Y = r * math.cos(th)
        Z = r * math.sin(th)
        if bend:
            q = (X - x0) / L
            Y += bend * L * (q * q)
        return [X, Y, Z]

    return f


def crumple(mesh, params):
    """Mesh data {positions, normals, indices} bent by crumpler(params)."""
    f = crumpler(params)
    # Float32 values read back as doubles, as the JS does when it reads its Float32Arrays.
    P = mesh.positions.astype(np.float64).tolist()
    N = mesh.normals.astype(np.float64).tolist()
    positions = [0.0] * len(P)
    normals = [0.0] * len(N)
    eps = max(1e-3, (params.x1 - params.x0) * 1e-4)
    for i in range(0, len(P), 3):
        x, y, z = P[i], P[i + 1], P[i + 2]
        q = f(x, y, z)
        positions[i], positions[i + 1], positions[i + 2] = q[0], q[1], q[2]
        # Jacobian columns by central differences; the normal goes as the inverse transpose (cofactors).
        fx1, fx0 = f(x + eps, y, z), f(x - eps, y, z)
        fy1, fy0 = f(x, y + eps, z), f(x, y - eps, z)
        fz1, fz0 = f(x, y, z + eps), f(x, y, z - eps)
        a = [(fx1[k] - fx0[k]) / (2 * eps) for k in range(3)]
        b = [(fy1[k] - fy0[k]) / (2 * eps) for k in range(3)]
        c = [(fz1[k] - fz0[k]) / (2 * eps) for k in range(3)]
        # cof(J) = [b x c, c x a, a x b] as rows; n' = cof(J) n.
        bc = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]]
        ca = [c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2], c[0] * a[1] - c[1] * a[0]]
        ab = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        nx, ny, nzv = N[i], N[i + 1], N[i + 2]
        mx = bc[0] * nx + ca[0] * ny + ab[0] * nzv
        my = bc[1] * nx + ca[1] * ny + ab[1] * nzv
        mz = bc[2] * nx + ca[2] * ny + ab[2] * nzv
        det = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2]
        if det < 0:
            mx, my, mz = -mx, -my, -mz
        ln = _or_one(js_hypot(mx, my, mz))
        normals[i], normals[i + 1], normals[i + 2] = mx / ln, my / ln, mz / ln
    return Mesh(positions, normals, mesh.indices)


def extent(mesh):
    """Length along x, and radius, of mesh data."""
    P = mesh.positions.astype(np.float64).tolist()
    x0, x1, R = math.inf, -math.inf, 0
    for i in range(0, len(P), 3):
        x0 = min(x0, P[i])
        x1 = max(x1, P[i])
        R = max(R, js_hypot(P[i + 1], P[i + 2]))
    return Obj(x0=x0, x1=x1, R=R)


def partway(p, k):
    """Lerp crumple params from untouched (k = 0) to fully crumpled (k = 1)."""
    # The cap shortens geometrically, so that as it spreads (by e^2) its volume stays about the same.
    h0 = max(p.x1 - p.xs, 1e-6)
    return Obj(p,
               h=h0 * (max(p.h, 1e-6) / h0) ** k,
               e=1 + (p.e - 1) * k,
               base=1 + (nz(p.base, 1) - 1) * k,
               amp=nz(p.amp, 0) * k,
               curl=nz(p.curl, 0) * k,
               jag=nz(p.jag, 0) * k,
               bend=nz(p.bend, 0) * k)


def _cross(P, Q, S):
    u = [Q[0] - P[0], Q[1] - P[1], Q[2] - P[2]]
    w = [S[0] - P[0], S[1] - P[1], S[2] - P[2]]
    return [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]


def chunks(items):
    """Irregular chunks (fragments, spall, splash): one mesh, each chunk a squashed, turned octahedron at its spot."""
    # items: [{p: [x, y, z], s: size, seed}]
    positions, normals, indices = [], [], []
    for item in items:
        p, s, seed = item.p, item.s, item.seed

        def k(i):
            return hash(seed * 7.3 + i)

        ax = s * (0.6 + 0.8 * k(1))
        ay = s * (0.4 + 0.6 * k(2))
        az = s * (0.3 + 0.7 * k(3))
        verts = [[ax, 0, 0], [-ax * (0.5 + k(4)), 0, 0], [0, ay, 0], [0, -ay * (0.5 + k(5)), 0], [0, 0, az],
                 [0, 0, -az * (0.6 + k(6))]]
        faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
        # A random turn.
        a = k(7) * 6.283
        b = k(8) * 6.283
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)

        def rot(v):
            x, y, z = v
            x1 = ca * x - sa * y
            y1 = sa * x + ca * y
            return [x1, cb * y1 - sb * z, sb * y1 + cb * z]

        v = [rot(q) for q in verts]
        for ia, ib, ic in faces:
            A, B, C = v[ia], v[ib], v[ic]
            # Wound counter-clockwise seen from outside: the face's normal points away from the chunk's centre.
            n = _cross(A, B, C)
            if n[0] * (A[0] + B[0] + C[0]) + n[1] * (A[1] + B[1] + C[1]) + n[2] * (A[2] + B[2] + C[2]) < 0:
                B, C = C, B
                n = [-q for q in n]
            nl = _or_one(js_hypot(*n))
            b0 = len(positions) // 3                    # whole vertices (three numbers each)
            for q in (A, B, C):
                positions.extend((q[0] + p[0], q[1] + p[1], q[2] + p[2]))
                normals.extend((n[0] / nl, n[1] / nl, n[2] / nl))
            indices.extend((b0, b0 + 1, b0 + 2))
    return Mesh(positions, normals, indices)
