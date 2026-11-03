"""Operations on mesh data shared by the gun builders: rigid transforms, scaling, merging, placed primitives."""

from __future__ import annotations

import math

import numpy as np

from .lathe import Mesh, empty_mesh, lathe
from .mat4 import chain, rotation_y, rotation_z, translation
from .shapes import box, prism, rod_profile


def item(mesh, model, material, clip=True) -> tuple:
    """One thing to draw. clip: False keeps it whole when the section cut is on."""
    return (mesh, model, material, clip)


def bake(mesh: Mesh, m) -> Mesh:
    """Apply a rigid transform to mesh data."""
    p = mesh.positions.astype(np.float64).reshape(-1, 3)
    n = mesh.normals.astype(np.float64).reshape(-1, 3)
    M = m.reshape(4, 4).T[:3, :3]  # m is flat column-major
    positions = p @ M.T + np.asarray(m[12:15], dtype=np.float64)
    normals = n @ M.T
    return Mesh(positions.ravel(), normals.ravel(), mesh.indices)


def scaled(mesh: Mesh, sx, sy, sz) -> Mesh:
    """Scale mesh data about the origin; normals by the inverse scale, renormalised."""
    s = np.array([sx, sy, sz], dtype=np.float64)
    p = mesh.positions.astype(np.float64).reshape(-1, 3) * s
    n = mesh.normals.astype(np.float64).reshape(-1, 3) / s
    length = np.linalg.norm(n, axis=1, keepdims=True)
    length[length == 0] = 1
    return Mesh(p.ravel(), (n / length).ravel(), mesh.indices)


def merge(*entries) -> Mesh:
    """Join several meshes into one. Pass (mesh, transform) pairs or bare meshes."""
    meshes = [bake(e[0], e[1]) if isinstance(e, (tuple, list)) else e for e in entries]
    if not meshes:
        return empty_mesh()
    offset = 0
    indices = []
    for m in meshes:
        indices.append(m.indices.astype(np.int64) + offset)
        offset += m.positions.size // 3
    return Mesh(np.concatenate([m.positions for m in meshes]), np.concatenate([m.normals for m in meshes]),
                np.concatenate(indices))


def box_at(sx, sy, sz, x, y, z):
    return (box(sx, sy, sz), translation(x, y, z))


def rod_x(r, x0, x1, y=0, z=0, seg=24):
    """A rod of radius r along x, at y, z."""
    return (lathe(rod_profile(r, x0, x1), seg), translation(0, y, z))


def rod_y(r, y0, y1, x, z=0, seg=24):
    """A rod of radius r along y, at x, z."""
    return (lathe(rod_profile(r, y0, y1), seg), chain(translation(x, 0, z), rotation_z(math.pi / 2)))


def pin_z(r, half, x, y, seg=32):
    """A pin along z through (x, y)."""
    return (lathe(rod_profile(r, -half, half), seg), chain(translation(x, y, 0), rotation_y(math.pi / 2)))


def grip_at(x, y_top, h, w, rake, sz) -> Mesh:
    """A pistol grip: top edge centred on x at y_top, raked back by `rake` per unit of height."""
    return prism([[x + w / 2, y_top], [x - w / 2, y_top], [x - w / 2 - rake * h, y_top - h], [x + w / 2 - rake * h, y_top - h]], sz)


def cut_x(x0, x1, a, b, make) -> list:
    """Boxes along x from x0 to x1, leaving out [a, b]: a receiver part with an opening cut from it."""
    if b <= x0 or a >= x1:
        return [make(x0, x1)]
    out = []
    if a - x0 > 0.5:
        out.append(make(x0, a))
    if x1 - b > 0.5:
        out.append(make(b, x1))
    return out
