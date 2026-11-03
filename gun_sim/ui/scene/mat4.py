"""4x4 matrices as flat column-major arrays of 16 doubles: m[12], m[13], m[14] is the translation.

A flat column-major array reshaped to (4, 4) in numpy's row order is the transpose of the matrix, and
(AB)^T = B^T A^T, so a product is the reshaped operands multiplied the other way round.
"""

from __future__ import annotations

import math

import numpy as np

_IDENTITY = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=np.float64)


def identity() -> np.ndarray:
    return _IDENTITY.copy()


def multiply(a, b) -> np.ndarray:
    return (b.reshape(4, 4) @ a.reshape(4, 4)).ravel()


def translation(x, y, z) -> np.ndarray:
    m = _IDENTITY.copy()
    m[12] = x
    m[13] = y
    m[14] = z
    return m


def perspective(fov_y, aspect, near, far) -> np.ndarray:
    f = 1 / math.tan(fov_y / 2)
    m = np.zeros(16)
    m[0] = f / aspect
    m[5] = f
    m[10] = (far + near) / (near - far)
    m[11] = -1
    m[14] = (2 * far * near) / (near - far)
    return m


def _normalize(a):
    length = math.hypot(a[0], a[1], a[2]) or 1
    return [a[0] / length, a[1] / length, a[2] / length]


def look_at(eye, target, up) -> np.ndarray:
    z = _normalize([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]])
    x = _normalize([up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]])
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    return np.array([x[0], y[0], z[0], 0,
                     x[1], y[1], z[1], 0,
                     x[2], y[2], z[2], 0,
                     -dot(x, eye), -dot(y, eye), -dot(z, eye), 1], dtype=np.float64)


def rotation_x(a) -> np.ndarray:
    """Rotation about the x axis by a radians."""
    m = _IDENTITY.copy()
    c, s = math.cos(a), math.sin(a)
    m[5] = c
    m[6] = s
    m[9] = -s
    m[10] = c
    return m


def rotation_y(a) -> np.ndarray:
    m = _IDENTITY.copy()
    c, s = math.cos(a), math.sin(a)
    m[0] = c
    m[2] = -s
    m[8] = s
    m[10] = c
    return m


def rotation_z(a) -> np.ndarray:
    m = _IDENTITY.copy()
    c, s = math.cos(a), math.sin(a)
    m[0] = c
    m[1] = s
    m[4] = -s
    m[5] = c
    return m


def chain(*ms) -> np.ndarray:
    """Product of any number of matrices, applied right to left."""
    out = ms[-1].reshape(4, 4)
    for m in reversed(ms[:-1]):
        out = out @ m.reshape(4, 4)
    return out.ravel()


def invert(m) -> np.ndarray:
    """The inverse; a singular matrix gives zeros."""
    try:
        return np.linalg.inv(m.reshape(4, 4)).ravel()
    except np.linalg.LinAlgError:
        return np.zeros(16)


def apply(m, p) -> list:
    """Matrix m applied to the point p."""
    x, y, z = p[0], p[1], p[2]
    return [m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14]]
