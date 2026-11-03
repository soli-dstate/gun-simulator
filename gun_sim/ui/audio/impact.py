"""Sounds of the hit, synthesised here from the target's physics.

- A steel (or aluminium) plate rings in the modes of a free circular plate (Kirchhoff):
  f = lambda^2 / (2 pi a^2) sqrt(D / (rho h)), D = E h^3 / (12 (1 - nu^2)), each dying away at its loss factor
  (t60 = 2.2 / (eta f)). A hit near the middle mostly drives the axisymmetric modes. A hole lets it ring duller and shorter.
- The contact itself: a click as short as the projectile takes to stop on the face.
- A shot that goes through tears the steel (a short crunch); spall and debris, and splash, land around it a little later
  as scattered small hits.
- Gelatin: a wet, low thump as the temporary cavity swells, and a slap on the face.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from .engine import STREAM_RATE, ShotPlayer, one_pole

# Free circular plate, nu = 0.3: lambda^2 and whether the mode is axisymmetric (no nodal diameters).
PLATE_MODES = ((5.253, False), (9.084, True), (12.23, False), (20.52, False), (21.6, False), (33.06, False),
               (35.25, False), (38.55, True), (46.2, False), (52.91, False), (59.86, False), (87.8, True))
NU = 0.3
MAX_RING = 12.0       # s, the longest a plate rings for: a large thin one would go on for half a minute at its lowest note


def plate_sound(p: dict, fs: float = STREAM_RATE) -> tuple[np.ndarray, list]:
    """The ring of a plate hit, and the scattered small hits after it as (buffer, delay, gain)."""
    rnd = np.random.default_rng(int(p.get("seed") or 1) & 0xffffffff)
    h = p["thickness"]
    a = p["diameter"] / 2
    d_rigidity = p["modulus"] * h ** 3 / (12 * (1 - NU * NU))
    k = math.sqrt(d_rigidity / (p["density"] * h)) / (2 * math.pi * a * a)
    # Radiation and the chains it hangs from damp it as well as the steel's own loss; a hole more.
    eta = p["loss"] + 0.0025 + (0.006 if p.get("holed") else 0.0)
    level = min(1.0, 0.12 + 0.11 * math.log10(max(p["energy"], 1.0)))
    modes = []
    for l2, axi in PLATE_MODES:
        f = l2 * k * (1 + 0.004 * (rnd.random() - 0.5))
        w = 1.0 if axi else 0.25 + 0.35 * rnd.random()
        if 25 < f < 16000:
            modes.append((f, w))
    # Higher modes are driven harder by a shorter blow: weight by the contact's spectrum.
    contact = p.get("contact") or 1e-4
    fc = 1 / max(contact, 2e-6)
    # Each mode as (frequency, amplitude, 1/s of amplitude decay). It rings until all are 80 dB under the strongest.
    rings = [(f, w / math.sqrt(f / modes[0][0]) / (1 + (f / fc) ** 2), 6.9 / (2.2 / (eta * f))) for f, w in modes]
    strongest = max((amp for _, amp, _ in rings), default=1.0)
    seconds = max([math.log(amp / strongest * 1e4) / decay for _, amp, decay in rings] + [0.05])
    n = max(1, round(min(seconds, MAX_RING) * fs))
    t = np.arange(n) / fs
    d = np.zeros(n, dtype=np.float64)
    for f, amp, decay in rings:
        d += amp * np.exp(-decay * t) * np.sin(2 * math.pi * f * t + rnd.random() * 6.283)
    peak = float(np.abs(d).max())
    d *= level / (peak or 1.0)
    # Stopped by MAX_RING or not, it ends at nothing.
    last = round(0.2 * n)
    d[n - last:] *= np.cos(0.5 * np.pi * np.arange(1, last + 1) / max(last, 1)) ** 2
    # The click of the contact, and a crunch of tearing steel.
    click = min(n, round(min(0.004, max(3e-4, 3 * contact)) * fs))
    if click:
        noise = one_pole(rnd.uniform(-1, 1, click), 0.4)
        d[:click] += level * 0.9 * np.exp(-5 * np.arange(click) / click) * noise
    tear = p.get("tear") or 0.0
    if tear > 0:
        m = min(n, round(0.03 * fs))
        gate = np.where(rnd.random(m) < 0.3, 1.0, 0.3)
        d[:m] += level * 0.5 * tear * np.exp(-4 * np.arange(m) / max(m, 1)) * gate * rnd.uniform(-1, 1, m)
    scatter = _scatter(p.get("debris") or 0, 0.03, 0.35, 0.5, rnd, fs) + _scatter(p.get("splash") or 0, 0.01, 0.12, 0.25, rnd, fs)
    return d.astype(np.float32), scatter


def _scatter(count: float, t0: float, t1: float, gain: float, rnd: np.random.Generator, fs: float) -> list:
    """Pieces landing around: small, bright, quickly damped tinks, spread over [t0, t1] s."""
    n = min(14, round(math.sqrt(max(count, 0)) * 2))
    out = []
    if not n:
        return out
    t = np.arange(round(0.16 * fs)) / fs      # the slowest of them is 80 dB down by then
    for _ in range(n):
        f1 = 2500 + 6000 * rnd.random()
        f2 = f1 * (1.5 + rnd.random())
        d = (np.sin(2 * math.pi * f1 * t) + 0.5 * np.sin(2 * math.pi * f2 * t)) * np.exp(-t * (60 + 60 * rnd.random()))
        out.append((d.astype(np.float32), t0 + (t1 - t0) * rnd.random() ** 1.5, gain * (0.2 + 0.8 * rnd.random()) / math.sqrt(n)))
    return out


def gel_sound(p: dict, fs: float = STREAM_RATE) -> np.ndarray:
    """A hit on a gelatin block: energy (J) it leaves in it, cavity (m: the temporary cavity's widest)."""
    rnd = np.random.default_rng(int(p.get("seed", 3)) & 0xffffffff)
    energy, cavity = p["energy"], p["cavity"]
    level = min(1.0, 0.18 + 0.12 * math.log10(max(energy, 1.0)))
    # A bigger cavity swells slower and sounds lower.
    f0 = max(45.0, min(160.0, 9 / max(cavity, 0.01)))
    n = round(0.9 * fs)      # the rumble is 80 dB down by then
    t = np.arange(n) / fs
    # Thump: a falling sine; slap: noise, low-passed, very short; then a wet rumble.
    thump = np.sin(2 * math.pi * f0 * t * (1 - 0.6 * np.minimum(t / 0.12, 1))) * np.exp(-t / 0.06)
    slap = one_pole(rnd.uniform(-1, 1, n), 0.65) * np.exp(-t / 0.004)
    wet = one_pole(rnd.uniform(-1, 1, n), 0.95) * np.exp(-t / 0.08) * 3
    return (level * (0.9 * thump + 0.6 * slap + 0.4 * wet)).astype(np.float32)


class ImpactSound:
    """What the terminal view plays its hits through. The sounds are worked out on a thread of their own."""

    def __init__(self, player: ShotPlayer):
        self.player = player
        self.enabled = True
        self.volume = 0.7

    def plate(self, p: dict) -> None:
        if self.enabled:
            threading.Thread(target=self._plate, args=(dict(p),), daemon=True, name="plate sound").start()

    def _plate(self, p: dict) -> None:
        ring, scatter = plate_sound(p)
        self.player.play_direct(ring, 0.0, self.volume)
        for buffer, delay, gain in scatter:
            self.player.play_direct(buffer, delay, gain * self.volume)

    def gel(self, p: dict) -> None:
        if self.enabled:
            threading.Thread(target=lambda: self.player.play_direct(gel_sound(dict(p)), 0.0, self.volume), daemon=True, name="gel sound").start()
