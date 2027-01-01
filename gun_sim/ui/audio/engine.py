"""Plays synthesised shots through the sound card.

The simulator does the physics and hands over pressure at each ear, in pascals, plus the blast at 1 m as thrown
forward, sideways and back (the "references") to feed reflections, and the supersonic part of the trajectory (the
"crack source"). Here we add what depends on the surroundings and on playback: reverb and echoes of the blast and of
the crack, hearing protection, level (with an optional overloaded recorder), a limiter and bursts.

    the shot's mix, rendered once per surroundings, one buffer per part
        blast, jet, crack, gap, device (L/R) ............ as they are
        reference front, side, rear ..................... convolved with that side's impulse response
        crack echoes (L/R) .............................. rendered from the trajectory
    hearing protection ................................... filtered into those buffers
    mixer, on the sound card's thread
        part faders, then level: straight through, or driven into a saturating recorder, then a limiter

Each part has a fader of its own, because everything in a part starts from the same instant.

The shot comes in stems, one per event, each with its time after ignition. Everything acoustic about the shot plays
together, echoes in time with the blast. On the range the mix and the action's clacks follow the animation's clock:
each starts when the slowed-down clock reaches it and, if the sound is stretched, plays slowed down with it (down to
MIN_RATE, below which a blast would only be a rumble), speeding up as the clock does.

The mixer runs Python on the sound card's thread, so a voice has to be cheap. A long burst at full speed is rendered
ahead into one track per part, so 400 rounds from a rotary gun cost the same as one.

A sound that has started plays out to its end, under whatever comes next and at its own level. Only asking for silence
ends one early, and that falls away over FADE_OUT rather than stopping dead.
"""

from __future__ import annotations

import math
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field

import numpy as np

P_REF = 20e-6
MIN_RATE = 0.25       # slowest a stem plays at when it follows the slow motion
LOOKAHEAD = 0.1       # s (real) of the animation's clock scheduled ahead
SYNC_SLACK = 0.08     # s (real) the sound may trail the animation, so that a shot is heard from its very start
LATE_START = 0.05     # s of a sound that may be missed before it starts part-way through instead of from the top
RISE = 0.005          # s a sound started part-way through takes to come up, so that it doesn't start on a step
# The recorder's operator rides the level: a shot quieter or louder than this is brought towards it, leaving this share of the
# difference, so a distant or an echoless shot is still heard and still sounds further off than a close one.
TARGET_LOUDNESS = -17.0      # dB re full scale, over the loudest LOUDNESS_TIME, before the volume
LOUDNESS_KEPT = 0.3
LOUDNESS_TIME = 0.4          # s
# How far the muzzle blast itself is pushed past full scale. Right by the gun it would be by 36 dB or more, which squares it
# off into a few ms of flat top: a toy's pop, with none of the crunch. What rings out after it isn't held back.
BLAST_OVERLOAD = 18.0        # dB
BLAST_PARTS = ("blast", "device")
LOUDNESS_SPAN = 3.0          # s of the sound looked at
# What the ground, the shooter and whatever else is right by the gun scatter of the blast, in any surroundings: the weight of
# a shot heard from close up. It fades with distance as the blast does, so further off the rest of the echoes bury it.
NEARBY = {"rt60": 0.35, "energy": 6e-4, "start": 0.002, "lp": (900, 120)}
# What the ground and the growth along the bullet's path scatter of its crack, as the shock sweeps over them. The shock itself
# is a fraction of a ms long: with nothing after it, it's a click. Rough ground rounds it off, so what comes back is far
# duller than it ("soft", Hz): as bright as the crack, it would be a hiss.
SWEPT = {"rt60": 0.4, "energy": 1.0, "start": 0.0005, "lp": (1500, 200), "soft": 500}
SIDES = ("front", "side", "rear")
MAX_ECHO = 10.0       # s, echoes arriving later than this are dropped
# Every echo and the reverb run on until this far down (dB), so that none stops audibly short even with the recorder's
# drive bringing the tail up by 36 dB or more.
DECAY_DB = 100.0
DECAY_E = DECAY_DB / 8.686   # the same, in time constants of an exponential decay
BURST_E = 70.0 / 8.686       # a smeared reflection stops here: it's itself far below the blast, so this is below 16 bits
FRESNEL_HZ = 500.0    # frequency whose Fresnel zone sets how much of a surface reflects as one
MAX_PATCHES = 600     # per surface

STREAM_RATE = 48000
BLOCK = 1024          # frames per callback
LATENCY = 0.08        # s buffered ahead: the callback needs Python's lock, which drawing a frame can hold for 15 ms or more
# Frames mixed at a time on the sound card's thread. NumPy lets go of Python's lock for any operation on over 500 numbers,
# and getting it back can take a whole frame of the window each time. Pieces this small (x 2 channels) never let go of it.
CHUNK = 128
MAX_VOICES = 192
FADE_OUT = 0.08       # s a stopped voice takes to fall DECAY_DB: evenly in dB, as a straight line stays flat through the recorder's drive and then drops
BURST_TRACK = 6       # shots in a burst from which it is rendered ahead into one track
IDLE_CLOSE = 30.0     # s of silence before the sound card is let go

# The parts of a shot that can each be turned up, down or off, in mix order.
SOUND_PARTS = {
    "blast": "Muzzle blast & jet",
    "crack": "Supersonic crack",
    "gap": "Cylinder gap",
    "device": "Suppressor ring",
    "action": "Action",
    "drive": "Drive & rotor",
    "echoes": "Echoes & reverb",
    "crackEchoes": "Crack echoes",
}


def part_of(stem) -> str:
    return stem.kind if stem.kind in SOUND_PARTS else "blast"


# Surroundings. Levels are relative to the blast at 1 m, so they keep their real proportion to the direct sound at any
# listener distance.
#   tail: diffuse reverb {rt60 s, energy (sum of IR^2), start s, lp: (Hz at start, Hz at end),
#           reach: m from the gun by which it has halved. A room's reverb fills it nearly evenly}
#   echoes: hand-placed reflections, for multiple bounces (flutter between walls):
#           (delay s, amplitude, smear s, low-pass Hz, "front" | "side" | "rear")
#   surfaces: reflecting faces in the horizontal plane at muzzle height, from the muzzle: x downrange, y to the left (m).
#           Each is cut into patches and every patch sends back both the muzzle blast and the bullet's crack, so long
#           surfaces give rolling echoes. {from, to, refl (pressure reflection 0-1), lp (Hz, surface roughness),
#           smear (s), level: share of that heard as a distinct echo (1 if left out), blast: False to leave the blast to `echoes`}
#   stop: m downrange where the bullet stops (backstop, hillside), else it flies on
ENVIRONMENTS = {
    "none": {"label": "Free field (no surroundings)"},
    "open": {
        "label": "Open field, treeline 120 m",
        # The ground, grass and trees scatter the blast back all the while. The treeline and the hill are soft and ragged, so
        # most of what they return is in that tail: as clean echoes they'd be bursts of hiss on their own after a silence.
        "tail": {"rt60": 2.5, "energy": 1.5e-4, "start": 0.004, "lp": (3000, 700), "reach": 25},
        "surfaces": [
            {"from": (120, -250), "to": (120, 250), "refl": 0.35, "lp": 3000, "smear": 0.008, "level": 0.18},
            {"from": (450, -700), "to": (450, 700), "refl": 0.45, "lp": 1800, "smear": 0.02, "level": 0.012},  # hillside behind
        ],
        "stop": 450,
    },
    "forest": {
        "label": "Forest",
        "tail": {"rt60": 1.8, "energy": 3e-4, "start": 0.004, "lp": (3000, 600), "reach": 25},
        # Trunks scatter like loose rows of reflectors on every side.
        "surfaces": [{"from": (-200, y), "to": (400, y), "refl": 0.12 if abs(y) < 30 else 0.09, "lp": 2500, "smear": 0.015} for y in (20, -20, 55, -55)],
        "stop": 300,
    },
    "indoor": {
        "label": "Indoor range (concrete)",
        "tail": {"rt60": 1.1, "energy": 0.15, "start": 0.006, "lp": (9000, 2500), "reach": 100},
        "echoes": [(0.007, 0.12, 0.001, 9000, "side"), (0.011, 0.09, 0.0015, 8000, "side"), (0.016, 0.07, 0.002, 7000, "rear"),
                   (0.024, 0.05, 0.003, 6000, "side"), (0.031, 0.04, 0.004, 5000, "front")],
        # Side walls 3 m out and the backstop at 25 m; the blast is in `echoes`, these return the crack.
        "surfaces": [
            {"from": (-5, 3), "to": (25, 3), "refl": 0.8, "lp": 8000, "smear": 0.001, "blast": False},
            {"from": (-5, -3), "to": (25, -3), "refl": 0.8, "lp": 8000, "smear": 0.001, "blast": False},
            {"from": (25, -3), "to": (25, 3), "refl": 0.3, "lp": 4000, "smear": 0.002, "blast": False},
        ],
        "stop": 25,
    },
    "urban": {
        "label": "Street between buildings",
        "tail": {"rt60": 1.3, "energy": 1e-3, "start": 0.02, "lp": (5000, 1200), "reach": 40},
        # Flutter between two facades 15 m either side: one round trip every 87 ms.
        "echoes": [(0.044 + 0.0437 * i, 0.03 * 0.72 ** i, 0.004 + 0.002 * i, 6000 - 400 * i, "side") for i in range(10)],
        "surfaces": [{"from": (-150, y), "to": (300, y), "refl": 0.7, "lp": 6000, "smear": 0.003, "blast": False} for y in (15, -15)],
        "stop": 300,
    },
    "valley": {
        "label": "Mountain valley",
        "tail": {"rt60": 1.0, "energy": 2e-5, "start": 0.02, "lp": (3000, 800), "reach": 60},
        "surfaces": [
            {"from": (-800, 250), "to": (1200, 250), "refl": 0.8, "lp": 2200, "smear": 0.025},
            {"from": (-800, -250), "to": (1200, -250), "refl": 0.8, "lp": 2200, "smear": 0.025},
            {"from": (900, -250), "to": (900, 250), "refl": 0.8, "lp": 1800, "smear": 0.03},  # head of the valley
        ],
        "stop": 900,
    },
}

# Hearing protection: broadband attenuation plus filters for its frequency shape (passive protectors block highs far
# better than lows).
PROTECTION = {
    "none": {"label": "No hearing protection", "gain": 0, "filters": []},
    "plugs": {"label": "Foam earplugs", "gain": -28, "filters": [("highshelf", 1500, -8)]},
    "muffs": {"label": "Earmuffs", "gain": -14, "filters": [("highshelf", 500, -18), ("lowpass", 3500, 0)]},
    "both": {"label": "Plugs + earmuffs", "gain": -38, "filters": [("highshelf", 500, -16), ("lowpass", 2500, 0)]},
}


# ---- geometry of the surroundings ----

def air_lowpass(dist: float) -> float:
    """Low-pass (Hz) standing in for air absorption over a path: about 3 dB down there (ISO 9613, 50 % RH)."""
    return min(16000.0, max(400.0, 4000.0 * (3.0 / (0.025 * max(dist, 1.0))) ** (2.0 / 3.0)))


def patches(surface: dict) -> list[dict]:
    """Points along a surface, each standing for w metres of it, with the surface's normal."""
    x0, y0 = surface["from"]
    x1, y1 = surface["to"]
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(1, min(MAX_PATCHES, math.ceil(length)))
    out = []
    for i in range(n):
        f = (i + 0.5) / n
        out.append({"x": x0 + (x1 - x0) * f, "y": y0 + (y1 - y0) * f, "w": length / n, "nx": -(y1 - y0) / length, "ny": (x1 - x0) / length})
    return out


def pan(dx: float, dy: float, facing_deg: float) -> tuple[float, float]:
    """Left/right gains for sound arriving from (dx, dy) relative to the listener's head."""
    phi = facing_deg * math.pi / 180
    s = (dx * math.sin(phi) + dy * math.cos(phi)) / (math.hypot(dx, dy) or 1.0)  # +1 = from the left
    return math.sqrt(1 + 0.6 * s), math.sqrt(1 - 0.6 * s)


def side_weights(cos: float) -> dict:
    """Share of the front/side/rear references for a direction at cos(theta) from the bore."""
    return {"front": cos, "side": 1 - cos, "rear": 0.0} if cos >= 0 else {"front": 0.0, "side": 1 + cos, "rear": -cos}


def patch_gain(p: dict, source: tuple, d1: float, d2: float, lx: float, ly: float, c: float) -> float:
    """How much of a patch reflects towards the listener.

    Patches are summed in energy, so the ones within a Fresnel zone of the mirror point add up to a plain mirror
    reflection; further out the surface scatters (Lambert). 0 if source and listener are on different sides of it.
    """
    a = p["nx"] * (source[0] - p["x"]) + p["ny"] * (source[1] - p["y"])
    b = p["nx"] * (lx - p["x"]) + p["ny"] * (ly - p["y"])
    if a * b <= 0:
        return 0.0
    fresnel = math.sqrt((c / FRESNEL_HZ) * d1 * d2 / (d1 + d2))
    return math.sqrt(min(1.0, p["w"] / fresnel) * abs(a) / d1 * abs(b) / d2)


def blast_echoes(env: dict, geom: dict) -> list[dict]:
    """Echoes of the muzzle blast off an environment's surfaces: delays after the direct blast."""
    lx, ly, lz = geom["listener"]
    c = geom["c"]
    direct = math.hypot(lx, ly, lz)
    out = []
    for surf in env.get("surfaces", ()):
        if surf.get("blast") is False:
            continue
        for p in patches(surf):
            d1 = math.hypot(p["x"], p["y"])
            d2 = math.hypot(lx - p["x"], ly - p["y"], lz)
            delay = (d1 + d2 - direct) / c
            if delay > MAX_ECHO:
                continue
            amp = surf["refl"] * patch_gain(p, (0, 0), d1, d2, lx, ly, c) / (d1 + d2)
            if amp < 1e-7:
                continue
            gl, gr = pan(p["x"] - lx, p["y"] - ly, geom["facing"])
            out.append({"delay": delay, "amp": amp, "gl": gl, "gr": gr, "smear": surf["smear"], "lp": min(surf["lp"], air_lowpass(d1 + d2)),
                        "weights": side_weights(p["x"] / d1), "level": surf.get("level", 1.0)})
    return out


def crack_echoes(env: dict, geom: dict, src: dict | None) -> list[dict]:
    """Echoes of the supersonic crack.

    The Mach cone reaches a patch first from the point on the trajectory that minimises (time there + distance / c);
    it is then an N-wave (Whitham) that keeps weakening along the way back as if the surface were a mirror. Times are
    s after ignition.
    """
    if not src:
        return []
    lx, ly, lz = geom["listener"]
    c = src["sound_speed"]
    stop = env.get("stop", math.inf)
    xs, ts = np.asarray(src["x"], dtype=np.float64), np.asarray(src["t"], dtype=np.float64)
    last = len(xs) - 1
    while last > 0 and xs[last] > stop:
        last -= 1
    head_x, head_t = xs[: last + 1], ts[: last + 1]
    out = []
    for surf in env.get("surfaces", ()):
        for p in patches(surf):
            arrival = head_t + np.hypot(p["x"] - head_x, p["y"]) / c
            ib = int(np.argmin(arrival))
            best = float(arrival[ib])
            # At the muzzle or the end of the supersonic flight: the cone never sweeps this patch.
            if ib <= 0 or ib >= last:
                continue
            ex = float(xs[ib])
            d1 = math.hypot(p["x"] - ex, p["y"])
            d2 = math.hypot(lx - p["x"], ly - p["y"], lz)
            when = src["exit_time"] + best + d2 / c
            if when > MAX_ECHO:
                continue
            miss = max(abs(p["y"]), 2.0)
            path = miss + d2
            dp = src["kp"][ib] * path ** -0.75
            amp = surf["refl"] * patch_gain(p, (ex, 0), d1, d2, lx, ly, c) * dp
            if amp < 1e-4:
                continue
            gl, gr = pan(p["x"] - lx, p["y"] - ly, geom["facing"])
            out.append({"time": when, "amp": amp, "gl": gl, "gr": gr, "duration": src["kt"][ib] * path ** 0.25, "smear": surf["smear"],
                        "lp": min(surf["lp"], air_lowpass(d1 + d2)), "level": surf.get("level", 1.0)})
    return out


# ---- signal helpers ----

def fft_size(n: int) -> int:
    """A length at least n that transforms quickly."""
    size = 1
    while size < n:
        size *= 2
    for trial in (size // 2 * 5 // 4, size // 2 * 3 // 2):   # 5/8 and 3/4 of the power of two
        if trial >= n:
            return trial
    return size


def one_pole(x: np.ndarray, a: float, tail: int = 0) -> np.ndarray:
    """y[n] = (1 - a) x[n] + a y[n - 1] along the first axis, done in the frequency domain, with `tail` extra samples."""
    n = len(x) + tail
    size = fft_size(n + int(DECAY_E / (1 - a)) + 1)
    w = 2 * np.pi * np.arange(size // 2 + 1) / size
    response = (1 - a) / (1 - a * np.exp(-1j * w))
    if x.dtype == np.float32:
        response = response.astype(np.complex64)
    if x.ndim == 2:
        response = response[:, None]
    return np.fft.irfft(np.fft.rfft(x, size, axis=0) * response, size, axis=0)[:n]


class _Noise:
    """Bursts of noise to draw from, so thousands of reflections don't each generate their own. A surface's patches arrive
    at different moments, so a pool of a few kinds sums to the same diffuse sound."""

    KINDS = 24

    def __init__(self, rng: np.random.Generator, length: int = 1 << 19):
        self.values = rng.uniform(-1.0, 1.0, length).astype(np.float32)
        self.rng = rng
        self.kinds: dict[int, list] = {}

    def burst(self, tau: float) -> tuple[np.ndarray, float]:
        """White noise under an exponential decay of tau samples, starting with a unit impulse, and its energy."""
        key = round(tau)
        kinds = self.kinds.get(key)
        if kinds is None:
            n = min(math.ceil(tau * BURST_E) + 1, len(self.values))
            env = np.exp(-np.arange(n) / tau).astype(np.float32)
            kinds = self.kinds[key] = []
            for _ in range(self.KINDS):
                start = int(self.rng.integers(0, len(self.values) - n + 1))
                x = self.values[start: start + n] * env
                x[0] = 1.0
                kinds.append((x, float(np.dot(x, x))))
        return kinds[int(self.rng.integers(0, self.KINDS))]


def _band_of(lp: float) -> int:
    """Third-octave bands: reflections close enough in brightness to share one low-pass filter."""
    return round(3 * math.log2(max(lp, 1.0)))


def add_bursts(h: np.ndarray, taps: list, fs: float, noise: _Noise) -> None:
    """Reflections off rough surfaces arrive smeared in time: each is a burst of noise whose total energy equals that of
    a single reflection of its amplitude. taps: (delay s, amplitude, smear s, low-pass Hz). The bursts of a band are laid
    down as white noise, and the whole band is then filtered once."""
    bands: dict[int, np.ndarray] = {}
    n_h = len(h)
    for delay, amp, smear, lp in taps:
        n0 = int(delay * fs)
        if n0 >= n_h:
            continue
        band = _band_of(lp)
        a = math.exp(-2 * math.pi * 2 ** (band / 3) / fs)
        x, energy = noise.burst(max(smear * fs, 1.0))
        energy *= (1 - a) / (1 + a)      # after the filter
        m = min(len(x), n_h - n0)
        buf = bands.get(band)
        if buf is None:
            buf = bands[band] = np.zeros(n_h, dtype=np.float32)
        buf[n0: n0 + m] += x[:m] * (amp / math.sqrt(energy or 1.0))
    for band, buf in bands.items():
        h += one_pole(buf, math.exp(-2 * math.pi * 2 ** (band / 3) / fs))


def decaying_tail(length: int, tail: dict, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Exponentially decaying noise, low-passed more and more over time (air and surfaces absorb highs faster), scaled to
    the requested energy. The falling cutoff is a crossfade through fixed filters."""
    out = np.zeros(length, dtype=np.float32)
    n0 = int(tail["start"] * fs)
    n = length - n0
    if n <= 0:
        return out
    t = np.arange(n) / fs
    rt60 = tail["rt60"]
    x = (rng.uniform(-1.0, 1.0, n) * np.exp(-6.91 * t / rt60)).astype(np.float32)
    frac = np.minimum(1.0, t / rt60)
    lp0, lp1 = tail["lp"]
    bands = np.geomspace(lp0, lp1, 8)
    where = frac * (len(bands) - 1)
    lower = np.minimum(where.astype(np.int32), len(bands) - 2)
    f = where - lower
    f = f.astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    for i, fc in enumerate(bands):
        pick = (lower == i) | (lower == i - 1)
        if not pick.any():
            continue
        copy = one_pole(x, math.exp(-2 * math.pi * fc / fs))
        w = np.where(lower == i, 1 - f, f)
        y[pick] += copy[pick] * w[pick]
    y *= np.minimum(1.0, t / 0.004).astype(np.float32)     # a short fade-in so the tail does not start with a click
    energy = float(np.dot(y, y))
    out[n0:] = y * (math.sqrt(tail["energy"] / energy) if energy > 0 else 0.0)
    return out


def build_irs(env: dict, geom: dict, fs: float, rng: np.random.Generator) -> dict:
    """Impulse responses for a set of surroundings, one per reference (front, side, rear): arrays of (n, 2), or None
    where nothing reflects that part of the blast."""
    taps = {side: [] for side in SIDES}   # (delay, left amp, right amp, smear, lp)
    away = math.hypot(*geom["listener"])
    reach = (env.get("tail") or {}).get("reach")
    fall = 1 / (1 + away / reach) if reach else 1.0      # of what isn't worked out from the geometry
    for delay, amp, smear, lp, side in env.get("echoes", ()):
        amp *= fall
        taps[side].append((delay, amp, amp, smear, lp))
    for e in blast_echoes(env, geom):
        for side in SIDES:
            w = e["weights"][side]
            if w > 0.01:
                w *= e["level"]
                taps[side].append((e["delay"], e["amp"] * w * e["gl"], e["amp"] * w * e["gr"], e["smear"], e["lp"]))
    noise = _Noise(rng)
    irs = {}
    for side in SIDES:
        tail = env.get("tail") if side == "side" else None
        near = NEARBY if side == "side" else None
        if not near and not taps[side]:
            irs[side] = None
            continue
        echo_end = max((d + (smear + 1 / (2 * math.pi * lp)) * DECAY_E for d, _, _, smear, lp in taps[side]), default=0.0)
        # rt60 is the time to fall 60 dB: run the tail on until DECAY_DB down.
        length = math.ceil(fs * max(echo_end, *(x["start"] + x["rt60"] * DECAY_DB / 60 for x in (tail, near) if x), 0.0) + fs * 0.05)
        ir = np.zeros((length, 2), dtype=np.float32)
        for ch in range(2):
            h = decaying_tail(length, tail, fs, rng) if tail else np.zeros(length, dtype=np.float32)
            h *= fall
            add_bursts(h, [(d, ar if ch else al, smear, lp) for d, al, ar, smear, lp in taps[side]], fs, noise)
            if near:
                h += decaying_tail(length, near, fs, np.random.default_rng(ch)) / max(1.0, away)
            ir[:, ch] = h
        irs[side] = ir
    return irs


def render_crack_echoes(env: dict, geom: dict, src: dict | None, fs: float, rng: np.random.Generator) -> tuple | None:
    """The crack's echoes as one stereo track: (time of sample 0 in s after ignition, array of (n, 2)), or None."""
    echoes = crack_echoes(env, geom, src)
    if not echoes:
        return None
    t0 = min(e["time"] for e in echoes) - 0.002
    t1 = max(e["time"] + e["smear"] + e["duration"] + DECAY_E / (2 * math.pi * e["lp"]) for e in echoes) + 0.05
    length = math.ceil((t1 - t0) * fs)
    out = np.zeros((length, 2), dtype=np.float32)
    bands: dict[int, np.ndarray] = {}
    for e in echoes:
        n_n = max(2, round(e["duration"] * fs))
        wave_shape = e["amp"] * e["level"] * (1 - 2 * np.arange(n_n) / (n_n - 1))   # the N-wave
        band = _band_of(e["lp"])
        buf = bands.get(band)
        if buf is None:
            buf = bands[band] = np.zeros((length, 2), dtype=np.float32)
        for ch, gain in enumerate((e["gl"], e["gr"])):
            # Rough surfaces spread the return a little, differently for each ear.
            n0 = int((e["time"] - t0 + rng.random() * e["smear"]) * fs)
            m = min(n_n, length - n0)
            if m > 0:
                buf[n0: n0 + m, ch] += wave_shape[:m] * gain
    for band, buf in bands.items():
        out += one_pole(buf, math.exp(-2 * math.pi * 2 ** (band / 3) / fs)).astype(np.float32)
    return t0, out


def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """A mono signal through a stereo impulse response."""
    n = len(x) + len(h) - 1
    size = fft_size(n)
    spectrum = np.fft.rfft(x, size)[:, None] * np.fft.rfft(h, size, axis=0)
    return np.fft.irfft(spectrum, size, axis=0)[:n].astype(np.float32)


def biquad(kind: str, freq: float, gain_db: float, fs: float) -> tuple:
    """Web Audio's filters: (b0, b1, b2, a0, a1, a2)."""
    w0 = 2 * math.pi * freq / fs
    cos, sin = math.cos(w0), math.sin(w0)
    if kind == "lowpass":
        alpha = sin / (2 * 10 ** (1 / 20))   # Web Audio's default Q of 1, which it takes in dB
        return (1 - cos) / 2, 1 - cos, (1 - cos) / 2, 1 + alpha, -2 * cos, 1 - alpha
    # High shelf, with a slope of 1.
    a = 10 ** (gain_db / 40)
    alpha = sin / 2 * math.sqrt(2.0)
    root = 2 * math.sqrt(a) * alpha
    return (a * ((a + 1) + (a - 1) * cos + root), -2 * a * ((a - 1) + (a + 1) * cos), a * ((a + 1) + (a - 1) * cos - root),
            (a + 1) - (a - 1) * cos + root, 2 * ((a - 1) - (a + 1) * cos), (a + 1) - (a - 1) * cos - root)


def protect(data: np.ndarray, name: str, fs: float) -> np.ndarray:
    """A buffer as heard through hearing protection, leaving its broadband attenuation to the level stage."""
    filters = PROTECTION[name]["filters"]
    if not filters or not len(data):
        return data
    n = len(data) + int(fs * 0.02)
    size = fft_size(n)
    w = 2 * np.pi * np.arange(size // 2 + 1) / size
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    response = np.ones_like(z1)
    for kind, freq, gain in filters:
        b0, b1, b2, a0, a1, a2 = biquad(kind, freq, gain, fs)
        response = response * (b0 + b1 * z1 + b2 * z2) / (a0 + a1 * z1 + a2 * z2)
    out = np.fft.irfft(np.fft.rfft(data, size, axis=0) * response[:, None], size, axis=0)
    return out[:n].astype(np.float32)


def stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack((np.asarray(left, dtype=np.float32), np.asarray(right, dtype=np.float32)), axis=1)


def _add_at(buffer: np.ndarray, data: np.ndarray, offset: int) -> None:
    m = min(len(data), len(buffer) - offset)
    if m > 0:
        buffer[offset: offset + m] += data[:m]


# ---- a shot, ready to play ----

@dataclass
class Stem:
    name: str
    kind: str
    time: float
    left: np.ndarray
    right: np.ndarray
    refs: dict | None


@dataclass
class Mix:
    """A shot in some surroundings, through some protection."""
    time: float                  # s after ignition of its first sample
    buffers: dict                # part: (n, 2)
    stems: dict                  # id(stem): (n, 2), the action's clacks and the drive
    duration: float = 0.0
    fs: float = 48000.0
    probe: np.ndarray | None = None     # the start of it as it is without protection, all parts together
    peak: float = 0.0                   # Pa, the same
    blast: np.ndarray | None = None     # the muzzle blast's share of probe
    blast_peak: float = 0.0             # Pa
    _ride: dict = field(default_factory=dict)

    def hold(self, scale: float, drive: float) -> float:
        """The most the muzzle blast may be turned up by, recorded at this scale and drive (see BLAST_OVERLOAD)."""
        return 10 ** (BLAST_OVERLOAD / 20) / max(self.blast_peak * scale * drive, 1e-30)

    def ride(self, scale: float, drive: float) -> float:
        """The gain that brings this shot, recorded at this scale and drive, towards TARGET_LOUDNESS. It goes in ahead of
        the recorder, so a sharp crack gains body as it's turned up instead of clipping."""
        key = (round(math.log10(max(scale, 1e-30)), 4), round(drive, 4))
        if key not in self._ride:
            if len(self._ride) > 20:
                self._ride.clear()
            self._ride[key] = self._find_ride(scale * drive, math.tanh(drive), self.hold(scale, drive))
        return self._ride[key]

    def _find_ride(self, drive: float, norm: float, hold: float) -> float:
        x = self.probe
        if x is None or not len(x) or not np.abs(x).max() > 0:
            return 1.0
        rest = x - self.blast
        size = fft_size(len(x) + int(LOUDNESS_TIME * self.fs))
        f = np.fft.rfftfreq(size, 1 / self.fs)
        # Roughly how loud it's heard: little below 60 Hz, and a little more above 1.5 kHz.
        weight = ((f / 60) ** 2 / (1 + (f / 60) ** 2) * (1 + 0.58 * (f / 1500) ** 2 / (1 + (f / 1500) ** 2)))[:, None]
        span = int(LOUDNESS_TIME * self.fs)

        def loudness(db: float) -> float:
            gain = 10 ** (db / 20)
            y = rest * gain + self.blast * min(gain, hold)
            y = np.tanh(y * drive) / norm
            y = np.fft.irfft(np.fft.rfft(y, size, axis=0) * weight, size, axis=0)
            power = np.concatenate(((0.0,), np.cumsum((y * y).sum(axis=1))))
            return 10 * math.log10(float((power[span:] - power[:-span]).max()) / span + 1e-20)

        wanted = TARGET_LOUDNESS + LOUDNESS_KEPT * (loudness(0.0) - TARGET_LOUDNESS)
        lo, hi = -40.0, 70.0
        if self.blast_peak > 0:
            hi = max(0.0, 20 * math.log10(hold))    # with the blast held back, only the rest would go on getting louder
            if loudness(hi) <= wanted:
                return 10 ** (hi / 20)
        for _ in range(9):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if loudness(mid) < wanted else (lo, mid)
        return 10 ** ((lo + hi) / 40)


@dataclass
class Track:
    """Every shot of a burst, already laid out in time."""
    time: float
    buffers: dict


@dataclass
class Shot:
    fs: float
    start: float
    peak: float
    stats: dict
    stems: list
    acoustic: list
    actions: list
    drives: list
    mix_time: float
    crack_source: dict | None
    bases: dict = field(default_factory=dict)     # environment: unfiltered buffers, kept for a change of protection
    mixes: dict = field(default_factory=dict)     # (environment, protection): Mix
    tracks: dict = field(default_factory=dict)    # (environment, protection, times): Track


def make_shot(data: dict) -> Shot:
    left, right = np.asarray(data["left"]), np.asarray(data["right"])
    stems = []
    for st in data.get("stems") or [{"name": "shot", "kind": "blast", "time": data["start_time"], "left": left, "right": right, "reference": data["reference"],
                                     "references": data.get("references")}]:
        one = st.get("reference")
        refs = None
        if one is not None:
            many = st.get("references") or {}
            refs = {side: np.asarray(many.get(side) if many.get(side) is not None else one, dtype=np.float32) for side in SIDES}
        stems.append(Stem(st["name"], st["kind"], st["time"], st["left"], st["right"], refs))
    stats = data.get("stats") or {}
    peak = 0.0
    if len(left):
        peak = float(max(np.abs(left).max(), np.abs(right).max()))
    # A muzzle device is normalised against the same gun without it, so the suppression stays audible instead of being
    # turned back up to full scale.
    peak = max(peak, stats.get("bare_peak") or 0.0)
    # A rotary gun's drive is one sound for the whole burst; the action's clacks come with every shot.
    acoustic = [s for s in stems if s.kind not in ("action", "drive")]
    return Shot(data["sample_rate"], data["start_time"], peak, stats, stems, acoustic, [s for s in stems if s.kind == "action"],
                [s for s in stems if s.kind == "drive"], min((s.time for s in acoustic), default=data["start_time"]), data.get("crack_source"))


def geometry(shot: Shot) -> dict:
    st = shot.stats
    return {"listener": st.get("listener") or (0, 0, 0), "facing": st.get("facing") or 0, "c": st.get("sound_speed") or 343.0}


def render_base(shot: Shot, name: str, irs: dict, rng: np.random.Generator) -> dict:
    """The acoustic mix before protection: each part on its own, all from the same instant."""
    fs = shot.fs
    env = ENVIRONMENTS[name]
    echo = render_crack_echoes(env, geometry(shot), shot.crack_source, fs, rng)
    t0 = shot.mix_time
    end = 0.0
    for st in shot.acoustic:
        end = max(end, st.time - t0 + len(st.left) / fs)
        if st.refs:
            for side in SIDES:
                if irs.get(side) is not None:
                    end = max(end, st.time - t0 + (len(st.refs[side]) + len(irs[side])) / fs)
    cracks = [st for st in shot.acoustic if part_of(st) == "crack" and len(st.left)]
    swept_time = SWEPT["start"] + SWEPT["rt60"] * DECAY_DB / 60
    for st in cracks:
        end = max(end, st.time - t0 + len(st.left) / fs + swept_time)
    if echo:
        end = max(end, echo[0] - t0 + len(echo[1]) / fs)
    length = math.ceil((end + 0.05) * fs)

    parts: dict[str, np.ndarray] = {}

    def part(key: str) -> np.ndarray:
        if key not in parts:
            parts[key] = np.zeros((length, 2), dtype=np.float32)
        return parts[key]

    for st in shot.acoustic:
        offset = max(0, round((st.time - t0) * fs))
        _add_at(part(part_of(st)), stereo(st.left, st.right), offset)
        if not st.refs:
            continue
        for side in SIDES:
            if irs.get(side) is not None:
                _add_at(part("echoes"), convolve(st.refs[side], irs[side]), offset)
    if cracks:
        count = math.ceil(swept_time * fs)
        swept = np.stack([decaying_tail(count, SWEPT, fs, np.random.default_rng(10 + ch)) for ch in range(2)], axis=1)
        swept = one_pole(swept, math.exp(-2 * math.pi * SWEPT["soft"] / fs)).astype(np.float32)
        for st in cracks:
            nearer = max(st.left, st.right, key=lambda x: float(np.abs(x).max()))
            _add_at(part("crackEchoes"), convolve(nearer, swept), max(0, round((st.time - t0) * fs)))
    if echo:
        _add_at(part("crackEchoes"), echo[1], max(0, round((echo[0] - t0) * fs)))
    return parts


def render_track(shot: Shot, mix: Mix, times: tuple) -> Track:
    """A burst laid out in time, one buffer per part: one shot's sound convolved with the train of ignitions."""
    fs = shot.fs
    base = min([mix.time, *[st.time for st in shot.actions]])
    singles: dict[str, np.ndarray] = {}
    for part, buffer in mix.buffers.items():
        offset = round((mix.time - base) * fs)
        singles[part] = np.concatenate((np.zeros((offset, 2), dtype=np.float32), buffer)) if offset else buffer
    for st in shot.actions:
        data = mix.stems[id(st)]
        offset = round((st.time - base) * fs)
        need = offset + len(data)
        have = singles.get("action")
        if have is None:
            have = np.zeros((need, 2), dtype=np.float32)
        elif len(have) < need:
            have = np.concatenate((have, np.zeros((need - len(have), 2), dtype=np.float32)))
        _add_at(have, data, offset)
        singles["action"] = have
    first = times[0]
    train = np.zeros(round((times[-1] - first) * fs) + 1, dtype=np.float32)
    for t in times:
        train[round((t - first) * fs)] += 1.0
    out = {}
    cache: dict[int, np.ndarray] = {}
    for part, single in singles.items():
        n = len(train) + len(single) - 1
        size = fft_size(n)
        if size not in cache:
            cache[size] = np.fft.rfft(train, size)
        data = np.fft.irfft(cache[size][:, None] * np.fft.rfft(single, size, axis=0), size, axis=0)[:n]
        out[part] = data.astype(np.float32)
    return Track(base, out)


# ---- the mixer ----

class Voice:
    __slots__ = ("data", "pos", "step", "target", "part", "start", "stopped", "faded", "gain", "rise", "risen", "done")

    def __init__(self, data: np.ndarray, part: str | None, start: int, pos: float = 0.0, step: float = 1.0, gain: float = 1.0):
        self.data = data
        self.part = part        # None bypasses the faders and the level stage: the sounds of the hit
        self.start = start      # the mixer's frame it starts on
        self.pos = pos          # the sample of `data` it is at
        self.step = step        # samples of `data` per frame
        self.target = step
        self.gain = gain
        self.stopped = False    # falls silent if it has started, and never starts if it hasn't
        self.faded = 0          # frames of that fade so far
        self.rise = 0           # frames it takes to come up, if it starts part-way through
        self.risen = 0
        self.done = False


class Limiter:
    """Instant attack, exponential release. A real shot is far louder than any speaker."""

    def __init__(self, fs: float, threshold_db: float = -2.0, ratio: float = 20.0, release: float = 0.15, hop: int = 32):
        self.threshold = 10 ** (threshold_db / 20)
        self.power = 1 - 1 / ratio
        self.hop = hop
        self.release = math.exp(-hop / (fs * release))
        self.gain = 1.0

    def process(self, x: np.ndarray) -> np.ndarray:
        peak = np.abs(x).max(axis=1)
        if self.gain >= 0.9999 and peak.max() <= self.threshold:
            self.gain = 1.0
            return x
        n = len(x)
        edges = np.arange(0, n, self.hop)
        hops = np.maximum.reduceat(peak, edges)
        wanted = np.where(hops > self.threshold, (self.threshold / np.maximum(hops, 1e-9)) ** self.power, 1.0)
        g = self.gain
        gains = np.empty(len(hops) + 1)
        gains[0] = g
        release = self.release
        for i, target in enumerate(wanted.tolist()):
            g = target if target < g else target + (g - target) * release
            gains[i + 1] = g
        self.gain = g
        per_frame = np.interp(np.arange(n), np.append(edges, n), gains)
        return x * per_frame[:, None].astype(np.float32)


class Mixer:
    """Runs on the sound card's thread. Others only append to the inbox and set plain attributes."""

    def __init__(self, fs: float):
        self.fs = fs
        self.frame = 0
        self.inbox: deque[Voice] = deque()
        self.voices: list[Voice] = []
        self.gains: dict[str, float] = {}
        self._shown: dict[str, float] = {}
        self.scale = 1.0        # the gain of voices of the shot from here on: the last shot's keep theirs while they ring out
        self.recorded = False
        self.drive = 1.0
        self.norm = 1.0
        self.makeup = 1.0
        self.volume = 0.8
        self.direct_gain = 1.0
        self.limiter = Limiter(fs)
        self.direct_limiter = Limiter(fs, -6.0, 8.0)
        self._prev = np.zeros(2, dtype=np.float32)
        self._frac = (0.25, 0.5, 0.75, 1.0)
        self.last_active = time.monotonic()

    @property
    def active(self) -> int:
        return len(self.voices) + len(self.inbox)

    def set_drive(self, db: float) -> None:
        self.drive = 10 ** (db / 20)
        self.norm = math.tanh(self.drive)

    def _level(self, x: np.ndarray) -> np.ndarray:
        """Straight through, or tanh saturation like an overloaded microphone preamp: the peak flattens, everything
        after it comes up. Done at four times the rate, as saturating at the sample rate would alias."""
        if self.recorded:
            before = np.vstack((self._prev[None], x[:-1]))
            self._prev = x[-1].copy()
            rise = x - before
            # One phase at a time, to stay under the size at which NumPy lets go of Python's lock (see CHUNK).
            x = sum(np.tanh(self.drive * np.clip(before + rise * f, -1.0, 1.0)) for f in self._frac) * (0.25 * self.makeup / self.norm)
        return x * self.volume

    def _render_voice(self, v: Voice, out: np.ndarray, offset: int, n: int) -> None:
        data = v.data
        size = len(data)
        if v.step == 1.0 and v.target == 1.0 and v.pos == int(v.pos):
            i = int(v.pos)
            m = min(n, size - i)
            if m > 0:
                out[offset: offset + m] += data[i: i + m] if v.gain == 1.0 else data[i: i + m] * v.gain
            v.pos = i + n
        else:
            end = v.step + (v.target - v.step) * (1 - math.exp(-n / self.fs / 0.02))
            if abs(end - v.target) < 1e-4:
                end = v.target
            steps = np.linspace(v.step, end, n, endpoint=False)
            at = v.pos + np.concatenate(((0.0,), np.cumsum(steps[:-1])))
            v.pos = float(at[-1] + steps[-1])
            v.step = end
            m = int(np.searchsorted(at, size - 1))
            if m > 0:
                i = at[:m].astype(np.int32)
                f = (at[:m] - i)[:, None].astype(np.float32)
                out[offset: offset + m] += (data[i] * (1 - f) + data[i + 1] * f) * v.gain
        if v.pos >= size - 1:
            v.done = True

    def _fade_voice(self, v: Voice, out: np.ndarray, offset: int, n: int) -> None:
        """A stopped voice, falling silent. Once it's that far down it's over."""
        block = np.zeros((n, 2), dtype=np.float32)
        self._render_voice(v, block, 0, n)
        length = FADE_OUT * self.fs
        out[offset:] += block * np.exp(-DECAY_E * (v.faded + np.arange(n)) / length).astype(np.float32)[:, None]
        v.faded += n
        if v.faded >= length:
            v.done = True

    def _rise_voice(self, v: Voice, out: np.ndarray, offset: int, n: int) -> None:
        """A voice started part-way through its sound, coming up."""
        block = np.zeros((n, 2), dtype=np.float32)
        self._render_voice(v, block, 0, n)
        out[offset:] += block * np.minimum(1.0, (v.risen + np.arange(n)) / v.rise).astype(np.float32)[:, None]
        v.risen += n
        if v.risen >= v.rise:
            v.rise = 0

    def fill(self, out: np.ndarray) -> None:
        """process(), in pieces small enough to keep Python's lock throughout: for the sound card's thread."""
        for i in range(0, len(out), CHUNK):
            piece = out[i: i + CHUNK]
            piece[:] = self.process(len(piece))

    def process(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 2), dtype=np.float32)
        inbox = self.inbox
        while inbox:
            self.voices.append(inbox.popleft())
        if len(self.voices) > MAX_VOICES:
            for v in self.voices[: len(self.voices) - MAX_VOICES]:
                v.stopped = True
        frame = self.frame
        self.frame = frame + frames
        if not self.voices:
            self.limiter.gain = self.direct_limiter.gain = 1.0
            self._prev[:] = 0
            return out
        self.last_active = time.monotonic()
        buses: dict = {}
        for v in self.voices:
            offset = v.start - frame
            if offset >= frames:
                continue
            offset = max(0, offset)
            bus = buses.get(v.part)
            if bus is None:
                bus = buses[v.part] = np.zeros((frames, 2), dtype=np.float32)
            if v.stopped:
                self._fade_voice(v, bus, offset, frames - offset)
            elif v.rise:
                self._rise_voice(v, bus, offset, frames - offset)
            else:
                self._render_voice(v, bus, offset, frames - offset)
        end = frame + frames
        self.voices = [v for v in self.voices if not v.done and not (v.stopped and v.start >= end)]
        direct = buses.pop(None, None)
        if buses:
            mix = out.copy()
            for part, bus in buses.items():
                g1 = self.gains.get(part, 1.0)
                g0 = self._shown.get(part, g1)
                most = frames / BLOCK       # a fader takes at least a block to go from nothing to full, however short the pieces
                g1 = min(max(g1, g0 - most), g0 + most)
                self._shown[part] = g1
                if g0 != g1:
                    mix += bus * np.linspace(g0, g1, frames, dtype=np.float32)[:, None]
                elif g1 != 0.0:
                    mix += bus * g1
            out = self.limiter.process(self._level(mix))
        if direct is not None:
            out = out + self.direct_limiter.process(direct * self.direct_gain)
        return np.clip(out, -1.0, 1.0)


# ---- the player ----

def wasapi_settings(sd):
    """The low-latency Windows host, converting our rate to the card's if they differ. None if this isn't Windows."""
    try:
        for api in sd.query_hostapis():
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                return api["default_output_device"], sd.WasapiSettings(auto_convert=True)
    except Exception:
        pass
    return None


class ShotPlayer:
    def __init__(self, seed: int | None = None):
        self.mixer = Mixer(STREAM_RATE)
        self.shot: Shot | None = None
        self.environment = "open"
        self.protection = "none"
        self.stretch = True          # slow the sound down with the clock (else it plays at real speed)
        self.part_levels = {k: 1.0 for k in SOUND_PARTS}
        self.level = {"level": "recorded", "full_scale_db": 150.0, "volume": 0.8, "drive": 36.0}
        self.sync: dict | None = None
        self.error: str | None = None
        self._stream = None
        self._lock = threading.Lock()
        self._rendering: set = set()
        self._ir_cache: dict = {}
        self._rng = np.random.default_rng(seed)
        self._pending_play: dict | None = None
        self._voices: list[Voice] = []

    # ---- settings ----

    def set_part_level(self, part: str, gain: float) -> None:
        """Turn one part of the shot up or down: takes effect at once, even mid-shot."""
        self.part_levels[part] = gain
        self.mixer.gains[part] = gain

    def set_environment(self, name: str) -> None:
        self.environment = name
        self.prepare()

    def set_protection(self, name: str) -> None:
        self.protection = name
        self._apply_level()
        self.prepare()

    @property
    def parts(self) -> list[str]:
        """The parts the current shot has, in mix order."""
        s = self.shot
        if s is None:
            return []
        have = {part_of(st) for st in s.acoustic}
        if s.actions:
            have.add("action")
        if s.drives:
            have.add("drive")
        if s.acoustic:
            have.add("echoes")
            if "crack" in have or s.crack_source and ENVIRONMENTS[self.environment].get("surfaces"):
                have.add("crackEchoes")
        return [k for k in SOUND_PARTS if k in have]

    def set_level(self, level: str = "recorded", full_scale_db: float = 150.0, volume: float = 0.8, drive: float = 36.0) -> None:
        """normalized: loudest ear at -1 dBFS (before protection; with a muzzle device, the loudest ear without it).
        calibrated: 0 dBFS = full_scale_db dB SPL, so distances and guns compare.
        recorded: full scale is what the gun makes at 1 m (or here, if louder) wherever the listener is, then driven `drive` dB into a saturating recorder, the way recordings and films of shots
        sound: the peak flattens, the body and echoes come up. Hearing protection turns the input down, so it saturates less.
            A quiet shot is brought up and a loud one down (see TARGET_LOUDNESS).
        """
        self.level = {"level": level, "full_scale_db": full_scale_db, "volume": volume, "drive": drive}
        self._apply_level()

    def _apply_level(self, mixer: Mixer | None = None) -> None:
        mixer = mixer or self.mixer
        if self.shot is None:
            return
        o = self.level
        prot = PROTECTION[self.protection]
        norm = 1 / self.shot.peak if self.shot.peak > 0 else 1.0
        level = o["level"]
        if level == "calibrated":
            scale = 1 / (P_REF * 10 ** (o["full_scale_db"] / 20)) * 10 ** (prot["gain"] / 20)
        elif level == "recorded":
            # The recorder is set for someone standing by the gun and stays there. Set afresh for every listener it would
            # be turned up as they walk away, and the echoes with it, until a distant shot was the loudest of all.
            near = max(self.shot.peak, self.shot.stats.get("near_peak") or 0.0) or 1.0
            scale = 10 ** (prot["gain"] / 20) / near
        else:
            scale = norm * 10 ** (-1 / 20)
        mixer.set_drive(round(o["drive"]))
        mixer.scale = scale
        mixer.recorded = level == "recorded"
        mixer.makeup = 10 ** (-1 / 20)
        mixer.volume = o["volume"]
        mixer.gains.update(self.part_levels)

    def _gain(self, mixer: Mixer, shot: Shot, mix: Mix, part: str = "echoes") -> float:
        """What this part of a shot is turned up by: the level's own scale, adjusted to what this shot is like here."""
        level = self.level["level"]
        if level == "recorded":
            open_ears = mixer.scale / 10 ** (PROTECTION[self.protection]["gain"] / 20)   # protection has to stay quieter
            gain = mix.ride(open_ears, mixer.drive)
            if part in BLAST_PARTS:
                gain = min(gain, mix.hold(mixer.scale, mixer.drive))    # behind protection it's pushed less to begin with
            return mixer.scale * gain
        if level == "normalized" and mix.peak > shot.peak > 0:
            return mixer.scale * shot.peak / mix.peak       # far off or indoors, the echoes are the loudest of it
        return mixer.scale

    # ---- preparing a shot ----

    def load(self, data: dict, times: list | None = None) -> None:
        """A shot from the synthesize API. Its mix starts rendering right away."""
        self._move_on()
        self.shot = make_shot(data)
        self._apply_level()
        self.prepare(times)

    def _times_key(self, times) -> tuple | None:
        if times is None or len(times) < BURST_TRACK:
            return None
        return tuple(round(float(t), 7) for t in times)

    def _irs(self, shot: Shot, name: str) -> dict:
        env = ENVIRONMENTS[name]
        geom = geometry(shot)
        key = (name, tuple(round(float(v), 2) for v in geom["listener"]), geom["facing"], round(geom["c"], 1), shot.fs)
        irs = self._ir_cache.get(key)
        if irs is None:
            if len(self._ir_cache) > 4:
                self._ir_cache.clear()
            irs = self._ir_cache[key] = build_irs(env, geom, shot.fs, self._rng)
        return irs

    def _render(self, shot: Shot, name: str, prot: str, times: tuple | None) -> None:
        key = (id(shot), name, prot, times)
        try:
            with self._lock:
                self._render_locked(shot, name, prot, times)
        except Exception as e:      # a sound that can't be mixed must not take anything else down with it
            self.error = str(e)
        finally:
            self._rendering.discard(key)

    def _render_locked(self, shot: Shot, name: str, prot: str, times: tuple | None) -> None:
        fs = shot.fs
        mix = shot.mixes.get((name, prot))
        if mix is None:
            base = shot.bases.get(name)
            if base is None:
                base = render_base(shot, name, self._irs(shot, name), self._rng)
                if len(shot.bases) >= 2:     # these are large: keep the last pair of surroundings
                    shot.bases.pop(next(iter(shot.bases)))
                shot.bases[name] = base
            buffers = {part: protect(buffer, prot, fs) for part, buffer in base.items()}
            stems = {id(st): protect(stereo(st.left, st.right), prot, fs) for st in (*shot.actions, *shot.drives)}
            duration = max((len(b) / fs for b in buffers.values()), default=0.0)
            if len(shot.mixes) >= 3:
                shot.mixes.pop(next(iter(shot.mixes)))
            whole = sum(base.values()) if base else np.zeros((0, 2), dtype=np.float32)
            blast = sum((base[p] for p in BLAST_PARTS if p in base), np.zeros_like(whole))
            mix = shot.mixes[(name, prot)] = Mix(shot.mix_time, buffers, stems, duration, fs, whole[: int(LOUDNESS_SPAN * fs)].copy(),
                                                 float(np.abs(whole).max()) if len(whole) else 0.0,
                                                 blast[: int(LOUDNESS_SPAN * fs)].copy(), float(np.abs(blast).max()) if len(blast) else 0.0)
            if shot is self.shot:
                self._gain(self.mixer, shot, mix)       # worked out here, off the window's thread
        if times is not None and (name, prot, times) not in shot.tracks:
            if len(shot.tracks) >= 2:
                shot.tracks.pop(next(iter(shot.tracks)))
            shot.tracks[(name, prot, times)] = render_track(shot, mix, times)

    def prepare(self, times=None) -> None:
        """Start rendering the current shot for the current settings. Returns at once."""
        s = self.shot
        if s is None:
            return
        name, prot = self.environment, self.protection
        tk = self._times_key(times)
        if (name, prot) in s.mixes and (tk is None or (name, prot, tk) in s.tracks):
            return
        key = (id(s), name, prot, tk)
        if key in self._rendering:
            return
        self._rendering.add(key)
        threading.Thread(target=self._render, args=(s, name, prot, tk), daemon=True, name="sound mix").start()

    def is_ready(self, times=None) -> bool:
        """Has the current shot been rendered for the current settings?"""
        s = self.shot
        if s is None or (self.environment, self.protection) not in s.mixes:
            return False
        tk = self._times_key(times)
        return tk is None or (self.environment, self.protection, tk) in s.tracks

    @property
    def mix_ready(self) -> bool:
        return self.is_ready()

    @property
    def rendering(self) -> bool:
        return bool(self._rendering)

    # ---- the sound card ----

    def _open(self) -> bool:
        if self._stream is not None:
            if self._stream.active:
                return True
            self.close()        # its device went away: start again on whatever is there now
        try:
            import sounddevice as sd
        except Exception as e:
            self.error = f"No sound: {e}"
            return False

        def callback(out, frames, _time, _status):
            try:
                self.mixer.fill(out)
            except Exception as e:
                self.error = f"No sound: {e}"
                out.fill(0)

        common = {"samplerate": STREAM_RATE, "channels": 2, "dtype": "float32", "blocksize": BLOCK, "callback": callback}
        attempts = []
        wasapi = wasapi_settings(sd)
        if wasapi:
            attempts.append({"device": wasapi[0], "extra_settings": wasapi[1], "latency": LATENCY})
        attempts.append({"latency": LATENCY})
        attempts.append({"latency": "high"})
        for extra in attempts:
            try:
                stream = sd.OutputStream(**common, **extra)
                stream.start()
                self._stream = stream
                self.error = None
                return True
            except Exception as e:
                self.error = f"No sound: {e}"
        return False

    def tick(self) -> None:
        """Each frame: start what was waiting for its mix, and let go of the sound card once things go quiet."""
        if self._pending_play is not None and self.is_ready(self._pending_play.get("times")):
            options, self._pending_play = self._pending_play, None
            self.play(**options)
        if self._voices:
            self._voices = [v for v in self._voices if not v.done and not v.stopped]
        if self._stream is not None and not self.mixer.active and time.monotonic() - self.mixer.last_active > IDLE_CLOSE:
            self.close()

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def stop(self) -> None:
        """Silence, on request: everything sounding, the hits too, falls away over FADE_OUT."""
        self.stop_sync()
        self._pending_play = None
        for v in (*self._voices, *list(self.mixer.inbox), *self.mixer.voices):
            v.stopped = True
        self._voices.clear()

    def _release(self, voices: list) -> None:
        """What has started plays out; what hasn't been heard yet never will be."""
        frame = self.mixer.frame
        for v in voices:
            if v.start > frame:
                v.stopped = True

    def _move_on(self) -> None:
        """Something else is about to play, and what's sounding rings out under it."""
        self.stop_sync()
        self._pending_play = None
        self._release(self._voices)

    # ---- following the range's clock ----

    def start_sync(self, shot_times=None, **level) -> None:
        """Start following a shot on the range. shot_times: ignition of each shot of a burst (s, simulation clock). The
        events then play as sync_to moves the clock."""
        self.stop_sync()
        s = self.shot
        if s is None or not self._open():
            return
        if level:
            self.set_level(**level)
        self._apply_level()
        times = list(shot_times) if shot_times is not None and len(shot_times) else [0.0]
        tk = self._times_key(times)
        self.prepare(times)
        events = []
        for t0 in times:
            shift = t0 - times[0]
            events.append({"at": shift + s.mix_time, "mix": True})
            for stem in s.actions:
                events.append({"at": shift + stem.time, "stem": stem})
        for stem in s.drives:
            events.append({"at": stem.time, "stem": stem})    # once, from before the first shot
        events.sort(key=lambda e: e["at"])
        self.sync = {"shot": s, "environment": self.environment, "protection": self.protection, "events": events, "next": 0, "voices": [], "rate": 1.0,
                     "track": tk, "track_started": False, "t": 0.0, "frame": None}

    def stop_sync(self) -> None:
        """Stop following the clock. Its sounds keep the speed they had."""
        sync = self.sync
        if sync is None:
            return
        self._release(sync["voices"])
        self.sync = None

    def _sync_frame(self, sync: dict, t_sim: float, rate: float) -> float:
        """The mixer's frame at which the clock's t_sim is heard.

        It moves by exactly what the clock did, not by the mixer's own frame count: that goes up a block at a time, which
        would throw each shot of a burst off by up to 20 ms. Only if the two come apart (the animation was held, or the
        window stalled) is it set again.
        """
        m = self.mixer
        now = m.frame + BLOCK       # the block being mixed may be half done
        frame = sync["frame"]
        if frame is not None:
            frame += (t_sim - sync["t"]) / rate * m.fs
            if not -3 * BLOCK <= frame - now <= SYNC_SLACK * m.fs + 3 * BLOCK:
                frame = now
        else:
            # The clock's first step has already passed the trigger and the muzzle blast. Trail it by that much, or the bang
            # itself, the first few milliseconds of the sound, would be left out.
            behind = (t_sim - sync["events"][0]["at"]) / rate if sync["events"] else 0.0
            frame = now + min(max(behind, 0.0), SYNC_SLACK) * m.fs
        sync["t"], sync["frame"] = t_sim, frame
        return frame

    def sync_to(self, t_sim: float, rate: float) -> None:
        """The range's clock: t_sim (s since ignition) moving at `rate` simulated s per real s."""
        sync = self.sync
        if sync is None or rate <= 0:
            return
        s = sync["shot"]
        fs = s.fs
        m = self.mixer
        play = min(1.0, max(rate, MIN_RATE)) if self.stretch else 1.0
        sync["voices"] = [v for v in sync["voices"] if not v.done]
        if play != sync["rate"]:
            # Sounds already playing slow down or speed up with the clock.
            for v in sync["voices"]:
                v.target = play * fs / m.fs
            sync["rate"] = play
        frame = self._sync_frame(sync, t_sim, rate)
        horizon = t_sim + LOOKAHEAD * rate
        events = sync["events"]
        key = (sync["environment"], sync["protection"])
        voices: list[Voice] = []
        while sync["next"] < len(events) and events[sync["next"]]["at"] <= horizon:
            ev = events[sync["next"]]
            mix = s.mixes.get(key)
            if mix is None:
                break      # still rendering: it starts late, part-way through
            stem = ev.get("stem")
            at = ev["at"]
            if sync["track"] is not None and play == 1.0 and rate >= 0.999 and (stem is None or stem in s.actions):
                # The whole burst as one track at full speed. The clacks of the action are in it too.
                track = s.tracks.get((*key, sync["track"]))
                if track is None:
                    break
                sync["next"] += 1
                if sync["track_started"]:
                    continue
                sync["track_started"] = True
                at = track.time
                sources = list(track.buffers.items())
            else:
                sync["next"] += 1
                sources = list(mix.buffers.items()) if stem is None else [(part_of(stem), mix.stems[id(stem)])]
            start = round(frame + (at - t_sim) / rate * m.fs)
            late = 0.0
            if start < m.frame + BLOCK:
                start = m.frame + BLOCK
                # A little late, it's heard whole. Much later (its mix wasn't ready), it picks up where the clock is.
                late = t_sim - at if t_sim - at > LATE_START else 0.0
            for part, buffer in sources:
                if late * fs >= len(buffer):
                    continue
                v = Voice(buffer, part, start, late * fs, play * fs / m.fs, self._gain(m, s, mix, part))
                v.rise = round(RISE * m.fs) if late else 0
                voices.append(v)
        m.inbox.extend(voices)      # all at once, so the parts of a shot start on the same frame
        self._voices += voices
        sync["voices"] += voices

    # ---- plain playback ----

    def _schedule(self, mixer: Mixer, shot: Shot, mix: Mix, times, shots: int, rpm: float, delay: float) -> list[Voice]:
        """Queues a whole shot or burst on a mixer, now."""
        fs = shot.fs
        step = fs / mixer.fs
        voices = []
        start = mixer.frame + round(delay * mixer.fs)

        def add(data, part, at):
            voices.append(Voice(data, part, start + round(at * mixer.fs), 0.0, step, self._gain(mixer, shot, mix, part)))

        # A burst from the action simulation plays at its shot times; otherwise evenly at rpm.
        if times is not None and len(times):
            starts = [float(t) - float(times[0]) for t in times]
        else:
            period = 60 / max(rpm, 1)
            starts = [i * period for i in range(max(1, min(shots, 100)))]
        track = shot.tracks.get((self.environment, self.protection, self._times_key(starts)))
        if track is not None:
            for part, buffer in track.buffers.items():
                add(buffer, part, track.time - shot.start)
        else:
            for at in starts:
                for part, buffer in mix.buffers.items():
                    add(buffer, part, at + mix.time - shot.start)
                for st in shot.actions:
                    add(mix.stems[id(st)], part_of(st), at + st.time - shot.start)
        for st in shot.drives:
            add(mix.stems[id(st)], "drive", st.time - shot.start)
        mixer.inbox.extend(voices)
        return voices

    def play(self, shots: int = 1, rpm: float = 600, times=None, **level) -> None:
        """Play the current shot on its own. If its mix isn't ready, it starts as soon as it is."""
        s = self.shot
        if s is None:
            return
        self._move_on()
        if level:
            self.set_level(**level)
        if not self._open():
            return
        if times is not None and len(times) and float(times[0]) != 0.0:
            times = [float(t) - float(times[0]) for t in times]
        if not self.is_ready(times):
            self.prepare(times)
            self._pending_play = {"shots": shots, "rpm": rpm, "times": times}
            return
        self._apply_level()
        self._voices += self._schedule(self.mixer, s, s.mixes[(self.environment, self.protection)], times, shots, rpm, 0.03)

    @property
    def playing(self) -> bool:
        return bool(self.mixer.active) and any(not v.done and not v.stopped for v in self._voices)

    # ---- the sounds of the hit, and saving ----

    def play_direct(self, mono: np.ndarray, delay: float = 0.0, gain: float = 1.0) -> None:
        """A sound of its own at the stream's rate, past the shot's faders and level."""
        if self._open():
            data = np.stack((mono, mono), axis=1).astype(np.float32)
            m = self.mixer
            m.inbox.append(Voice(data, None, m.frame + round(max(0.0, delay) * m.fs), gain=gain))

    def render_offline(self, shots: int = 1, rpm: float = 600, times=None, limit: float = 120.0) -> np.ndarray:
        """What play() would send to the speakers, as an array of (n, 2). Blocks; call it off the UI thread."""
        s = self.shot
        if s is None:
            return np.zeros((0, 2), dtype=np.float32)
        if times is not None and len(times) and float(times[0]) != 0.0:
            times = [float(t) - float(times[0]) for t in times]
        with self._lock:
            self._render_locked(s, self.environment, self.protection, self._times_key(times))
        mixer = Mixer(s.fs)
        self._apply_level(mixer)
        self._schedule(mixer, s, s.mixes[(self.environment, self.protection)], times, shots, rpm, 0.0)
        out = []
        total = 0
        while mixer.active and total < limit * s.fs:
            out.append(mixer.process(4096))
            total += 4096
        return np.concatenate(out) if out else np.zeros((0, 2), dtype=np.float32)

    def save_wav(self, path: str, **options) -> float:
        """Saves what play() would play as 16-bit stereo. Returns its length in s."""
        data = self.render_offline(**options)
        fs = int(self.shot.fs)
        pcm = (np.clip(data, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(path, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(fs)
            w.writeframes(pcm.tobytes())
        return len(data) / fs
