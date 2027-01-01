"""The firing range: the rifle in 3D, and an animated shot driven by the
ballistics result.

Timeline of a shot (display seconds unless noted):
  1. The firing pin falls (0.15 s).
  2. Ignition. From here the clock is the simulation's, slowed down so the
     ~1 ms in the bore takes a few seconds: the projectile follows the
     solver's travel-vs-time curve and the gas behind it glows as hot as the
     fluid model says it is. In real-time mode the clock runs at real speed
     throughout. The sound follows this clock (see onClock).
  3. Muzzle exit: flash and smoke, as the 2D plume solution (gun_sim/plume.py)
     has them: the gas glows where it is hot and carries the smoke. A couple
     of milliseconds later the clock ramps up to real time, so the smoke
     drifts and thins at its real pace. A supersonic projectile trails its
     Mach cones (bow and tail shocks) out from the muzzle as it flies.
  4. The bolt cycles. A manual bolt turns up, draws back extracting the
     case, which is flung out of the port, then pushes a new round from the
     magazine into the chamber and turns down again. An automatic action
     follows the action simulation instead, on the shot's clock: the bolt
     unlocks, flies back, ejects, strips the next round and slams home.

Ammunition. The range counts the rounds in the magazine (or belt) from shot
to shot, replays included: each shot is simulated with the rounds it has
left, and the magazine shows them, its stack rising as the spring lifts it
(as the simulation has it), its top round changing side each shot; a belt is
drawn across by the feed slide as the bolt group's cam swings the lever, and
sheds its empty links. The stripped round tips up the feed ramp at the feed
angle; a jam leaves it wedged there, and a bolt caught open by an empty
magazine stays back, until the bolt is worked or the magazine changed.

The whole belt is drawn, as a chain of links under gravity: those in the
feed tray go where the gun and the feed slide put them, the rest hang from
the tray's edge to the ground and lie along it, swinging as the gun recoils
and yanked along a link each shot. A new belt goes in by hand: the top cover
swings up, what is left of the old belt is pulled out and dropped, the new
belt's end is laid in across the tray, the cover shuts, and the bolt is
worked.

Handguns. A pistol's slide is its bolt group: it runs back over the hammer,
its recoil spring's coils bunching on the guide rod, while a short-recoil
barrel goes back with it until it unlocks (a Browning barrel's breech
dropping, a Beretta's locking block falling out of the slide); the trigger
moves as the shooter pulls it. A revolver's cylinder turns a chamber on as
its hammer is cocked (by the trigger, or a single action's thumb, before each
shot) and the fired cases stay in their chambers. Reloading swings the
cylinder out on its crane, the ejector star throws every case out and a
speedloader puts the rounds in; or, through a single action's loading gate,
it is turned a chamber at a time while the ejector rod punches each case out
and a round goes in. The gas out of the cylinder gap flashes and smokes
beside the frame.

Throughout, the whole rifle moves as the recoil simulation says: back into
the shoulder and pitching about it, muzzle up. Gas and smoke stay in the air
where they left the gun; only their source, the barrel tip or the breech,
moves with it, so a seeping trail joins the moving gun to the still cloud.

A burst from a self-loading action is one action simulation with several
shots: each fires when the simulation says, with its own projectile, flash,
smoke and ejected case, while the recoil and muzzle climb build up. A muzzle
device is in the plume solution, so its flash and smoke come out of it as
they were solved to (a brake's sideways, a suppressor's late and dim).
"""

from __future__ import annotations

import math
import random
from decimal import ROUND_HALF_UP, Context, Decimal
from functools import reduce

import numpy as np

from . import materials
from .autoloader import (begin_cycle, canned_cycle, end_cycle, loader_draw, loader_pitch, loader_pose,
                         loader_state, sync_state, turret_pitch)
from .cartridge import petal_direction
from .feed import feed_check
from .gun import build_rifle
from .jsobj import Obj, clamp, nz, smooth, wrap
from .mat4 import apply, chain, invert, look_at, perspective, rotation_x, rotation_y, rotation_z, translation
from .materials import (CORE_MATERIALS, ROUND_MATERIALS, TRACER_GLOW, part_material, projectile_material,
                        sabot_material, srgb_to_linear, tracer_glow)
from .meshops import item
from .rotary import (rotary_barrel, rotary_camera, rotary_draw, rotary_parts, rotary_phase, rotary_rows,
                     start_rotary, step_rotary)

MATERIALS = Obj(
    steel=materials.m([0.2, 0.2, 0.22], 1, 0.36, [0.27, 0.28, 0.3]),
    bolt=materials.m([0.74, 0.74, 0.76], 1, 0.22, [0.5, 0.5, 0.52]),
    black=materials.m([0.06, 0.06, 0.065], 0.6, 0.5, [0.2, 0.2, 0.2]),
    wood=materials.m([0.3, 0.13, 0.06], 0, 0.45, [0.55, 0.34, 0.18]),
    case=materials.m([0.86, 0.66, 0.34], 1, 0.32, [0.62, 0.45, 0.2]),
    spent=materials.m([0.7, 0.5, 0.26], 1, 0.48, [0.5, 0.36, 0.17]),
    ground=materials.m([0.3, 0.28, 0.23], 0, 0.92, [0.36, 0.33, 0.27]),
    primer=materials.m([0.78, 0.78, 0.76], 1, 0.38, [0.5, 0.5, 0.5]),
    projectile=materials.m([0.80, 0.47, 0.30], 1, 0.28, [0.55, 0.3, 0.18]),
    paint=materials.m([0.27, 0.3, 0.2], 0.1, 0.7, [0.35, 0.36, 0.3]),
    spentSteel=materials.m([0.25, 0.25, 0.23], 0.8, 0.6, [0.4, 0.4, 0.38]),
    **ROUND_MATERIALS,
)

DEFAULT_VIEW = Obj(yaw=-0.42, pitch=0.22, zoom=1)
PIN_FALL = 0.15          # s, trigger to ignition
RAMP_HOLD = 0.0012       # s of simulation after exit before the clock speeds up
SMOKE_LIFE = 6           # s, real time
CYCLE_DELAY = 0.35       # s after exit (real time) before the bolt is worked
CYCLE = Obj(lift=0.18, back=0.3, pause=0.12, forward=0.32, lower=0.16)
CYCLE_LENGTH = reduce(lambda a, b: a + b, [v for _, v in CYCLE.entries()], 0)
RELOAD = Obj(out=0.45, in_=0.55)   # s: the empty magazine drops out, a full one goes in
# s: a loader opening a breech that stayed shut (and pulling the case), taking a round from the rack and
# lining it up behind the breech, ramming it, and the block springing shut as its rim trips the extractors.
LOAD = Obj(open=0.5, fetch=1.1, ram=0.55, close=0.25)
RACK_RELOAD = 1.2        # s to restock the ready rack (or an autoloader)
# What an autoloader does with the spent case or stub (its events, which the sound plays too): thrown out of a
# hatch, kept by the stub catcher, or thrown out of the rear trapdoor.
AL_CASE = Obj(az="the stub is thrown out through the turret's hatch", mz="the stub catcher takes the stub",
              oscillating="the case bangs out through the rear trapdoor")
AL_HATCH = [-1400, 3600, 0]  # mm/s: a stub thrown up and back out of the turret's roof
AL_TRAP = 0.26           # s a case thrown out of the trapdoor takes to reach it (it is open for 0.32)
LOAD_GAP = 60            # mm between the round's tip and the breech as the loader lines it up
CHAIN_CYCLE = 1.4        # s to turn a chain gun's chain round once by hand
# Sabot petals, stripped off by the air at the muzzle: they fly out sideways at PETAL_SPREAD of the
# rod's speed, and both their speeds die away over PETAL_TAU, so they fall back behind the rod.
PETAL_SPREAD = 0.04
PETAL_TAU = 0.02         # s
PETAL_TURN = 30          # rad/s they tip outwards at, nose first
PETAL_LIFE = 0.25        # s after exit they are drawn for
BELT_RELOAD = Obj(open=0.4, lay=0.9, close=0.35)   # s: the cover swings up, a belt is laid in, it shuts
COVER_OPEN = 1.2         # rad the top cover swings up
HAND_IN = 90             # mm beyond the tray's edge the new belt's end starts from
BELT_STEP = 1 / 600      # s, longest step of the belt's chain
BELT_ITERATIONS = 8      # constraint passes per step
BELT_DRAG = 1.5          # 1/s, the air's damping of the swinging belt
BELT_BEND = 1.5          # links two apart stay this many pitches apart: a link only folds so far on the next
BELT_FRICTION = 0.6      # coefficient of friction of a link on the ground
BELT_DROPPED = 2.5       # s an old belt lies on the ground before it is cleared away
BELT_MARGIN = 6          # links lying still that are run beyond the last moving one, to take up a pull
G_MM = 9810              # mm/s^2


def _run_chain(c, h, steps, pitch, rest):
    """`steps` steps of h s of a chain (Verlet): free links fall and swing on, held ones move to where they are put
    this frame; then the links are kept a pitch apart, folded no tighter than a link allows, and on the ground.
    Returns the fastest free link's speed (mm/s) at the end.

    This runs many times a frame over a hundred links, so it is written over plain lists with the constraints
    inlined. Links lying still at the far end of the belt take no part until a pull reaches them: `c.awake` says how
    many are run, from the held end. Held links are always the first ones.
    """
    nodes = c.nodes
    total = len(nodes)
    n = min(nz(c.awake, total), total)
    run = nodes[:n]
    held = 0
    while held < n and run[held].pin:
        held += 1
    x = [a.p[0] for a in run]
    y = [a.p[1] for a in run]
    z = [a.p[2] for a in run]
    qx = [a.q[0] for a in run]
    qy = [a.q[1] for a in run]
    qz = [a.q[2] for a in run]
    held_from = [run[i].from_ for i in range(held)]
    held_to = [run[i].to for i in range(held)]

    sqrt = math.sqrt
    carry = (h / c.h if c.h else 1) * math.exp(-BELT_DRAG * h)
    damp = math.exp(-BELT_DRAG * h)
    fall = G_MM * h * h
    grip = BELT_FRICTION * fall
    bend = BELT_BEND * pitch
    bend2 = bend * bend
    free = range(held, n)
    links = range(held + 1, n)
    folds = range(max(held - 2, 0), n - 2)
    c.h = h
    for step in range(1, steps + 1):
        w = step / steps
        for i in range(held):
            a, b = held_from[i], held_to[i]
            qx[i], qy[i], qz[i] = x[i], y[i], z[i]
            x[i] = a[0] + (b[0] - a[0]) * w
            y[i] = a[1] + (b[1] - a[1]) * w
            z[i] = a[2] + (b[2] - a[2]) * w
        for i in free:
            v = x[i]
            x[i] = v + (v - qx[i]) * carry
            qx[i] = v
            v = y[i]
            y[i] = v + (v - qy[i]) * carry - fall
            qy[i] = v
            v = z[i]
            z[i] = v + (v - qz[i]) * carry
            qz[i] = v
        carry = damp
        for _ in range(BELT_ITERATIONS):
            # From the held end down, so a pull runs along the whole belt in one pass.
            if 0 < held < n:
                dx = x[held] - x[held - 1]
                dy = y[held] - y[held - 1]
                dz = z[held] - z[held - 1]
                dist = sqrt(dx * dx + dy * dy + dz * dz) or 1e-9
                g = (dist - pitch) / dist
                x[held] -= g * dx
                y[held] -= g * dy
                z[held] -= g * dz
            if held < n:
                ax, ay, az = x[held], y[held], z[held]
                for j in links:
                    bx, by, bz = x[j], y[j], z[j]
                    dx = bx - ax
                    dy = by - ay
                    dz = bz - az
                    dist = sqrt(dx * dx + dy * dy + dz * dz) or 1e-9
                    g = (dist - pitch) / dist * 0.5
                    i = j - 1
                    x[i] = ax + g * dx
                    y[i] = ay + g * dy
                    z[i] = az + g * dz
                    ax = bx - g * dx
                    ay = by - g * dy
                    az = bz - g * dz
                x[n - 1], y[n - 1], z[n - 1] = ax, ay, az
            for i in folds:
                j = i + 2
                dx = x[j] - x[i]
                dy = y[j] - y[i]
                dz = z[j] - z[i]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 >= bend2:
                    continue
                dist = sqrt(d2) or 1e-9
                g = (dist - bend) / dist
                if i >= held:
                    g *= 0.5
                    x[i] += g * dx
                    y[i] += g * dy
                    z[i] += g * dz
                elif j < held:
                    continue
                x[j] -= g * dx
                y[j] -= g * dy
                z[j] -= g * dz
            for i in free:
                if y[i] > rest:
                    continue
                # On the ground: it does not bounce, and its weight holds it (Coulomb friction): it
                # stays put unless pulled harder than that, and then loses that much of its slide.
                y[i] = rest
                if qy[i] < rest:
                    qy[i] = rest
                dx = x[i] - qx[i]
                dz = z[i] - qz[i]
                slide = sqrt(dx * dx + dz * dz)
                share = 1 - grip / slide if slide > grip else 0
                x[i] = qx[i] + dx * share
                z[i] = qz[i] + dz * share

    fastest = 0.0
    last = held - 1
    for i in free:
        dx = x[i] - qx[i]
        dy = y[i] - qy[i]
        dz = z[i] - qz[i]
        d2 = dx * dx + dy * dy + dz * dz
        if d2 > fastest:
            fastest = d2
        if d2 > 0 or y[i] > rest:     # friction holds a link exactly where it was
            last = i
    c.awake = min(last + 1 + BELT_MARGIN, total)
    for i, a in enumerate(run):
        p, q = a.p, a.q
        p[0], p[1], p[2] = x[i], y[i], z[i]
        q[0], q[1], q[2] = qx[i], qy[i], qz[i]
    return sqrt(fastest) / h
# Revolvers: display s to cock the hammer (a double-action pull, or a single action's thumb, at least),
# and the steps of a reload: swinging the cylinder out, ejecting, the speedloader, swinging it back;
# or through the loading gate, a chamber at a time.
COCK = 0.35
SWING = Obj(open=0.45, eject=0.4, load=0.7, close=0.4)
GATE = Obj(open=0.3, turn=0.22, eject=0.35, load=0.4, close=0.3)
CRANE_SWING = 1.25       # rad the crane swings the cylinder out
GATE_SWING = 1.3         # rad the loading gate opens
GAP_FLASH = 4e-4         # s (sim) the cylinder gap's flash glows for
RAMP = 3.2               # 1/s, growth of the clock rate after exit
RAMP_AUTO = 1.6          # slower, so an automatic action's cycle can be seen
LUG_TURN = math.pi / 8   # a gas action's bolt turns this much to unlock
SETTLE = 0.6             # s (sim) to ease the gun home after the recoil data ends
ATM = 101325
T_AIR = 288              # K
SOUND_SPEED = math.sqrt(1.4 * 287.05 * T_AIR)   # m/s, in the range's air
SHOCK_REACH = 60         # calibres behind the nose a Mach cone is drawn to (it fades out over the last half)
WIEN = 23980             # K, as volume.js: glow ~ exp(-WIEN / T)
FLASH_LIGHT = 2e4        # light from the flash per unit of the plume's glow
SEEP_DILUTION = 20       # air taken in per volume of gas seeping out of the exit
SMOKE = 0.012            # smoke extinction per mm per kg/m^3 of propellant gas (volume.js)
RISE_DRAG = 0.8          # s, how fast the rising cloud comes to its terminal speed
MAX_SHOCK = 4            # as volume.js exports it


def _or(v, dflt):
    """JS `v || dflt` for numbers: 0, NaN and null fall back."""
    return dflt if (v is None or v == 0 or v != v) else v


def interp(xs, ys, x):
    """Linear interpolation in a sampled curve (xs ascending)."""
    if not len(xs):
        return 0
    if x <= xs[0]:
        return ys[0]
    n = len(xs) - 1
    if x >= xs[n]:
        return ys[n]
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    f = (x - xs[lo]) / _or(xs[hi] - xs[lo], 1)
    return ys[lo] + (ys[hi] - ys[lo]) * f


def rise_table(cloud):
    """How far the cloud has risen (mm) t s after the solved window: its warmth lifts it, falling as
    the puff takes in air (excess temperature ~ scale^-3), against drag. Returns {t, h}."""
    t, h = [0], [0]
    v, z, prev = 0, 0, 0
    for i in range(301):
        now = 1e-5 * (8 / 1e-5) ** (i / 300)
        dt = now - prev
        scale = ((cloud.age + now) / cloud.age) ** 0.25
        v += dt * (9810 * cloud.warmth * scale ** -3 - v / RISE_DRAG)
        z += dt * v
        t.append(now)
        h.append(z)
        prev = now
    return Obj(t=t, h=h)


def _pos(v):
    """JS `v > 0` for a value that may be missing: undefined and null are not greater than 0."""
    return v is not None and v > 0


def _last(arr):
    """JS arr[arr.length - 1]: undefined (None) for an empty array."""
    return arr[-1] if len(arr) else None


def _cbrt(x):
    """JS Math.cbrt: the real cube root, of either sign (np.cbrt is the C library's, as V8's is)."""
    return float(np.cbrt(x))


def to_fixed(x, digits):
    """JS Number.prototype.toFixed: x rounded to `digits` places, a tie going to the larger magnitude
    (ROUND_HALF_UP on the exact binary value; Python's own formatting rounds ties to even)."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0:
        x = 0.0                  # -0 is written as 0
    q = Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP, context=Context(prec=400))
    return f"{q:.{digits}f}"


def _emit(fn, *args):
    """JS `fn?.(...args)`: call the callback if one was given."""
    if fn is not None:
        fn(*args)


class FiringRange:
    def __init__(self, on_exit=None, on_change=None, on_shot=None, on_clock=None):
        """Callbacks: onExit() at muzzle exit, onChange() when ready/busy changes,
        onShot(result) when a shot starts and onClock(tSim, rate) on every step of
        its clock (simulated s since ignition, simulated s per real s), so its
        sound can follow the slow motion.
        """
        self.onExit = on_exit
        self.onShot = on_shot
        self.onClock = on_clock
        self.onChange = on_change
        self.meshes = Obj()
        self.rifle = None
        self.gun = None
        self.custom = None          # the gun's own 3D model (custom_model.py), drawn in place of the meshes
        self.view = Obj(DEFAULT_VIEW)
        self.cameraMode = "auto"
        self.cutaway = False
        self.slowMotion = 2         # display seconds per simulated millisecond in the bore; 0 = real time
        self.autoCycle = True
        self.cam = None             # eased camera target {x, y, width}
        self.frozen = False         # debug: hold a seeked moment
        self._reset_state()

    def _reset_state(self):
        self.shot = None            # the shot being shown
        self.T = 0                  # display time since the trigger
        self.tSim = 0               # simulation time since ignition
        self.rate = 0               # simulated seconds per display second
        self.exitT = None           # tSim at muzzle exit
        self.pin = 0                # 0 cocked, 1 fired
        self.chamber = "live"       # what's in the chamber: "live", "spent" or null
        self.cycle = None           # {t, round, startT}
        self.ejected = []           # cases in the air
        self.wisps = []             # smoke from the opened breech
        self.cycleQueued = False
        self.pendingShot = None
        cap = self.rifle.layout.feed.capacity if self.rifle is not None else None
        self.mag = nz(cap, 0)       # rounds in the magazine or belt
        A = self.rifle.layout.autoloader if self.rifle is not None else None
        self.alS = loader_state(A, self.mag) if A is not None else None     # what a tank gun's autoloader holds, and its cycle's round
        self.stuck = None           # the bolt stopped short after a shot: {travel, round} (held open, or jammed)
        self.jam = None             # why the round in the chamber is jammed
        self.reload = None          # {t, swapped}
        self.beltAdv = 0            # share of a link the belt has been drawn this cycle
        self.belt = None            # the belt's chain {nodes: [{p, q, pin, local, round}], h}, the link at the feed position first
        self.idleBelt = None        # a dual feed's other belt, waiting a link out
        self.dropped = []           # old belts falling out of the gun, {nodes, h, age}
        self.beltMoving = False
        self.beltTime = 0.0         # s of the belt's clock not yet stepped
        self.chainQ = 0             # a chain gun's chain, m round its track from the firing point (between shots)
        self.rotRest = 0            # a rotary gun's rotor angle (rad) at rest, from the shot before
        # A revolver's cylinder: each chamber "live", "spent" or null; the one under the hammer; how far it has
        # turned (chambers); whether the hammer is cocked. Its hammer starts down: the first pull turns it on.
        hand = self.rifle.layout.hand if self.rifle is not None else None
        C = hand.cyl if hand is not None else None
        self.cyl = Obj(state=["live"] * int(C.n), at=0, turn=0, cocked=False, shotTurn=0) if C is not None else None
        if self.cyl is not None:
            self.chamber = None
            self.mag = C.n

    @property
    def _breech(self):
        """The kind of breech: "chain" (a chain gun), "wedge" (a sliding wedge), "revolver", or "bolt" (anything else)."""
        k = self.rifle.layout.mech.kind if self.rifle is not None else None
        return "chain" if k == "chain" else "wedge" if k == "sliding_wedge" else "revolver" if k == "revolver" else "bolt"

    def _live_count(self):
        """A revolver's live rounds, in every chamber."""
        return len([s for s in self.cyl.state if s == "live"]) if self.cyl is not None else 0

    def _sync_cylinder(self):
        """A revolver: what is ready under the hammer (a live round only once it is cocked: until then the next
        pull turns another chamber up), and the live rounds besides it, as the simulation counts them."""
        c = self.cyl
        under = c.state[c.at]
        self.chamber = under if c.cocked else ("spent" if under == "spent" else None)
        self.mag = self._live_count() - (1 if self.chamber == "live" else 0)

    @property
    def _by_hand(self):
        """True when a loader puts each round in by hand."""
        return self.rifle is not None and bool(self.rifle.layout.feed.geo.hand)

    # ---------- public API ----------

    def set_gun(self, gun):
        rifle = build_rifle(gun)
        self.meshes = rifle.meshes
        self.rifle = rifle
        self.gun = gun
        if self.custom is not None:
            self.custom.place(rifle.layout)
        self._reset_state()
        _emit(self.onChange)
        return rifle

    pin_fall = PIN_FALL

    def set_custom(self, model):
        """Draw this CustomModel instead of the gun's own shapes; None goes back to them."""
        if model is not None and self.rifle is not None:
            model.place(self.layout)
        self.custom = model
        self.cam = None

    @property
    def busy(self):
        return bool(self.shot or self.cycle or self.reload or self.pendingShot)

    def rounds_at_next_shot(self):
        """Rounds that will be in the magazine when the next shot fires: as now with a round chambered,
        else one fewer once the bolt is worked, or a fresh magazine's less one if this one is empty."""
        if self.rifle is None:
            return None
        # A rotary gun has no chambered round: the rounds in its belt (or chute), or a fresh one if it has run dry.
        if self.layout.rotary:
            return self.mag if self.mag > 0 else self.layout.feed.capacity
        if self.cyl is not None:
            # The next pull turns a live round up (or a reload fills the cylinder): the rest of them follow it.
            live = self._live_count()
            return live - 1 if live > 0 else len(self.cyl.state) - 1
        if self.chamber == "live":
            return self.mag
        return self.mag - 1 if self.mag > 0 else self.layout.feed.capacity - 1

    def fire(self, result):
        """Animate a shot. result: one model's result from the simulate API."""
        if self.rifle is None:
            return
        self.frozen = False
        self._al_abort()
        self.shot = None
        # A rotary gun feeds as it turns: nothing to chamber first (but a reload in progress finishes).
        if self.layout.rotary:
            if self.reload is not None:
                self.pendingShot = result
            else:
                self._start_shot(result)
            return
        if self.chamber != "live" or self.cycle is not None or self.reload is not None:
            # Load (and work the bolt) first, or let that finish, then fire.
            self.pendingShot = result
            if self.cycle is None and self.reload is None:
                self._prepare()
            return
        self._start_shot(result)

    def _prepare(self):
        """Get a live round into the chamber: change an empty magazine first, then work the bolt."""
        if self.mag == 0 and self.chamber != "live":
            self.start_reload()
        else:
            self.start_cycle()

    def start_reload(self):
        """Change the magazine (or belt) for a full one."""
        if self.reload is not None or self.cycle is not None or self.rifle is None:
            return
        if self.cyl is not None:
            return self._start_cylinder_reload()
        if self.layout.rotary and self.shot is not None:   # not while a burst is on
            return
        self.reload = Obj(t=0, swapped=False)
        _emit(self.onChange)

    def _start_shot(self, result):
        pe = _or(_last(result.base_pressure), ATM)
        self.shot = Obj(
            result=result,
            plume=result.plume,
            rise=rise_table(result.plume.cloud) if result.plume is not None else None,
            peak=max([*result.breech_pressure, 1]),
            exitPressure=pe,
            exited=False,
        )
        self.T = 0
        self.tSim = 0
        self.rate = 0
        self.exitT = None
        self.pin = 0
        self.chamber = "live"
        self.pendingShot = None
        # The simulation was fired with the rounds this magazine has (a replay is re-simulated to match).
        rounds = result.action.rounds if result.action is not None else None
        self.mag = nz(rounds[0] if rounds is not None and len(rounds) else None, self.mag)
        # A rotary gun's clock starts at the spin-up, before the first ignition (negative times).
        if self.layout.rotary:
            start_rotary(self, result)
            if self.shot.rot is not None:
                self.tSim = self.shot.rot.time[0]
        A = self.layout.autoloader
        al = result.action.autoloader if result.action is not None else None
        if A is not None:
            end_cycle(A, self.alS, False)
            sync_state(A, self.alS, self.mag)
            if al is not None and _pos(al.rounds_before):
                begin_cycle(A, self.alS, al)
        self.stuck = self.jam = None
        if self.cyl is not None:
            # The cocked hammer falls on the round under it; the cylinder turns on from here as the simulation has it.
            self.cyl.cocked = False
            self.cyl.shotTurn = self.cyl.turn
        _emit(self.onShot, result)
        _emit(self.onChange)

    def start_cycle(self):
        """Work the bolt: eject what's in the chamber (or clear a jam) and load a new round."""
        if self.cycle is not None or self.reload is not None or self.rifle is None:
            return
        if self.layout.rotary:
            return                  # nothing to work by hand: the rotor feeds and clears itself
        if self._breech == "wedge":
            return self._start_auto_load() if self.layout.autoloader is not None else self._start_load()
        if self.cyl is not None:
            # Cock the hammer: the hand turns the next chamber up under it.
            if self.cyl.cocked:
                return
            self.cycle = Obj(cock=True, t=0, from_=self.cyl.turn, indexed=False)
            _emit(self.onChange)
            return
        if self._breech == "chain":
            # The crew turns the chain round once by hand: the bolt draws back, ejects, and rams the next round.
            self.cycle = Obj(chain=True, t=0, round=None if self.chamber == "jammed" else self.chamber,
                             ejected=False, fed=False, feeding=False, adv=0)
            if self.chamber == "jammed":
                self.chamber = None
            self.stuck = self.jam = None
            _emit(self.onChange)
            return
        frm = nz(self.stuck.travel if self.stuck is not None else None, 0)
        c = self.cycle = Obj(t=0, round=self.chamber, ejected=False, wispT=None, from_=frm, adv=0, lift=0,
                             fed=False, jamAt=None)
        held_open = self.stuck is not None and not self.chamber
        if self.chamber == "jammed":
            # The wedged round is pulled free and falls out of the open action.
            r = self.stuck.round if self.stuck is not None else None
            if r is not None:
                self.ejected.append(Obj(kind="live", pos=[r.x, r.y, 0], vel=[-60, -300, 500], spin=0, spinRate=-4,
                                        tumble=nz(r.angle, 0), tumbleRate=3, age=0))
            c.round = None
            self.chamber = None
        # A bolt held open has nothing to extract: it only runs home.
        if held_open:
            c.t = CYCLE.lift + CYCLE.back + CYCLE.pause
            c.ejected = True
            c.fwdFrom = frm
        self.stuck = self.jam = None
        _emit(self.onChange)

    def _start_load(self):
        """A loader at a sliding wedge: open the breech if it stayed shut (pulling out what is in it), take a
        round from the ready rack, line it up behind the breech and ram it; its rim trips the extractors
        and the block springs shut."""
        opened = self.stuck is not None and bool(self.stuck.open)
        self.cycle = Obj(loader=True, t=LOAD.open if opened else 0, round=None if opened else self.chamber,
                         ejected=opened, taken=False, feeding=False)
        self.stuck = self.jam = None
        _emit(self.onChange)

    def _fetch_matrix(self, f):
        """Where the round the loader carries is, `f` (0..1) of the way from its rack slot to behind the breech."""
        L = self.layout
        F = L.feed
        frm = F.slot(max(F.capacity - self.mag - 1, 0))
        to = apply(self._gun_matrix(), [-(L.oal + LOAD_GAP), 0, 0])
        p = [frm[12 + k] + (to[k] - frm[12 + k]) * f for k in range(3)]
        p[1] += math.sin(math.pi * f) * max(3 * L.rimR, 150)   # lifted clear of the rack and the guard
        return translation(*p)

    # ---------- a tank gun's autoloader ----------

    @property
    def _al_shot(self):
        """The autoloader cycle of the shot being shown, or null."""
        if self.shot is not None and self.T >= PIN_FALL:
            action = self.shot.result.action
            return action.autoloader if action is not None else None
        return None

    @property
    def _al(self):
        """The autoloader cycle being drawn and the time into it: the shot's (on its clock), or a canned one's."""
        if self.cycle is not None and self.cycle.autoload:
            return Obj(al=self.cycle.al, t=self.cycle.t)
        al = self._al_shot
        return Obj(al=al, t=self.tSim) if (al is not None and self.alS is not None and self.alS.cycle) else None

    def _al_eject_time(self):
        """When the autoloader takes the spent case or stub away, if it does (the sound's event), else null."""
        A = self.layout.autoloader
        al = self._al_shot
        if al is None:
            a = self._action
            al = a.autoloader if a is not None else None
        name = AL_CASE[A.type] if A is not None else None
        if al is not None and name:
            e = next((e for e in al.events if e.name == name), None)
            return e.time if e is not None else None
        return None

    def _load_pitch(self, t=None):
        """How far the autoloader has pitched the gun (rad) to its loading angle, at sim time t of the shot (or a canned cycle's own)."""
        if t is None:
            t = self.tSim
        A = self.layout.autoloader
        if A is None:
            return 0
        if self.cycle is not None and self.cycle.autoload:
            return loader_pitch(A, self.cycle.al, self.cycle.t)
        al = self._al_shot
        return loader_pitch(A, al, t) if al is not None else 0

    def _turret_matrix(self):
        """The turret's frame, in which the autoloader is fixed: the gun at its loading angle (the whole upper turret of an oscillating one goes with it)."""
        A = self.layout.autoloader
        a = turret_pitch(A) if A is not None else 0
        if A is not None and A.loadAngle is None:
            return self._mount_matrix()
        if not a or a != a:
            return translation(0, 0, 0)
        pivot = self.layout.pivot
        px, py = pivot[0], pivot[1]
        return chain(translation(px, py, 0), rotation_z(a), translation(-px, -py, 0))

    def _start_auto_load(self):
        """The autoloader takes the round from where it has got to (a canned cycle: the breech may be shut on a spent case, or the loader empty)."""
        A = self.layout.autoloader
        if self.chamber == "live" or self.chamber == "jammed":
            return
        is_open = not (self.stuck is not None and self.stuck.open)
        empty = self.mag <= 0
        sync_state(A, self.alS, self.mag)
        al = canned_cycle(A, open=is_open, empty=empty, mag=self.mag)
        self.cycle = Obj(autoload=True, t=0, al=al, done=set())
        if not empty:
            begin_cycle(A, self.alS, al)
        self.stuck = self.jam = None
        _emit(self.onChange)

    def _step_auto_load(self, dt):
        c = self.cycle
        L = self.layout
        c.t += dt
        self._al_events(c.al, c.t, c.done)
        if c.t < c.al.end:
            return
        end_cycle(L.autoloader, self.alS, c.al.loaded)
        if not c.al.loaded:
            # Nothing to load: the breech is left open.
            self.stuck = Obj(travel=L.stroke, round=None, open=True)
            return self._end_cycle(None)
        self._end_cycle("live")

    def _al_events(self, al, t, done):
        """Do what the autoloader's events say (cases thrown out, the block shut on the round) as the cycle's clock passes them."""
        A = self.layout.autoloader
        for i, e in enumerate(al.events):
            if i in done or t < e.time:
                continue
            done.add(i)
            if e.name == AL_CASE.az:
                self._al_eject(AL_HATCH)                        # the stub flies up and back out of the roof
            elif e.name == AL_CASE.oscillating:
                # Back through the rear trapdoor: far enough in AL_TRAP s, falling as far as the flap's middle.
                y = A.flapTop - 0.4 * A.flapH
                g = 9810
                self._al_eject([(A.xBack - 30) / AL_TRAP, (y + 0.5 * g * AL_TRAP * AL_TRAP) / AL_TRAP, 0])
            elif e.name == AL_CASE.mz:
                self.chamber = None                             # the stub catcher keeps it
            elif e.name == "the extractors throw the case":
                self._al_eject([-2500, -400, 0])
            elif e.name == "the block springs shut":
                if al.loaded:
                    self.chamber = "live"
                    self.pin = 0
                    self.stuck = None
                    self.mag = al.rounds_after

    def _al_eject(self, vel):
        recoil = self._action_at("recoil", self.tSim) * 1e3
        if self.chamber == "spent":
            self.ejected.append(Obj(kind="spent", pos=[-recoil, 0, 0], vel=[*vel], spin=0, spinRate=0, tumble=0,
                                    tumbleRate=-2, age=0))
        self.chamber = None

    def _al_finish(self, loaded):
        """The shot's autoloader cycle is over: its round is out of its slot (if it loaded)."""
        if self.layout.autoloader is not None:
            end_cycle(self.layout.autoloader, self.alS, loaded)
        if self.shot is not None:
            self.shot.alDone = True

    def _al_abort(self):
        """A new shot (or a hand cycle) comes while the shot's autoloader is still at work: it is taken as done, as far as it was going to get."""
        al = self._al_shot
        if al is None or self.alS is None or not self.alS.cycle:
            return
        if al.loaded:
            self.chamber = "live"
            self.pin = 0
            self.stuck = None
            self.mag = al.rounds_after
            if self.shot.done is not None:
                self.shot.done.add("alEnd")
        self._al_finish(al.loaded)

    def _al_text(self):
        """The autoloader's step of its cycle at tSim, for the readout, once the gun's own run-out is over."""
        a = self._action
        al = a.autoloader if a is not None else None
        if al is None or self.tSim <= a.time[-1]:
            return None
        if self.tSim > al.end:
            return f"Smoke · autoloader {'loaded' if al.loaded else al.status}"
        return self._al_stage(al, self.tSim)

    def _al_stage(self, al, t):
        st = _last([s for s in al.stages if s.start <= t])
        return f"Autoloader: {st.name}" if st is not None else "Autoloader"

    def _chain_q(self):
        """Where a chain gun's chain is (mm round its track from the firing point): the simulation's, a hand cycle's, or at rest."""
        a = self._action
        c = self.cycle
        if c is not None and c.chain:
            return self.layout.chain.track.perimeter * smooth(c.t / CHAIN_CYCLE)
        if self.shot is not None and a is not None and a.drive is not None and self.T >= PIN_FALL:
            return interp(a.time, a.drive, min(self.tSim, a.time[-1])) * 1e3
        return self.chainQ

    def set_cutaway(self, on):
        self.cutaway = on

    def set_camera_mode(self, mode):
        self.cameraMode = mode

    def set_slow_motion(self, s):
        """s: display seconds per simulated millisecond in the bore, or 0 for real time."""
        self.slowMotion = s

    def set_auto_cycle(self, on):
        self.autoCycle = on

    def reset_view(self):
        self.view = Obj(DEFAULT_VIEW)

    def seek(self, result, T):
        """Debug: jump to display time T of a shot and hold it there."""
        self._reset_state()
        self._start_shot(result)
        self.frozen = True
        dt = 1 / 60
        t = 0
        while t < T:
            self._step(dt)
            t += dt
        self.cam = None

    # ---------- simulation of the animation ----------

    @property
    def layout(self):
        return self.rifle.layout

    def _step(self, dt):
        L = self.layout
        if self.shot is not None:
            s = self.shot
            r = s.result
            self.T += dt
            if self.T < 0.06:
                self.pin = smooth(self.T / 0.05)
            if self.T >= PIN_FALL:
                slow = 1e-3 / self.slowMotion if self.slowMotion > 0 else 1   # sim s per display s in the bore
                # A rotary gun's spin-up (before its first ignition) runs in real time; the slow motion starts with the first shot.
                if self.exitT is None and s.rot is not None and self.tSim < 0:
                    self.rate = 1
                elif self.exitT is None or self.tSim < self.exitT + RAMP_HOLD:
                    self.rate = slow
                else:
                    self.rate = min(1, self.rate * math.exp((RAMP_AUTO if self._auto else RAMP) * dt))
                before = self.tSim
                self.tSim += dt * self.rate
                if s.rot is not None and before < 0:
                    self.tSim = min(self.tSim, 0)     # the spin-up ends exactly at the first ignition
                if not self.frozen:
                    _emit(self.onClock, self.tSim, self.rate)
                if not s.fired:
                    s.fired = True
                    self.chamber = "spent"
                    if self.cyl is not None:
                        self.cyl.state[self.cyl.at] = "spent"
                tEnd = nz(_last(r.time), 0)
                exit_at = r.muzzle_time if r.left_muzzle else tEnd
                if self.exitT is None and self.tSim >= exit_at:
                    self.exitT = exit_at
                    s.exited = r.left_muzzle
                    s.exitRecoil = self._action_at("recoil", self.exitT) * 1e3
                    if r.left_muzzle:
                        _emit(self.onExit)
            if self._auto:
                self._step_auto_action()
            if self.exitT is not None:
                last = _last(self._shot_times)
                after = self.tSim - self.exitT - last
                # A manual bolt is worked now; so is an automatic one that failed to reload (once its cycle is over).
                over = (not self._auto) or self.tSim > self._action.time[-1]
                # A bolt held open on an empty magazine, or a jam, stays as it is for the shooter to clear.
                # A sliding wedge's breech, opened as the gun ran out, is loaded next. A revolver's hammer is
                # cocked by the next shot's pull.
                # A tank gun's autoloader works through its own cycle (and leaves the breech open if it cannot load); it
                # is only taken up by hand when the breech stayed shut.
                al = r.action.autoloader if r.action is not None else None
                al_owns = L.autoloader is not None and al is not None and al.status != "breech not open"
                if (self.autoCycle and over and self.cycle is None and (self.stuck is None or self.stuck.open)
                        and after > CYCLE_DELAY and self.chamber != "live" and not s.cycled and self.cyl is None
                        and not al_owns and not L.rotary):
                    s.cycled = True
                    self.start_cycle()
                if (after > SMOKE_LIFE and self.cycle is None
                        and (al is None or self.alS is None or not self.alS.cycle or self.tSim >= al.end)):
                    self.shot = None
                    _emit(self.onChange)

        if self.cycle is not None and self.cycle.loader:
            self._step_load(dt)
        elif self.cycle is not None and self.cycle.autoload:
            self._step_auto_load(dt)
        elif self.cycle is not None and self.cycle.chain:
            self._step_chain_cycle(dt)
        elif self.cycle is not None and self.cycle.cock:
            self._step_cock(dt)
        elif self.cycle is not None:
            c = self.cycle
            c.t += dt
            t = c.t
            if t > CYCLE.lift and c.wispT is None and c.round == "spent":
                c.wispT = 0
                self.wisps.append(Obj(age=0, gun=self._gun_matrix()))   # where the breech was when it opened
            if not c.ejected and t >= CYCLE.lift + CYCLE.back:
                c.ejected = True
                if c.round:
                    self.ejected.append(Obj(
                        kind=c.round,
                        pos=[-L.stroke, 0, 0],
                        vel=[-180, 1500, 2300],          # mm/s: up and out of the port
                        spin=0, spinRate=-14, tumble=0, tumbleRate=5, age=0,
                    ))
                self.chamber = None
            F = L.feed
            t3 = CYCLE.lift + CYCLE.back + CYCLE.pause
            travel = self._bolt_pose().travel
            if t < t3:
                # Going back: the belt is drawn as the cam swings the lever; past the round, the spring lifts it.
                if F.belt:
                    c.adv = self.beltAdv = max(c.adv, F.camFrac(self._mech_pose(travel).carrier))
                c.lift = smooth((travel - (L.oal + 3)) / 4)
            elif not c.fed:
                # Coming forward, the bolt strips the next round, if there is one, and drives it at the feed angle.
                c.fed = True
                if self.mag > 0:
                    self.mag -= 1
                    c.feeding = True
                    if F.belt:
                        self._shed_link()
                    self.beltAdv = 0
                    check = feed_check(F.geo, 1, L.oal + 3)
                    if check.jam:
                        c.jamAt = max(L.oal + 3 - check.travel, 1)
                        c.jam = check.jam
            if t >= CYCLE_LENGTH:
                self.cycle = None
                self.pin = 0
                if c.jamAt is not None:
                    self.chamber = "jammed"
                    self.jam = c.jam
                    self.stuck = Obj(travel=c.jamAt, round=self._feeding_round(c.jamAt))
                    self.pendingShot = None
                else:
                    self.chamber = "live" if c.feeding else None
                _emit(self.onChange)
                if self.pendingShot is not None:
                    if self.chamber == "live":
                        self._start_shot(self.pendingShot)
                    elif self.mag == 0:
                        self.start_reload()
                    else:
                        self.pendingShot = None

        if self.reload is not None and self.reload.cylinder:
            self._step_cylinder_reload(dt)
        elif self.reload is not None:
            r = self.reload
            r.t += dt
            rt = self._reload_times()
            if not r.swapped and r.t >= rt.swap:
                r.swapped = True
                if L.feed.belt:
                    self._drop_belt()
                self.mag = L.feed.capacity
                if L.autoloader is not None:
                    sync_state(L.autoloader, self.alS, self.mag)
                self.beltAdv = 0
            if r.t >= rt.end:
                self.reload = None
                _emit(self.onChange)
                if L.rotary:
                    if self.pendingShot is not None:
                        self._start_shot(self.pendingShot)
                elif self.chamber != "live" and self.chamber != "jammed":
                    self.start_cycle()
                elif self.pendingShot is not None and self.chamber == "live":
                    self._start_shot(self.pendingShot)

        # Cases fly on the shot's clock, so they are in slow motion too.
        dt_case = dt * self.rate if (self.shot is not None and self.rate > 0) else dt
        for e in self.ejected:
            e.age += dt_case
            e.vel[1] -= 9810 * dt_case
            for k in range(3):
                e.pos[k] += e.vel[k] * dt_case
            e.spin += e.spinRate * dt_case
            e.tumble += e.tumbleRate * dt_case
        self.ejected = [e for e in self.ejected if e.age < (3 if e.kind == "live" else 1.5)]
        if L.feed.belt:
            self._step_belt(dt_case)
        for w in self.wisps:
            w.age += dt
        self.wisps = [w for w in self.wisps if w.age < 4]

    def _end_cycle(self, chamber):
        """A hand cycle is over: what is in the chamber now, and fire the shot waiting for it (or reload for it)."""
        self.cycle = None
        self.pin = 0
        self.chamber = chamber
        _emit(self.onChange)
        if self.pendingShot is not None:
            if self.chamber == "live":
                self._start_shot(self.pendingShot)
            elif self.mag == 0:
                self.start_reload()
            else:
                self.pendingShot = None

    def _step_load(self, dt):
        c = self.cycle
        L = self.layout
        c.t += dt
        if not c.ejected and c.t >= LOAD.open:
            # The loader has opened the breech by hand: the extractors throw out what was in it.
            c.ejected = True
            if c.round and c.round != "live":
                self.ejected.append(Obj(kind=c.round, pos=[-20, 0, 0], vel=[-2500, -400, 0], spin=0, spinRate=0,
                                        tumble=0, tumbleRate=-2, age=0))
            elif c.round == "live":
                self.mag = min(self.mag + 1, L.feed.capacity)   # an unfired round goes back in the rack
            self.chamber = None
        if not c.taken and c.t >= LOAD.open:
            c.taken = True
            if self.mag > 0:
                self.mag -= 1
                c.feeding = True
        if not c.feeding and c.t >= LOAD.open:
            # The rack is empty: the breech is left open.
            self.stuck = Obj(travel=L.stroke, round=None, open=True)
            return self._end_cycle(None)
        if c.t >= LOAD.open + LOAD.fetch + LOAD.ram + LOAD.close:
            self._end_cycle("live")

    def _step_chain_cycle(self, dt):
        c = self.cycle
        L = self.layout
        F = L.feed
        tr = L.chain.track
        c.t += dt
        q = self._chain_q()
        s = tr.at(q).s
        if not c.ejected and s >= L.caseLength + 3:
            c.ejected = True
            if c.round:
                self.ejected.append(Obj(kind=c.round, pos=[-s, -0.5 * L.boltR, 0], vel=[1800, -1400, 150], spin=0,
                                        spinRate=-6, tumble=0, tumbleRate=4, age=0))
            self.chamber = None
        # Across the back of the track the feeder draws the belt a link; leaving it, the bolt strips the round.
        if F.belt and q > tr.rearStart:
            c.adv = self.beltAdv = clamp((q - tr.rearStart) / max(tr.rearLength, 1e-6), 0, 1)
        if not c.fed and q > tr.rearStart + tr.rearLength:
            c.fed = True
            if self.mag > 0:
                self.mag -= 1
                c.feeding = True
                if F.belt:
                    self._shed_link()
                self.beltAdv = 0
        if c.t >= CHAIN_CYCLE:
            self.chainQ = 0
            self._end_cycle("live" if c.feeding else None)

    # ---------- a revolver's cylinder ----------

    @property
    def _cock_time(self):
        """Display s to cock the hammer: the trigger's double-action pull or the thumb, slowed enough to see."""
        hand = self.layout.hand
        pull = nz(hand.trigger.pullTime if hand is not None else None, 0.12)
        return max(COCK, 2.5 * pull)

    def _step_cock(self, dt):
        """Cocking the hammer: the hand turns the cylinder a chamber on over the middle of its swing."""
        c = self.cycle
        C = self.layout.hand.cyl
        c.t += dt
        if not c.indexed and c.t >= C.index[1] * self._cock_time:
            c.indexed = True
            self.cyl.at = (self.cyl.at + 1) % C.n
            self.cyl.turn = c.from_ + 1
        if c.t >= self._cock_time:
            self.cyl.cocked = True
            self._sync_cylinder()
            self._end_cycle(self.chamber)

    def _start_cylinder_reload(self):
        """Reload the cylinder: swing it out, eject and speedload, or through the gate a chamber at a time."""
        C = self.layout.hand.cyl
        c = self.cyl
        steps = []
        if C.loading == "gate":
            steps.append(Obj(name="open", d=GATE.open))
            for i in range(1, C.n + 1):
                k = (c.at + i) % C.n
                if c.state[k] == "live":
                    continue
                steps.append(Obj(name="turn", d=GATE.turn, k=k))
                if c.state[k] == "spent":
                    steps.append(Obj(name="eject", d=GATE.eject, k=k))
                steps.append(Obj(name="load", d=GATE.load, k=k))
            steps.append(Obj(name="close", d=GATE.close))
        else:
            for name, d in SWING.entries():
                steps.append(Obj(name=name, d=d))
        c.cocked = False
        self.reload = Obj(cylinder=True, t=0, step=0, steps=steps)
        _emit(self.onChange)

    def _step_cylinder_reload(self, dt):
        r = self.reload
        c = self.cyl
        C = self.layout.hand.cyl
        n = C.n
        r.t += dt
        while r.step < len(r.steps):
            s = r.steps[r.step]
            if s.name == "turn" and s.from_ is None:
                # Turn on (the way the hand turns it) until chamber k is at the gate.
                s.from_ = c.turn
                to = s.k - (C.gateAngle * n) / (2 * math.pi)
                while to < s.from_ - 1e-6:
                    to += n
                s.to = to
            if r.t < s.d:
                break
            r.t -= s.d
            self._finish_reload_step(s)
            r.step += 1
        if r.step >= len(r.steps):
            self.reload = None
            self._sync_cylinder()
            _emit(self.onChange)
            if self.pendingShot is not None:
                self._prepare()

    def _finish_reload_step(self, s):
        """What a step of the reload leaves behind: cases thrown out, rounds in, the cylinder turned."""
        c = self.cyl
        C = self.layout.hand.cyl
        n = C.n

        def fling(k, vel):
            if not c.state[k]:
                return
            p = apply(self._chamber_matrix(self._cyl_matrix(self._cyl_pose()).cyl, k), [0, 0, 0])
            self.ejected.append(Obj(kind=c.state[k], pos=p, vel=vel, spin=0, spinRate=0, tumble=0,
                                    tumbleRate=-3 - random.random() * 3, age=0))
            c.state[k] = None

        if s.name == "eject" and s.k is not None:
            fling(s.k, [-500, -200, 700])                                   # out of the gate
        elif s.name == "eject":
            for k in range(n):
                fling(k, [-700 - 200 * random.random(), -400, -100])        # off the star
        elif s.name == "load" and s.k is not None:
            c.state[s.k] = "live"
        elif s.name == "load":
            c.state[:] = ["live"] * len(c.state)
        elif s.name == "turn":
            c.turn = s.to
        elif s.name == "close" and C.loading == "gate":
            # Out of the loading notch: a chamber comes up under the hammer.
            c.turn = math.ceil(c.turn - 1e-6)
            c.at = ((c.turn % n) + n) % n

    def _cyl_pose(self):
        """Where the cylinder is: {turn (chambers), swing (0 shut .. 1 out on its crane), gate (0..1 open), star (mm
        the ejector star pushes every case back), rod (0..1, a single action's ejector rod punching), round: {k:
        {dx, dr}} rounds moved from their chambers (back along the bore, out from the axis), incoming: [k...]}.
        """
        c = self.cyl
        C = self.layout.hand.cyl
        L = self.layout
        pose = Obj(turn=c.turn, swing=0, gate=0, star=0, rod=0, round=Obj(), incoming=[])
        cy = self.cycle
        a = self._action
        if cy is not None and cy.cock:
            i0, i1 = C.index[0], C.index[1]
            f = cy.t / self._cock_time
            pose.turn = c.turn if cy.indexed else cy.from_ + clamp((f - i0) / (i1 - i0), 0, 1)
            return pose
        if self.shot is not None and self._auto and self.T >= PIN_FALL and a is not None and a.cylinder:
            pose.turn = c.shotTurn + interp(a.time, a.cylinder, min(self.tSim, a.time[-1]))
            return pose
        r = self.reload
        if r is None or not r.cylinder:
            return pose
        s = r.steps[min(r.step, len(r.steps) - 1)]
        f = clamp(r.t / s.d, 0, 1)
        e = smooth(f)
        if C.loading == "gate":
            pose.gate = e if s.name == "open" else (1 - e if s.name == "close" else 1)
            if s.name == "turn" and s.from_ is not None:
                pose.turn = s.from_ + (s.to - s.from_) * e
            if s.name == "eject":
                pose.rod = math.sin(math.pi * f)
                pose.round[s.k] = Obj(dx=-min(f * 2, 1) * (L.caseLength + 6), dr=0)
            if s.name == "load":
                pose.incoming.append(s.k)
                pose.round[s.k] = Obj(dx=-(L.oal + 20) * (1 - e), dr=14 * (1 - e))
        else:
            pose.swing = e if s.name == "open" else (1 - e if s.name == "close" else 1)
            if s.name == "eject":
                pose.star = math.sin(math.pi * f) * 0.8 * L.caseLength
            if s.name == "load":
                for k in range(C.n):
                    pose.incoming.append(k)
                    pose.round[k] = Obj(dx=-(L.oal + 40) * (1 - e), dr=0)
        return pose

    def _cyl_matrix(self, pose, gun_at=None):
        """The cylinder's axis (swung out on its crane, if it is) and the cylinder turned on it."""
        if gun_at is None:
            gun_at = self._gun_matrix()
        C = self.layout.hand.cyl
        axis = gun_at
        if pose.swing and C.crane:
            axis = chain(gun_at, translation(0, C.crane.y, C.crane.z), rotation_x(-CRANE_SWING * pose.swing),
                         translation(0, -C.crane.y, -C.crane.z))
        axis = chain(axis, translation(0, -C.rC, 0))
        return Obj(axis=axis, cyl=chain(axis, rotation_x((-pose.turn * 2 * math.pi) / C.n)))

    def _chamber_matrix(self, cyl, k, dx=0, dr=0):
        """Chamber k's round (its case head at the origin), moved dx back along it and dr out from the axis."""
        C = self.layout.hand.cyl
        a = (k * 2 * math.pi) / C.n
        r = C.rC + dr
        return chain(cyl, translation(dx, r * math.cos(a), r * math.sin(a)))

    def _step_revolver_action(self):
        """Follow the simulation's string of shots: each fires the chamber under the hammer, each cocking turns the next up."""
        s = self.shot
        a = self._action
        t = self.tSim
        c = self.cyl
        if s.done is None:
            s.done = set()

        def once(key, at, fn):
            if key not in s.done and t >= at:
                s.done.add(key)
                fn()

        def fire_chamber():
            c.state[c.at] = "spent"
            c.cocked = False
            self._sync_cylinder()
            self.pin = 1

        def lock_chamber():
            c.at = (c.at + 1) % len(c.state)
            c.cocked = True
            self._sync_cylinder()

        def end_cylinder():
            series = a.cylinder
            c.turn = c.shotTurn + nz(_last(series) if series is not None else None, 0)
            c.cocked = False
            self._sync_cylinder()

        for i, t0 in enumerate(self._shot_times):
            if i:
                once(f"fire{i + 1}", t0, fire_chamber)
        for i, e in enumerate(a.events):
            if e.name == "cylinder locks":
                once(f"lock{i}", e.time, lock_chamber)
        once("end", a.time[-1], end_cylinder)

    # ---------- recoil and automatic actions ----------

    @property
    def _action(self):
        """The shot's action simulation, if it has one."""
        return self.shot.result.action if self.shot is not None else None

    @property
    def _auto(self):
        """True while showing a shot from a self-loading action."""
        a = self._action
        return a is not None and a.kind != "bolt"

    @property
    def _shot_times(self):
        """Ignition times of the shots (one, or a burst)."""
        a = self._action
        t = a.shot_times if a is not None else None
        return t if (t is not None and len(t)) else [0]

    def _event_time(self, name, k=1):
        """Time of an event of shot k (1-based) in the action simulation, or Infinity."""
        a = self._action
        if a is None:
            return math.inf
        e = next((e for e in a.events if e.name == name and nz(e.shot, 1) == k), None)
        return nz(e.time if e is not None else None, math.inf)

    def _shot_at(self, t):
        """The shot (1-based) whose cycle is under way at simulation time t."""
        k = 1
        for i, t0 in enumerate(self._shot_times):
            if t >= t0:
                k = i + 1
        return k

    def _action_at(self, key, t):
        """Sample an action series at simulation time t; eased to rest after the data ends."""
        a = self._action
        if a is None or self.T < PIN_FALL:
            return 0
        end = a.time[-1]
        v = interp(a.time, a[key], min(t, end))
        # A bolt held open or jammed stays where it stopped, as does a sliding wedge's block (held open by
        # the extractors, or stuck part open); the rest settles home.
        if key == "bolt" and (a.held_open or a.jam or a.kind == "sliding_wedge"):
            return v
        return v * (1 - smooth((t - end) / SETTLE)) if t > end else v

    def _gun_pose(self):
        """Where the rifle is: recoil (mm back) and pitch (rad, muzzle up) about the shoulder."""
        return Obj(recoil=self._action_at("recoil", self.tSim) * 1e3,
                   pitch=self._action_at("pitch", self.tSim) + self._load_pitch())

    def _gun_matrix(self):
        pose = self._gun_pose()
        recoil, pitch = pose.recoil, pose.pitch
        if not recoil and not pitch:
            return translation(0, 0, 0)
        pivot = self.layout.pivot
        px, py = pivot[0], pivot[1]
        return chain(translation(-recoil, 0, 0), translation(px, py, 0), rotation_z(pitch), translation(-px, -py, 0))

    def _mount_matrix(self):
        """A mount's cradle: it pitches about the trunnions with the gun, but the gun recoils in it."""
        pitch = self._action_at("pitch", self.tSim) + self._load_pitch()
        if not pitch:
            return translation(0, 0, 0)
        pivot = self.layout.pivot
        px, py = pivot[0], pivot[1]
        return chain(translation(px, py, 0), rotation_z(pitch), translation(-px, -py, 0))

    def _petals(self):
        """The sabot's petals of every shot that has left the muzzle in the last PETAL_LIFE: per shot, a model
        per petal. Each flies out from the axis and tips outwards, nose first, as the air strips it off,
        and both its speeds die away over PETAL_TAU."""
        s = self.shot
        r = s.result if s is not None else None
        L = self.layout
        R = L.round
        out = []
        if r is None or not r.left_muzzle:
            return out
        v = r.muzzle_velocity * 1e3
        length = nz(R.sabotLength, 0)
        for t0 in self._shot_times:
            tau = self.tSim - t0 - r.muzzle_time
            if tau <= 0 or tau > PETAL_LIFE:
                continue
            gone = PETAL_TAU * (1 - math.exp(-tau / PETAL_TAU))
            x = L.muzzleX - self._action_at("recoil", t0 + r.muzzle_time) * 1e3 + v * gone
            spread = PETAL_SPREAD * v * gone
            tilt = min(PETAL_TURN * tau, 1.4)
            models = []
            for k in range(R.petals):
                cy, cz = petal_direction(k, R.petals)
                a = math.atan2(cz, cy)
                models.append(chain(translation(x, 0, 0), rotation_x(a), translation(length / 2, spread, 0),
                                    rotation_z(tilt), translation(-length / 2, 0, 0), rotation_x(-a)))
            out.append(models)
        return out

    def _step_auto_action(self):
        """Fire, eject and chamber when the action simulation says so, shot by shot."""
        if self.cyl is not None:
            return self._step_revolver_action()
        if self.layout.rotary:
            return step_rotary(self)
        s = self.shot
        a = self._action
        t = self.tSim
        if s.done is None:
            s.done = set()

        def once(key, at, fn):
            if key not in s.done and t >= at:
                s.done.add(key)
                fn()

        def chamber_spent():
            self.chamber = "spent"
            self.pin = 1

        def battery_live():
            self.chamber = "live"
            self.pin = 0

        def eject_case():
            bolt = self._action_at("bolt", t) * 1e3
            recoil = self._action_at("recoil", t) * 1e3
            speed = (interp(a.time, a.bolt_velocity, t) + interp(a.time, a.recoil_velocity, t)) * 1e3   # mm/s
            breech = self._breech
            # An autoloader that takes the case away does it later (its event), out of its hatch, trapdoor or catcher.
            taken = self._al_eject_time() is not None
            if breech == "wedge":
                # The extractors flick the case (or a combustible case's stub) straight back out of the breech,
                # down into the bag; without the evacuator sweeping the bore, fumes come out after it.
                out = nz(a.case_speed, 2) * 1e3
                if not taken:
                    self.ejected.append(Obj(kind="spent", pos=[-recoil, 0, 0], vel=[-out, -0.08 * out, 0], spin=0,
                                            spinRate=0, tumble=0, tumbleRate=-1.5, age=0))
                evac = self.shot.result.evacuator
                if not (evac is not None and evac.clear):
                    self.wisps.append(Obj(age=0, gun=self._gun_matrix()))
            elif breech == "chain":
                # A chain gun throws its cases forwards and down, out of the bottom of the receiver.
                self.ejected.append(Obj(kind="spent", pos=[-bolt - recoil, -0.5 * self.layout.boltR, 0],
                                        vel=[2200 + 0.3 * speed, -1500, 150], spin=0, spinRate=-8, tumble=0,
                                        tumbleRate=6, age=0))
            else:
                self.ejected.append(Obj(kind="spent", pos=[-bolt - recoil, 0, 0],
                                        vel=[-0.5 * speed, 1500 + 0.05 * speed, 2600 + 0.15 * speed],
                                        spin=0, spinRate=-40, tumble=0, tumbleRate=18, age=0))
            if not taken:
                self.chamber = None

        for i, t0 in enumerate(self._shot_times):
            k = i + 1
            if k > 1:
                once(f"fire{k}", t0, chamber_spent)
            once(f"eject{k}", self._event_time("case ejected", k), eject_case)
            once(f"battery{k}", self._event_time("back in battery", k), battery_live)
        # Each round stripped leaves the magazine (a belt sheds its link); a jam wedges it.
        for i, e in enumerate(a.events):
            if e.name == "strips the next round":
                def strip_round(e=e):
                    self.mag = nz(e.rounds, max(self.mag - 1, 0))
                    if self.layout.feed.belt:
                        self._shed_link()
                once(f"strip{i}", e.time, strip_round)
            elif e.name == "jams":
                def jam_wedge(e=e):
                    self.chamber = "jammed"
                    self.jam = nz(a.jam.jam if a.jam is not None else None, "jam")
                once(f"jam{i}", e.time, jam_wedge)
        end = a.time[-1]

        def end_action():
            feed = a.feed
            self.beltAdv = _last(feed) if (feed is not None and len(feed)) else 0
            if a.held_open or a.jam:
                travel = a.bolt[-1] * 1e3
                self.stuck = Obj(travel=travel, round=self._feeding_round(travel) if a.jam else None)
            elif a.kind == "sliding_wedge" and a.open_time is not None:
                # The breech is held open on the extractors for the loader.
                self.stuck = Obj(travel=a.bolt[-1] * 1e3, round=None, open=True)
                if self._al_eject_time() is None:
                    self.chamber = None

        once("end", end, end_action)
        # A tank gun's autoloader carries on from here, on the same clock.
        al = a.autoloader
        if al is not None and self.layout.autoloader is not None:
            if s.alEvents is None:
                s.alEvents = set()
            self._al_events(al, t, s.alEvents)
            once("alEnd", al.end, lambda: self._al_finish(al.loaded))

    def _shed_link(self):
        """An empty link falls out of the right of the feed tray."""
        F = self.layout.feed
        x, y, z = F.ejectLink()
        recoil = self._action_at("recoil", self.tSim) * 1e3
        self.ejected.append(Obj(kind="link", pos=[x - recoil, y, z], vel=[0, 200, 900], spin=0, spinRate=0,
                                tumble=0, tumbleRate=8, age=0))

    # ---------- the belt ----------

    def _reload_times(self):
        """When a reload swaps the ammunition, and when it is over (display s)."""
        B = BELT_RELOAD
        if self.layout.feed.belt:
            return Obj(swap=B.open, end=B.open + B.lay + B.close)
        if self._by_hand or self.layout.autoloader is not None:
            return Obj(swap=RACK_RELOAD / 2, end=RACK_RELOAD)
        return Obj(swap=RELOAD.out, end=RELOAD.out + RELOAD.in_)

    def _cover_angle(self):
        """How far the top cover is swung up (rad): open while a belt is changed."""
        r = self.reload
        B = BELT_RELOAD
        if r is None or not self.layout.feed.belt:
            return 0
        if r.t < B.open:
            return COVER_OPEN * smooth(r.t / B.open)
        if r.t < B.open + B.lay:
            return COVER_OPEN
        return COVER_OPEN * (1 - smooth((r.t - B.open - B.lay) / B.close))

    def _lay_offset(self):
        """How far short of the feed position (mm) the new belt's end is, as it is laid in across the tray."""
        r = self.reload
        B = BELT_RELOAD
        F = self.layout.feed
        if r is None or not r.swapped or not F.belt:
            return 0
        return (F.trayLen + HAND_IN) * (1 - smooth((r.t - B.open) / (0.85 * B.lay)))

    def _belt_slot(self, i, adv, lay, idle=False):
        """Link i of the belt (0 at the feed position): whether it is held (in the tray, or in the hand) and where, in the
        gun's frame. A dual feed's idle belt waits on the other side, its first round a link out from the feed position."""
        F = self.layout.feed
        if idle:
            u = (i + 1) * F.pitch
            return Obj(pin=u <= F.trayLen + 1e-6, local=F.point(u, -F.feedSide))
        u = (i - adv) * F.pitch + lay
        return Obj(pin=u <= F.trayLen + 1e-6 or (lay > 0 and i == 0), local=F.point(u))

    def _new_belt(self, idle=False):
        """A belt as it is put in: its held links in place, the rest hanging from the last of them to the ground and lying along it."""
        F = self.layout.feed
        M = self._gun_matrix()
        adv = self._feed_state().adv
        lay = self._lay_offset()
        side = -F.feedSide if idle else F.feedSide
        count = F.capacity if idle else self.mag + 1
        nodes = []
        for i in range(count):
            s = self._belt_slot(i, adv, lay, idle)
            if s.pin or not nodes:
                p = apply(M, s.local)
            else:
                x, y, z = nodes[i - 1].p
                drop = y - F.rest
                if drop >= F.pitch:
                    p = [x, y - F.pitch, z]
                elif drop > 0:
                    p = [x, F.rest, z + side * math.sqrt(F.pitch ** 2 - drop ** 2)]
                else:
                    p = [x, F.rest, z + side * F.pitch]
            nodes.append(Obj(p=p, q=list(p), pin=s.pin, local=s.local, round=idle or i > 0))
        return Obj(nodes=nodes, h=0, idle=idle)

    def _belt_sync(self):
        """Keep the chain to the rounds in the belt: a stripped link leaves it (it is shed), a new belt replaces it."""
        n = self.mag + 1
        if self.belt is None or len(self.belt.nodes) < n:
            self.belt = self._new_belt()
        while len(self.belt.nodes) > n:
            self.belt.nodes.pop(0)
        sides = self.layout.feed.sides
        if sides is not None and len(sides) > 1 and self.idleBelt is None:
            self.idleBelt = self._new_belt(True)

    @property
    def _belts(self):
        """Every belt's chain: the feeding one, a dual feed's idle one, and old ones falling away."""
        return [self.belt, *([self.idleBelt] if self.idleBelt is not None else []), *self.dropped]

    def _drop_belt(self):
        """What is left of the old belt is pulled out to the left and dropped."""
        b = self.belt
        h = BELT_STEP
        self.belt = None
        if b is None:
            return
        side = nz(self.layout.feed.feedSide, -1)
        for n in b.nodes:
            n.pin = False
            n.q = [n.p[0], n.p[1] - 250 * h, n.p[2] - side * 700 * h]     # up and out to its side
        self.dropped.append(Obj(nodes=b.nodes, h=h, age=0))

    def _step_belt(self, dt):
        """Swing the belt (and any old one falling away) on through dt s."""
        self._belt_sync()
        M = self._gun_matrix()
        adv = self._feed_state().adv
        lay = self._lay_offset()
        for belt in [self.belt, self.idleBelt]:
            if belt is None:
                continue
            # Held links are the first ones, so the walk stops at the first that neither is nor was held.
            for i, n in enumerate(belt.nodes):
                s = self._belt_slot(i, adv, lay, belt.idle)
                if s.pin:
                    to = apply(M, s.local)
                    if not n.pin or abs(to[0] - n.p[0]) + abs(to[1] - n.p[1]) + abs(to[2] - n.p[2]) > 1e-6:
                        belt.resting = False
                    n.pin = True
                    n.local = s.local
                    n.from_ = list(n.p)
                    n.to = to
                elif n.pin:
                    belt.resting = False
                    n.pin = False
                    n.to = None
                else:
                    break
        for c in self.dropped:
            c.age += dt
        self.dropped = [c for c in self.dropped if c.age < BELT_DROPPED]
        if dt <= 0:
            return
        # The same step whenever a frame is long enough for one. A step that wandered with the frame time would keep a
        # hanging chain shaking for ever, because how far it hangs stretched depends on the step.
        if dt >= BELT_STEP:
            self.beltTime += dt
            steps = min(int(self.beltTime / BELT_STEP), 40)
            self.beltTime = 0 if steps == 40 else self.beltTime - steps * BELT_STEP
            h = BELT_STEP
        else:
            steps, h = 1, dt
        F = self.layout.feed
        fastest = 0
        for c in self._belts:
            if c.resting:
                continue
            speed = _run_chain(c, h, steps, F.pitch, F.rest)
            fastest = max(fastest, speed)
            c.resting = speed <= 1 and c.age is None
        self.beltMoving = fastest > 1 or len(self.dropped) > 0

    def _link_frame(self, nodes, i, gun_at):
        """A free link's frame: its rounds lie along the gun's bore as near as the belt's run across them lets them."""
        a = nodes[max(i - 1, 0)].p
        b = nodes[min(i + 1, len(nodes) - 1)].p
        p = nodes[i].p
        Z = [a[0] - b[0], a[1] - b[1], a[2] - b[2]]          # the belt runs on along -z
        zl = math.hypot(*Z)
        Z = [v / zl for v in Z] if zl > 1e-6 else [0, 0, 1]
        X = [gun_at[0], gun_at[1], gun_at[2]]
        xz = X[0] * Z[0] + X[1] * Z[1] + X[2] * Z[2]
        X = [v - xz * Z[k] for k, v in enumerate(X)]
        xl = math.hypot(*X)
        X = [v / xl for v in X] if xl > 1e-6 else [1, 0, 0]
        Y = [Z[1] * X[2] - Z[2] * X[1], Z[2] * X[0] - Z[0] * X[2], Z[0] * X[1] - Z[1] * X[0]]
        return np.array([*X, 0, *Y, 0, *Z, 0, *p, 1], dtype=np.float64)

    def _feeding_round(self, travel):
        """The round the bolt is driving into the chamber, the bolt `travel` mm back: it tips up the ramp from the feed angle."""
        L = self.layout
        g = L.feed.geo
        feed_at = L.oal + 3
        p = clamp((feed_at - travel) / feed_at, 0, 1)
        return Obj(kind="live", x=-travel + 0.5, y=g.drop * (1 - smooth(p / 0.55)), angle=g.angle * (1 - smooth(p / 0.75)))

    def _feed_state(self):
        """How far up the magazine spring has lifted the top round (0 under the bolt, 1 at the lips), or a belt's draw."""
        a = self._action
        F = self.layout.feed
        if self.shot is not None and self._auto and self.T >= PIN_FALL and a.feed is not None and len(a.feed):
            v = interp(a.time, a.feed, min(self.tSim, a.time[-1]))
            return Obj(lift=1, adv=v) if F.belt else Obj(lift=v, adv=0)
        if self.cycle is not None:
            lift = 1 if F.belt else (0 if self.cycle.fed else self.cycle.lift)
            return Obj(lift=lift, adv=self.beltAdv)
        stuck_past = (self.stuck is not None and self.stuck.travel is not None
                      and self.stuck.travel > self.layout.oal + 3)
        return Obj(lift=1 if (F.belt or stuck_past) else 0, adv=self.beltAdv)

    def _mag_drop(self):
        """How far the magazine is dropped out of the gun (mm) while it is changed."""
        r = self.reload
        if r is None or self.layout.feed.belt or self.layout.autoloader is not None:
            return 0
        far = nz(self.layout.feed.depth, 0) + 120
        if r.t < RELOAD.out:
            return far * smooth(r.t / RELOAD.out)
        return far * (1 - smooth((r.t - RELOAD.out) / RELOAD.in_))

    def _auto_bolt_pose(self):
        """Bolt pose of an automatic action at the shot's clock."""
        L = self.layout
        a = self._action
        t = self.tSim
        k = self._shot_at(t)
        travel = self._action_at("bolt", t) * 1e3
        # Once the run-out is over, a tank gun's autoloader has the block: it springs shut as the rounds go in.
        al = self._al_shot
        if al is not None and self._breech == "wedge" and t > a.time[-1]:
            travel = a.bolt[-1] * 1e3 * loader_pose(L.autoloader, al, t).block
        # The simulation's own unlock travel and delay ratio, which the parts that follow the bolt use.
        s = a.strokes
        mech = Obj(L.mech, unlock=s.unlock * 1e3,
                   ratio=s.carrier_unlock / s.unlock if s.carrier_unlock else L.mech.ratio)
        pose = self._mech_pose(travel, mech)
        round_ = None
        jammed = bool(a.jam) and a.jam.shot == k
        eject_at = self._al_eject_time()
        if eject_at is None:
            eject_at = self._event_time("case ejected", k)
        if t < eject_at:
            # A sliding wedge drops away from the case, which stays in the chamber until the extractors throw it.
            if self.chamber and self.chamber != "jammed":
                round_ = Obj(kind=self.chamber, x=0 if self._breech == "wedge" else -travel, y=0)
        elif not jammed and t >= self._event_time("back in battery", k):
            round_ = Obj(kind="live", x=0, y=0)
        elif t >= self._event_time("strips the next round", k):
            round_ = self._feeding_round(travel)
        elif self.shot is not None and self.shot.alDone and self.chamber == "live":
            round_ = Obj(kind="live", x=0, y=0)            # the autoloader's round, in the chamber (it is drawn with the autoloader until then)
        return Obj(pose, travel=travel, round=round_)

    def _mech_pose(self, travel, mech=None):
        """Where the parts that follow the bolt are, with the bolt (head) `travel` mm back: a rotating
        bolt's turn, a carrier's travel, a short-recoil barrel's, how far a locking block, rollers or a
        lever have come out of engagement (0 locked, 1 free), and the lever's tilt."""
        if mech is None:
            mech = self.layout.mech
        L = self.layout
        u = mech.unlock
        free = clamp(travel / u, 0, 1) if u > 0 else 0
        out = Obj(angle=0, carrier=travel, barrel=0, lock=0, lever=0)
        if mech.kind in ("gas", "direct_impingement", "chain"):
            out.angle = -LUG_TURN * free
        elif mech.kind in ("roller_delayed", "lever_delayed"):
            # The carrier runs `ratio` times as fast as the head until the delay ends, then keeps its lead.
            out.carrier = mech.ratio * travel if travel < u else travel + (mech.ratio - 1) * u
            out.lock = free
            if L.lever:
                out.lever = math.atan((out.carrier - travel) / L.lever.arm)
        elif mech.kind == "short_recoil":
            out.barrel = min(travel, u)
            out.lock = free
        return out

    def _hammer_angle(self):
        """The hammer's angle back from the firing pin (rad): on the sear until the trigger is pulled,
        falling as the firing pin does, then as the action simulation has it."""
        hammer = self.layout.hammer
        sear = nz(hammer.sear if hammer is not None else None, 0)
        a = self._action
        if self.cycle is not None and self.cycle.cock:
            return sear * smooth(min(self.cycle.t / self._cock_time, 1))
        # A revolver's hammer rests down on the chamber it fired, until it is cocked again; so does a
        # double-action-only hammer, which nothing leaves cocked.
        hand = self.layout.hand
        down = (self.cyl is not None and not self.cyl.cocked) or (
            hand is not None and hand.trigger.type == "double_action_only")
        if self.shot is None:
            return 0 if down else sear
        if self.T < PIN_FALL:
            return sear * (1 - self.pin)
        if not (a is not None and a.hammer):
            return 0
        return interp(a.time, a.hammer, min(self.tSim, a.time[-1]))

    def _trigger_travel(self):
        """How far a handgun's trigger is pulled (mm): held through each shot's pull until just after it fires. A
        double-action pull draws it back as the hammer comes; before a thumb-cocked shot it is only pressed at the end."""
        H = self.layout.hand
        if H is None:
            return 0
        T = H.trigger
        double = T.type == "double_action_only" or (self.cyl is not None and T.type == "double_action")
        full = T.da if double else T.travel
        if self.cycle is not None and self.cycle.cock:
            return 0 if T.type == "single_action" else full * smooth(min(self.cycle.t / self._cock_time, 1))
        s = self.shot
        if s is None:
            return 0
        if self.T < PIN_FALL:
            return full
        a = self._action
        t = self.tSim
        times = self._shot_times
        if a is None:
            return full if t < 0.06 else 0
        for k in range(1, len(times) + 1):
            t0 = times[k - 1]
            if k == 1:
                if t <= t0 + 0.06:
                    return full
                continue
            p = next((e for e in a.events
                      if e.shot == k - 1 and e.name in ("trigger pulled", "hammer cocked by the thumb")), None)
            if p is None or t < p.time or t > t0 + 0.06:
                continue
            r = next((e for e in a.events
                      if e.shot == k - 1 and e.name in ("hammer released", "striker released")), None)
            if r is None:
                r = p
            if t >= r.time:
                return full
            return 0 if p.name == "hammer cocked by the thumb" else full * smooth((t - p.time) / max(r.time - p.time, 1e-6))
        return 0

    @property
    def animating(self):
        return bool(self.shot or self.cycle or self.reload or len(self.ejected) or len(self.wisps) or self.beltMoving)

    def _bolt_pose(self):
        """Bolt pose: {travel (mm back), angle (rad)} and the round riding on the bolt face."""
        L = self.layout
        c = self.cycle
        # A revolver's rounds are in its cylinder (drawn with it); nothing slides.
        if self.cyl is not None or L.rotary:
            return Obj(self._mech_pose(0), travel=0, round=None)
        # Once the bolt has been worked by hand (or a wedge loaded), it is where that left it, not where the shot did.
        if c is None and self._auto and not (self.shot is not None and self.shot.cycled):
            return self._auto_bolt_pose()
        if c is None:
            # Shut, or stopped short after the shot: held open on an empty magazine, or on a jammed round.
            travel = nz(self.stuck.travel if self.stuck is not None else None, 0)
            if self.stuck is not None:
                round_ = self.stuck.round
            elif self.chamber:
                round_ = Obj(kind=self.chamber, x=0, y=0)
            else:
                round_ = None
            return Obj(self._mech_pose(travel), travel=travel, round=round_)
        if c.loader:
            return self._load_pose()
        if c.autoload:
            # A tank gun's autoloader: the block's drop (1 open .. 0 shut) as its cycle has it; what it rams is drawn with it.
            travel = L.stroke * loader_pose(L.autoloader, c.al, c.t).block
            round_ = Obj(kind="spent", x=0, y=0) if self.chamber == "spent" else None
            return Obj(self._mech_pose(travel), travel=travel, round=round_)
        if c.chain:
            # Turning the chain by hand: the bolt follows the track.
            travel = L.chain.track.at(self._chain_q()).s
            round_ = None
            if not c.ejected and c.round:
                round_ = Obj(kind=c.round, x=-travel, y=0)
            elif c.feeding:
                round_ = Obj(kind="live", x=0, y=0) if c.t >= CHAIN_CYCLE * 0.98 else self._feeding_round(travel)
            return Obj(self._mech_pose(travel), travel=travel, round=round_)
        t = c.t
        t1 = CYCLE.lift
        t2 = t1 + CYCLE.back
        t3 = t2 + CYCLE.pause
        t4 = t3 + CYCLE.forward
        travel = 0
        angle = 0
        round_ = None
        if t < t1:
            angle = -math.pi / 2 * smooth(t / t1)
            travel = c.from_
            round_ = Obj(kind=c.round, x=-travel, y=0) if c.round else None
        elif t < t2:
            angle = -math.pi / 2
            travel = c.from_ + (L.stroke - c.from_) * smooth((t - t1) / CYCLE.back)
            round_ = Obj(kind=c.round, x=-travel, y=0) if (c.round and not c.ejected) else None
        elif t < t3:
            angle = -math.pi / 2
            travel = L.stroke
        elif t < t4 or c.jamAt is not None:
            # The next round is stripped and driven up the ramp into the chamber, unless it wedges.
            angle = -math.pi / 2
            f = min((t - t3) / CYCLE.forward, 1)
            travel = max(nz(c.fwdFrom, L.stroke) * (1 - smooth(f)), nz(c.jamAt, 0))
            if c.feeding:
                round_ = self._feeding_round(travel)
        else:
            angle = -math.pi / 2 * (1 - smooth((t - t4) / CYCLE.lower))
            if c.feeding:
                round_ = Obj(kind="live", x=0, y=0)
        # A self-loader is drawn back by its handle: no lift; its bolt turns (or its parts follow) as it goes.
        if L.mech.kind != "bolt":
            return Obj(self._mech_pose(travel), travel=travel, round=round_)
        return Obj(self._mech_pose(travel), travel=travel, round=round_, angle=angle)

    def _load_pose(self):
        """The loader at a sliding wedge: the block's drop, and the round on its way from the rack into the chamber."""
        L = self.layout
        c = self.cycle
        t = c.t
        open_, fetch, ram, close = LOAD.open, LOAD.fetch, LOAD.ram, LOAD.close
        travel = L.stroke
        round_ = None
        if t < open_:
            travel = L.stroke * smooth(t / open_)
            if c.round:
                round_ = Obj(kind=c.round, x=0, y=0)
        elif t < open_ + fetch:
            if c.feeding:
                round_ = Obj(kind="live", world=self._fetch_matrix(smooth((t - open_) / fetch)))
        elif t < open_ + fetch + ram:
            round_ = Obj(kind="live", x=-(L.oal + LOAD_GAP) * (1 - smooth((t - open_ - fetch) / ram)), y=0)
        else:
            travel = L.stroke * (1 - smooth((t - open_ - fetch - ram) / close))
            round_ = Obj(kind="live", x=0, y=0)
        return Obj(self._mech_pose(travel), travel=travel, round=round_)

    def _projectile_x(self):
        """Projectile base position (mm) of the first shot when it is under way, or null."""
        ps = self._projectiles()
        return ps[0].x if ps else None

    def _projectiles(self):
        """Every fired shot's projectile: {x (mm), inBore}. In the bore x is in the gun's frame."""
        s = self.shot
        if s is None or self.T < 0:
            return []
        L = self.layout
        r = s.result
        out = []
        times = self._shot_times
        for j in range(len(times)):
            t0 = times[j]
            local = self.tSim - t0
            if local < 0:
                break
            # Long gone (a burst of hundreds has most of its rounds far down range).
            if r.left_muzzle and local > r.muzzle_time + max(4000, 60 * L.bore) / (r.muzzle_velocity * 1e3):
                continue
            # Still inside a muzzle device: it moves with the gun, like the gas filling the device.
            in_device = (L.muzzleX + r.muzzle_velocity * (local - r.muzzle_time) * 1e3
                         if (r.left_muzzle and local > r.muzzle_time) else None)
            if in_device is not None and in_device < L.flashX:
                out.append(Obj(x=in_device, inBore=True, j=j, at=self.tSim))
            elif r.left_muzzle and local > r.muzzle_time:
                recoil = self._action_at("recoil", t0 + r.muzzle_time) * 1e3
                x = L.muzzleX - recoil + r.muzzle_velocity * (local - r.muzzle_time) * 1e3
                if x < L.muzzleX + max(4000, 60 * L.bore):
                    out.append(Obj(x=x, inBore=False, j=j, at=t0 + r.muzzle_time))
            else:
                out.append(Obj(x=L.seat + interp(r.time, r.travel, local) * 1e3, inBore=True, j=j, at=self.tSim))
        # A rotary gun's barrels turn as the round goes down them: it is on its own barrel's line.
        if L.rotary:
            for p in out:
                p.y, p.z = rotary_barrel(self, p.j, p.at)
        return out

    def _bore_temps(self, P, local, exit_local):
        """Gas temperatures along the column at a shot's local time, from the fluid model (K), or null when it's cold."""
        # The plume comes from the fluid model; another model's shot is lined up on it at exit.
        tf = local * P.muzzle_time / exit_local if local < exit_local else P.muzzle_time + (local - exit_local)
        ts = P.bore.t
        k = 0
        while k < len(ts) - 2 and ts[k + 1] <= tf:
            k += 1
        w = clamp((tf - ts[k]) / _or(ts[k + 1] - ts[k], 1), 0, 1)
        T_ = P.bore.T
        a = T_[k]
        b = T_[k + 1] if k + 1 < len(T_) else a
        temps = [v + (b[i] - v) * w for i, v in enumerate(a)]
        return temps if max(temps, default=-math.inf) > 700 else None

    def _plume_at(self, P, rise, tau, gT, thick, seed):
        """One shot's plume tau s after its exit, in the gun's frame at exit (gT). Within the solved
        window it's the frames; after it, the last frame (the cloud) carried on as a puff that
        grows as age^(1/4), thins and cools as it takes in air, and rises with its warmth."""
        L = self.layout
        n = len(P.times)
        last = P.times[n - 1]
        c = P.cloud
        # The cloud grows about its own centre, so it spreads back over the barrel as well as forward.
        scale = 1
        height = 0
        if tau < last:
            k = 0
            while k < n - 2 and P.times[k + 1] <= tau:
                k += 1
            frame = k + clamp((tau - P.times[k]) / (P.times[k + 1] - P.times[k]), 0, 1)
            extent = P.extent[min(math.ceil(frame), n - 1)]
        else:
            frame = n   # the cloud layer
            scale = ((c.age + tau - last) / c.age) ** 0.25
            height = interp(rise.t, rise.h, tau - last)
            x0, x1, r = P.extent[n - 1]
            extent = [c.x + (x0 - c.x) * scale, c.x + (x1 - c.x) * scale, r * scale]
        dilute = scale ** -3
        m = chain(translation(0, height, 0), gT)
        cx = L.muzzleX + (extent[0] + extent[1]) / 2
        centre = [m[0] * cx + m[12], m[1] * cx + m[13], m[2] * cx + m[14]]
        return Obj(
            inverse=chain(translation(-L.muzzleX, 0, 0), invert(m)),
            frame=(frame + 0.5) / P.layers, scale=scale, density=thick * dilute, temperature=dilute,
            origin=c.x, seed=seed, smoke=nz(P.smoke, 1),
            bound=[*centre, math.hypot((extent[1] - extent[0]) / 2, extent[2]) + 10],
            # The flash's light: the solved glow, then the cloud's, falling with its temperature.
            glow=(interp(P.times, P.glow, tau) if tau < last
                  else P.glow[n - 1] * math.exp(-WIEN * (1 / (T_AIR * (1 + c.warmth * dilute)) - 1 / (T_AIR * (1 + c.warmth))))),
            glowX=L.muzzleX + (interp(P.times, P.glow_x, tau) if tau < last
                               else c.x + (P.glow_x[n - 1] - c.x) * scale),
            size=max(extent[1] - extent[0], extent[2], 20),
        )

    def _effects(self):
        L = self.layout
        s = self.shot
        bore = L.bore
        state = Obj(smoke=[], fields=[], gas=None, plume=None, light=None, time=0, shocks=[])
        light = None

        # The rifle's model matrix at a sim time (recoil, then pitch about the pivot), and its action on points.
        def gun_at_t(t):
            rc = self._action_at("recoil", t) * 1e3
            pc = self._action_at("pitch", t) + self._load_pitch(t)
            if not rc and not pc:
                return translation(0, 0, 0)
            px, py = L.pivot[0], L.pivot[1]
            return chain(translation(-rc, 0, 0), translation(px, py, 0), rotation_z(pc), translation(-px, -py, 0))

        def at(m, x, y, z):
            return apply(m, [x, y, z])

        # A puff that stays in the air where it was put: its body is centred at `centre`, while its trail
        # runs back to its source on the gun as the gun is now.
        def puff(source, centre):
            d = [v - source[i] for i, v in enumerate(centre)]
            reach = math.hypot(*d)
            return Obj(origin=source, dir=[v / reach for v in d] if reach > 1e-6 else [0, 1, 0], reach=reach)

        gT = self._gun_matrix()
        state.gunModel = gT
        if s is not None and self.T >= PIN_FALL and s.plume is not None:
            r = s.result
            P = s.plume
            times = self._shot_times
            k = self._shot_at(self.tSim)
            local = self.tSim - times[k - 1]
            exit_local = r.muzzle_time if r.left_muzzle else r.time[-1]
            # The gas behind the projectile, then the bore emptying.
            x1 = L.seat + interp(r.time, r.travel, local) * 1e3 if local < exit_local else L.muzzleX
            temps = self._bore_temps(P, local, exit_local) if local >= 0 else None
            if temps is not None:
                state.gas = Obj(x0=L.head, x1=min(x1, L.muzzleX), temps=temps, boreR=L.boreR, caseR=L.caseInnerR,
                                neckX=L.neckX)

            exited = [t0 + exit_local for t0 in times if r.left_muzzle and self.tSim >= t0 + exit_local]
            if exited:
                state.plume = P
                latest = exited[-1]
                state.time = self.tSim - latest
                # The first shot's cloud (thicker for each shot after it) and the latest shot's plume.
                shown = [exited[0], latest] if len(exited) > 1 else [latest]
                for te in shown:
                    thick = 1 if te == latest else math.sqrt(min(len(exited) - 1, 4))
                    # The gas is left in the air where the muzzle was when it came out.
                    state.fields.append(self._plume_at(P, s.rise, self.tSim - te, gun_at_t(te), thick,
                                                       3.1 + te * 1e3))
                f = state.fields[-1]
                gE = gun_at_t(latest)
                g = FLASH_LIGHT * f.glow
                if g > 0.003:
                    light = Obj(position=at(gE, f.glowX, 0, 0), color=[14 * g, 7 * g, 2.6 * g], range=f.size)
                    state.light = Obj(position=light.position, color=[0.6 * g, 0.3 * g, 0.11 * g], range=f.size)
                # What was left in the bore and the device seeps out of the exit afterwards and rises: from the
                # exit as it is now, into a puff that stays above where the muzzle was at exit. A bore evacuator
                # blows its charge, and the bore's fumes with it, out of the muzzle over the time it blows.
                ev = r.evacuator
                age = self.tSim - latest - P.times[-1]
                if ev is not None:
                    tr = Obj(P.trickle, mass=P.trickle.mass + ev.charge,
                             tau=max(P.trickle.tau, (ev.blow_end - r.muzzle_time) / 3))
                else:
                    tr = P.trickle
                if age > 0 and age < SMOKE_LIFE and tr.mass > 0:
                    out = tr.mass * (1 - math.exp(-age / tr.tau))
                    R = _cbrt(3 * out * SEEP_DILUTION / (4 * math.pi * 1.2)) * 1e3 + 1.5 * bore + 15 * age
                    density = out / (4 / 3 * math.pi * (R * 1e-3) ** 3)
                    ex = at(gE, L.muzzleX + tr.x, 0, 0)
                    up = R * 0.5 + 40 * age
                    state.smoke.append(Obj(
                        puff(at(gT, L.muzzleX + tr.x, 0, 0), [ex[0] + 0.35 * up, ex[1] + 0.94 * up, ex[2]]),
                        radius=R,
                        extinction=SMOKE * nz(P.smoke, 1) * density * math.exp(-age / 2.5),
                        rise=0, age=age, group=0, seed=7.7, trail=1,
                    ))
        # A revolver's cylinder gap: the gas that escapes it flashes, then smokes in a puff over the frame, from
        # the moment the bullet's base clears the cylinder. One puff, thickening with each shot of a string.
        gap = s.result.gap if s is not None else None
        C = L.hand.cyl if L.hand is not None else None
        if gap is not None and C is not None and self.T >= PIN_FALL:
            opened = [t0 + gap.t[0] for t0 in self._shot_times]
            opened = [t for t in opened if self.tSim >= t]
            latest = opened[-1] if opened else None
            age = self.tSim - latest if latest is not None else -1
            if age >= 0 and age < SMOKE_LIFE:
                mass = gap.mass * math.sqrt(len(opened)) * (1 - math.exp(-age / 2e-3))
                R = _cbrt(3 * mass * SEEP_DILUTION / (4 * math.pi * 1.2)) * 1e3 + bore + 25 * age
                density = mass / (4 / 3 * math.pi * (R * 1e-3) ** 3)
                x = C.Lc + C.gap / 2
                gE = gun_at_t(latest)
                up = 0.4 * R + 40 * age
                where = at(gE, x, C.top, 0)
                state.smoke.append(Obj(
                    puff(at(gT, x, C.top, 0), [where[0], where[1] + up, where[2]]),
                    radius=R, extinction=SMOKE * density * math.exp(-age / 2.5), rise=0, age=age, group=1,
                    seed=5.3, trail=0.4,
                ))
                if age < GAP_FLASH:
                    g = min(gap.energy / 250, 2.5) * (1 - age / GAP_FLASH)
                    position = at(gE, x, 0, 0)
                    if light is None or g > light.color[0] / 14:
                        light = Obj(position=position, color=[14 * g, 7 * g, 2.6 * g], range=14 * bore)
                        state.light = Obj(position=position, color=[0.6 * g, 0.3 * g, 0.11 * g], range=14 * bore)
        for w in self.wisps:
            r = 1.8 * bore + 14 * w.age
            out = 2 * bore + 40 * w.age
            port = at(w.gun, L.rearX - 4, 0, 0)
            state.smoke.append(Obj(
                puff(at(gT, L.rearX - 4, 0, 0), [port[0] - 0.75 * out, port[1] + 0.55 * out + 20 * w.age * w.age,
                                                 port[2] + 0.37 * out]),
                radius=r,
                extinction=0.55 * math.exp(-w.age / 1.3) * smooth(w.age / 0.15) / r, rise=0,
                age=w.age, group=1, seed=12.4, trail=0.8,
            ))
        # The Mach cones of the latest supersonic projectiles in flight. A cone is the envelope of the sound
        # shed since the muzzle, so it only reaches (distance flown) cos^2 of the Mach angle behind the nose.
        v = nz(s.result.muzzle_velocity if s is not None else None, 0)
        if s is not None and v > SOUND_SPEED:
            tan_mach = SOUND_SPEED / math.sqrt(v * v - SOUND_SPEED * SOUND_SPEED)
            cos2 = 1 - (SOUND_SPEED / v) ** 2
            for p in [q for q in self._projectiles() if not q.inBore][-MAX_SHOCK:]:
                tip = p.x + L.projectileLength
                reach = min(SHOCK_REACH * bore, (tip - L.flashX) * cos2)
                if reach > 0:
                    state.shocks.append(Obj(tip=[tip, nz(p.y, 0), nz(p.z, 0)], tanMach=tan_mach,
                                            length=L.projectileLength, calibre=bore, reach=reach, strength=1))
        # A tracer lights the air round it once it is out of the muzzle: unless the flash is brighter, it is the light.
        tracer = L.round.tracer
        if s is not None and tracer:
            outs = [q for q in self._projectiles() if not q.inBore]
            p = outs[-1] if outs else None
            g = 0.4 if tracer.colour == "dim" else 3
            if p is not None and (light is None or light.color[0] < 14 * 0.1):
                rgb = srgb_to_linear(TRACER_GLOW.get(tracer.colour, TRACER_GLOW["red"]))
                light = Obj(position=[p.x + tracer.x, nz(p.y, 0), nz(p.z, 0)], color=[c * g for c in rgb],
                            range=12 * bore)
        return Obj(state=state, light=light)

    # ---------- camera ----------

    def _camera_goal(self):
        L = self.layout
        rear = min(L.boltRear, L.buttX) - 10
        front = L.muzzleX
        if self.custom is not None:
            rear, front = self.custom.rear - 10, self.custom.front
        goals = Obj(
            # The butt is nearest the default camera, so the frame leans towards it.
            rifle=Obj(x=(rear + front) / 2 - 0.06 * (front - rear), y=-L.recR * 1.5, width=(front - rear) * 1.3),
            breech=Obj(x=(L.portRear - 40 + L.caseLength + 30) / 2, y=-L.recR * 0.3,
                       width=(L.caseLength + 70 - L.portRear) * 1.25),
            muzzle=Obj(x=L.flashX + 24 * L.bore - 0.3 * L.deviceLength, y=0,
                       width=max(95 * L.bore, 260) + L.deviceLength),
            follow=None,
        )
        # A tank gun's autoloader fills the breech's view: from the rammer's chain to the breech, and all it stands on.
        A = L.autoloader
        if A is not None:
            b = A.bounds
            goals.breech = Obj(x=(b.x0 + b.x1) / 2, y=(b.y0 + b.y1) / 2,
                               width=max(b.x1 - b.x0, 1.8 * (b.y1 - b.y0)) * 1.1)
        if L.rotary:
            goals.breech = rotary_camera(L)
        proj_x = self._projectile_x()
        if proj_x is not None:
            goals.follow = Obj(x=min(proj_x + L.projectileLength / 2, L.flashX + 30 * L.bore), y=0,
                               width=max(16 * L.bore, 90))
        else:
            goals.follow = goals.muzzle
        mode = self.cameraMode
        if mode == "auto":
            s = self.shot
            # An automatic action cycles within milliseconds of exit, while the clock is still slow.
            to_breech = RAMP_HOLD if self._auto else CYCLE_DELAY * 0.8
            if self.cycle is not None or (s is not None and self.exitT is not None
                                          and self.tSim - self.exitT > to_breech):
                mode = "breech"
            elif s is not None and self.exitT is not None:
                mode = "muzzle"
            elif s is not None and self.slowMotion > 0 and self.T > PIN_FALL + 0.15 * self.slowMotion:
                mode = "follow"
            elif s is not None or self.pendingShot is not None:
                mode = "breech"
            else:
                mode = "rifle"
        return Obj(goal=goals[mode], mode=mode)

    def _update_camera(self, dt):
        cg = self._camera_goal()
        goal, mode = cg.goal, cg.mode
        if self.cam is None or dt is None:
            self.cam = Obj(goal)
            return False
        k = 1 - math.exp(-(14 if mode == "follow" else 5) * dt)
        c = self.cam
        c.x += (goal.x - c.x) * k
        c.y += (goal.y - c.y) * k
        c.width *= math.exp(math.log(goal.width / c.width) * k)
        return abs(goal.x - c.x) > 0.05 or abs(goal.width / c.width - 1) > 1e-3

    # ---------- input (the canvas's drag and wheel, for the caller to forward) ----------

    def orbit(self, dx, dy):
        """A drag of dx, dy pixels: the view turns (yaw, and pitch clamped short of straight up or down)."""
        self.view.yaw -= dx * 0.008
        self.view.pitch = clamp(self.view.pitch + dy * 0.008, -1.45, 1.45)

    def zoom_by(self, delta):
        """A wheel turn of delta (the wheel event's deltaY): the view zooms, exponentially, within 0.08..6."""
        self.view.zoom = clamp(self.view.zoom * math.exp(delta * 0.001), 0.08, 6)

    # ---------- drawing ----------

    def tick(self, dt):
        """Advance the animation by dt display seconds (at most 0.05 is taken at once). Returns True if
        another frame is wanted."""
        if self.rifle is None:
            return False
        dt = min(dt, 0.05)
        if not self.frozen and self.animating:
            self._step(dt)
        moving = self._update_camera(None if self.frozen else dt)
        return bool((not self.frozen and self.animating) or moving)

    def scene(self, aspect):
        """The frame at this aspect ratio, for the caller to draw: the camera, the items (mesh, model, material,
        clip tuples), the cutaway's clip plane, the point light and the volume effects' state."""
        if self.cam is None:
            self._update_camera(None)
        L = self.layout
        m = self.meshes
        fov = 30 * math.pi / 180
        fov_x = 2 * math.atan(math.tan(fov / 2) * aspect)
        cam = self.cam
        yaw, pitch, zoom = self.view.yaw, self.view.pitch, self.view.zoom
        dist = (cam.width / 2 / math.tan(fov_x / 2) + L.recR) * zoom
        target = [cam.x, cam.y, 0]
        eye = [
            target[0] + dist * math.cos(pitch) * math.sin(yaw),
            target[1] + dist * math.sin(pitch),
            target[2] + dist * math.cos(pitch) * math.cos(yaw),
        ]
        camera = Obj(
            eye=eye,
            view=look_at(eye, target, [0, 1, 0]),
            proj=perspective(fov, aspect, max(dist * 0.02, 0.5), dist * 4 + 6000),
        )

        pose = self._bolt_pose()
        gun_at = self._gun_matrix()           # the whole rifle, recoiling
        wedge = self._breech == "wedge"
        # A sliding wedge drops to open; every other bolt draws back along the bore.
        bolt_at = chain(gun_at, translation(0, -pose.travel, 0) if wedge else translation(-pose.travel, 0, 0))
        pin_back = 0 if ((self.cycle is not None and self.cycle.t > CYCLE.lift * 0.5)
                         or (self._auto and pose.travel > 0.5)) else self.pin
        # A short-recoil barrel recoils on its own; a Browning barrel's breech drops about its bushing as it unlocks.
        tl = L.tilt
        if tl is not None:
            barrel_at = chain(gun_at, translation(-pose.barrel, 0, 0), translation(tl.x, 0, 0),
                              rotation_z(math.atan(tl.drop / tl.x) * pose.lock), translation(-tl.x, 0, 0))
        else:
            barrel_at = chain(gun_at, translation(-pose.barrel, 0, 0))
        H = L.hand
        mount_at = self._mount_matrix()       # a mount's cradle pitches with the gun but doesn't recoil
        still = translation(0, 0, 0)

        def optional(mesh, model, material, clip=False):
            return [item(mesh, model, material, clip)] if mesh is not None else []

        # The magazine drops out while it is changed, along the grip's rake in a handgun.
        drop = self._mag_drop()
        rake = nz(L.feed.rake, 0)
        mag_at = chain(gun_at, translation(-drop * math.sin(rake), -drop * math.cos(rake), 0))
        lv, ck = L.lever, L.crank
        if self.custom is not None:
            items = self.custom.items(self, pose, gun_at, mag_at)
        else:
            items = rotary_parts(self, gun_at, mount_at, MATERIALS) if L.rotary else [
                item(m.steel, gun_at, MATERIALS.steel),
                item(m.furniture, gun_at, MATERIALS.black),
                *optional(m.wood, gun_at, MATERIALS.wood, True),
                *optional(m.barrel, barrel_at, MATERIALS.steel, True),
                *optional(m.paint, gun_at, MATERIALS.paint, True),
                *optional(m.mount, mount_at, MATERIALS.paint, True),
                *optional(m.pedestal, still, MATERIALS.black, True),
                *optional(m.rack, still, MATERIALS.black, True),
                # A sliding wedge's crank turns as the block drops.
                *optional(m.crank, (chain(gun_at, translation(ck.px, ck.py, ck.z), rotation_z(-ck.turn * pose.travel / L.stroke))
                                    if ck is not None else None), MATERIALS.bolt),
                # The bolt stays whole in the cutaway, so it reads clearly inside the cut receiver.
                item(m.bolt, chain(bolt_at, rotation_x(pose.angle)), MATERIALS.bolt, False),
                *optional(m.shroud, bolt_at, MATERIALS.steel),
                # A carrier slides without turning (its bolt head, above, turns in it); a delayed blowback's runs ahead of the head.
                *optional(m.carrier, chain(gun_at, translation(-pose.carrier, 0, 0)), MATERIALS.steel),
                # A short-recoil locking block drops out of the bolt as the barrel stops; rollers come in; a lever tips back.
                *optional(m.lock, chain(barrel_at, translation(0, -pose.lock * nz(L.lockDrop, 0), 0)), MATERIALS.bolt),
                *optional(m.rollerRight, chain(bolt_at, translation(0, 0, -pose.lock * nz(L.rollerIn, 0))), MATERIALS.bolt),
                *optional(m.rollerLeft, chain(bolt_at, translation(0, 0, pose.lock * nz(L.rollerIn, 0))), MATERIALS.bolt),
                *optional(m.lever, (chain(bolt_at, translation(lv.px, lv.py, 0), rotation_z(pose.lever), translation(-lv.px, -lv.py, 0))
                                    if lv is not None else None), MATERIALS.bolt),
                # The hammer turns on its pin in the receiver.
                *optional(m.hammer, (chain(gun_at, translation(L.hammer.px, L.hammer.py, 0), rotation_z(self._hammer_angle()))
                                     if L.hammer is not None else None), MATERIALS.bolt),
                # A wedge's firing pin is in its block.
                item(m.striker, bolt_at if wedge else chain(gun_at, translation(-pose.travel + pin_back * L.pinTravel, 0, 0)),
                     MATERIALS.bolt, False),
                # A pistol's slide, blued or black; a revolver's stainless frame; the trigger as the shooter pulls it.
                *optional(m.slide, bolt_at, MATERIALS.steel if H is not None and H.slideMaterial == "steel" else MATERIALS.black),
                *optional(m.bright, gun_at, MATERIALS.bolt),
                *optional(m.trigger, (chain(gun_at, translation(H.trigger.x - self._trigger_travel(), H.trigger.y, 0))
                                      if H is not None else None), MATERIALS.bolt),
            ]
        # The recoil spring's coils, bunched between the guide rod's head and the slide's plug.
        if H is not None and H.spring is not None and m.coil is not None and self.custom is None:
            S = H.spring
            front = S.x1 - pose.travel
            for k in range(S.n):
                items.append(item(m.coil, chain(gun_at, translation(S.x0 + ((front - S.x0) * (k + 0.5)) / S.n, S.y, 0)),
                                  MATERIALS.steel))
        # A chain gun's chain round its track (the master link carrying the carrier's T-slot), and its sprockets turning.
        if L.chain is not None and m.chainLink is not None and self.custom is None:
            C = L.chain
            tr = C.track
            q = self._chain_q()
            for j in range(C.links):
                p = tr.at(q + (j * tr.perimeter) / C.links)
                items.append(item(m.chainLink if j else m.masterLink,
                                  chain(gun_at, translation(C.xFront - p.x, C.yC + p.y, C.z), rotation_z(math.pi - p.angle)),
                                  MATERIALS.steel if j else MATERIALS.bolt))
            for x, y in C.corners:
                items.append(item(m.sprocket, chain(gun_at, translation(x, y, C.z), rotation_z(q / tr.radius)), MATERIALS.steel))
        R = L.round
        proj_material = projectile_material(R, MATERIALS.projectile)
        sabot_mat = sabot_material(R.sabotMaterial, MATERIALS.sabot)
        fill_mats = [(f.mesh, part_material(f.material)) for f in nz(R.fills, [])]
        glow = tracer_glow(R.tracer.colour) if (R.tracer is not None and m.tracerGlow is not None) else None

        # lit: a fired projectile, its tracer (if any) burning.
        def add_projectile(model, clip, sabot=True, lit=False):
            items.append(item(m.projectile, model, proj_material, clip))
            if m.core is not None:
                items.append(item(m.core, model, CORE_MATERIALS[L.coreMaterial], clip))
            for mesh, material in fill_mats:
                if m[mesh] is not None:
                    items.append(item(m[mesh], model, material, clip))
            if m.fins is not None:
                items.append(item(m.fins, model, MATERIALS.fins, clip))
            if sabot:
                for k in range(R.petals):
                    items.append(item(m[f"sabot{k}"], model, sabot_mat, clip))
            if lit and glow is not None:
                items.append(item(m.tracerGlow, model, glow, False))

        steel_case = R.caseMetal == "steel"

        def add_round(kind, model):
            if kind == "spent":
                case_material = MATERIALS.spentSteel if steel_case else MATERIALS.spent
            else:
                case_material = MATERIALS.steelCase if steel_case else MATERIALS.case
            items.append(item(m.case, model, case_material))
            items.append(item(m.primer, model, MATERIALS.primer))
            if kind == "live":
                # A combustible case's felt body burns with the charge: a spent one is only its stub.
                if m.caseBody is not None:
                    items.append(item(m.caseBody, model, MATERIALS.felt))
                add_projectile(chain(model, translation(L.seat, 0, 0)), True)

        if L.rotary:
            rotary_draw(self, items, add_round, gun_at, MATERIALS)
        if pose.round is not None:
            add_round(pose.round.kind,
                      pose.round.world if pose.round.world is not None
                      else chain(gun_at, translation(pose.round.x, pose.round.y, 0), rotation_z(nz(pose.round.angle, 0))))
        if L.autoloader is not None and self.alS is not None:
            # A tank gun's autoloader, fixed in the turret, with the rounds it holds (a two-piece round's projectile and charge
            # apart) and the ones the rammer has taken, which are the gun's.
            clock = self._al
            A = L.autoloader
            clock_al = clock.al if clock is not None else None
            clock_t = nz(clock.t if clock is not None else None, 0)
            view = loader_draw(A, self.alS, loader_pose(A, clock_al, clock_t), self._turret_matrix(), gun_at)
            for p in view.parts:
                if m[p.mesh] is not None:
                    items.append(item(m[p.mesh], p.model, MATERIALS[p.material], True))
            for q in view.pieces:
                if q.kind == "projectile":
                    add_projectile(q.model, True)
                elif q.kind == "charge":
                    items.append(item(m.case, q.model, MATERIALS.steelCase if steel_case else MATERIALS.case))
                    items.append(item(m.primer, q.model, MATERIALS.primer))
                    if m.caseBody is not None:
                        items.append(item(m.caseBody, q.model, MATERIALS.felt))
                else:
                    add_round("live", q.model)
        if self.cyl is not None and m.cylinder is not None:
            # The cylinder on its axis (out on its crane while a double action is reloaded), turned as far as the hand
            # has taken it, with what is in each chamber; the ejector star and rod, the crane, a single action's gate.
            C = H.cyl
            cp = self._cyl_pose()
            mats = self._cyl_matrix(cp, gun_at)
            axis, cyl = mats.axis, mats.cyl
            finish = MATERIALS.bolt if H.finish == "bright" else MATERIALS.steel
            items.append(item(m.cylinder, cyl, finish))
            if m.star is not None:
                items.append(item(m.star, chain(cyl, translation(-cp.star, 0, 0)), finish))
            if m.crane is not None:
                items.append(item(m.crane, axis, finish))
            if m.ejector is not None:
                items.append(item(m.ejector, chain(axis, translation(-cp.star, 0, 0)), finish))
            if m.gate is not None and C.gate is not None:
                items.append(item(m.gate, chain(gun_at, translation(C.gate.x, C.gate.y, C.gate.z), rotation_x(GATE_SWING * cp.gate)),
                                  MATERIALS.steel))
            if m.ejectorRod is not None and C.rod is not None:
                items.append(item(m.ejectorRod, chain(gun_at, translation(C.rod.x0 - cp.rod * (C.rod.x0 - 1), C.rod.y, C.rod.z)),
                                  MATERIALS.bolt))
            for k, kind in enumerate(self.cyl.state):
                moved = cp.round[k]
                incoming = k in cp.incoming
                if not kind and not incoming:
                    continue
                dx = nz(moved.dx if moved is not None else None, 0) - cp.star
                dr = nz(moved.dr if moved is not None else None, 0)
                add_round("live" if incoming else kind, self._chamber_matrix(cyl, k, dx, dr))
        # The magazine, its follower and
        # the rounds left in it; a loader's ready rack, which stays put; or the belt.
        F = L.feed
        feed_state = self._feed_state()
        if m.magazine is not None and self.custom is None:
            items.append(item(m.magazine, mag_at, MATERIALS.black))
        if m.magFollower is not None and self.custom is None:
            items.append(item(m.magFollower, chain(mag_at, F.follower(self.mag, feed_state.lift)), MATERIALS.black))
        if F.rackStatic:
            for e in F.rounds(self.mag):
                add_round("live", e.m)
        elif not F.belt:
            held = F.rounds(self.mag, feed_state.lift)
            # A model's magazine isn't quite the shape of the simulated one: only the rounds at its lips are sure to be inside it.
            for e in held[:2] if self.custom is not None else held:
                add_round("live", chain(mag_at, e.m))
        else:
            # The cover (swung up for a new belt) carries the feed lever and slide; the belt lies on the ground beside the gun.
            # A chain gun's feeder is driven off its chain rather than a cam on the carrier.
            frac = feed_state.adv if L.chain is not None else F.camFrac(pose.carrier)
            cover_at = chain(gun_at, F.coverAt(self._cover_angle()))
            items.append(item(m.cover, cover_at, MATERIALS.black))
            items.append(item(m.feedSlide, chain(cover_at, F.slide(frac)), MATERIALS.bolt))
            items.append(item(m.feedLever, chain(cover_at, F.lever(frac)), MATERIALS.bolt))
            items.append(item(m.ground, translation(0, 0, 0), MATERIALS.ground, False))
            self._belt_sync()
            # The round drawn to the feed position is held at the feed angle, ready for the bolt.
            tilt = F.geo.angle if feed_state.adv >= 1 else 0
            for c in self._belts:
                for i, n in enumerate(c.nodes):
                    if n.pin:
                        model = chain(gun_at, translation(*n.local), rotation_z(tilt if (c is self.belt and i == 1) else 0))
                    else:
                        model = self._link_frame(c.nodes, i, gun_at)
                    items.append(item(m.link, model, MATERIALS.steel))
                    if n.round:
                        add_round("live", model)
        for e in self.ejected:
            if e.kind == "link":
                items.append(item(m.link, chain(translation(*e.pos), rotation_x(e.tumble)), MATERIALS.steel))
                continue
            half = L.caseLength / 2
            add_round(e.kind, chain(translation(*e.pos), translation(half, 0, 0), rotation_y(e.spin), rotation_z(e.tumble),
                                    translation(-half, 0, 0)))
        # Fired projectiles are drawn on their own, whole even in the cutaway; in the bore they move with the gun.
        # An APFSDS's sabot is stripped off at the muzzle: its petals fly apart and fall behind the rod.
        if self.shot is not None:
            for p in self._projectiles():
                add_projectile(chain(gun_at, translation(p.x, nz(p.y, 0), nz(p.z, 0))) if p.inBore
                               else translation(p.x, nz(p.y, 0), nz(p.z, 0)),
                               False, p.inBore, not p.inBore)
            if R.subCalibre:
                for model in self._petals():
                    for k in range(R.petals):
                        items.append(item(m[f"sabot{k}"], model[k], sabot_mat, False))

        dy = eye[1] - target[1]
        dz = eye[2] - target[2]
        n = _or(math.hypot(dy, dz), 1)
        clip_plane = [0, dy / n, dz / n, 0] if self.cutaway else None
        fx = self._effects()
        return Obj(camera=camera, items=items, clipPlane=clip_plane, pointLight=fx.light, effects=fx.state,
                   target=target, dist=dist)

    def hud(self):
        """The readout as text: a title (the phase of the shot, or what the action is doing with nothing fired) and
        rows of (label, value)."""
        s = self.shot
        L = self.layout
        F = L.feed
        if L.rotary:
            where = f"in the {F.label}"
        elif F.rackStatic:
            where = "in the ready rack"
        elif F.sides is not None and len(F.sides) > 1:
            where = "in the right belt" if _pos(F.feedSide) else "in the left belt"
        elif F.belt:
            where = "in the belt"
        elif L.autoloader is not None:
            where = f"in the {L.autoloader.label}"
        else:
            where = "in the magazine"
        if L.rotary:
            ammo = ("rounds", f"{self.mag} / {F.capacity} {where}")
        elif self.cyl is not None:
            ammo = ("rounds", f"{self._live_count()} / {len(self.cyl.state)} live in the cylinder")
        else:
            ammo = ("rounds", f"{1 if self.chamber == 'live' else 0} + {self.mag} / {F.capacity} {where}")
        c = self.cycle
        pistol = L.hand is not None and self.cyl is None
        thumb = L.hand is not None and L.hand.trigger.type == "single_action"
        if c is not None and c.loader:
            working = ("Loader opens the breech" if c.t < LOAD.open
                       else "Loader takes a round from the rack" if c.t < LOAD.open + LOAD.fetch
                       else "Loader rams the round" if c.t < LOAD.open + LOAD.fetch + LOAD.ram
                       else "The block springs shut")
        elif c is not None and c.autoload:
            working = self._al_stage(c.al, c.t)
        elif c is not None and c.chain:
            working = "Turning the chain by hand"
        elif c is not None and c.cock:
            working = ("Thumbing the hammer back: the cylinder turns" if thumb
                       else "Double-action pull: the hammer comes back, the cylinder turns")
        elif pistol:
            working = "Racking the slide"
        else:
            working = "Working the bolt"
        if s is None:
            def belt():
                t = self.reload.t
                if t < BELT_RELOAD.open:
                    return "Opening the top cover"
                if t < BELT_RELOAD.open + BELT_RELOAD.lay:
                    return "Laying in a new belt"
                return "Closing the top cover"

            def cylinder():
                steps = self.reload.steps
                st = steps[min(self.reload.step, len(steps) - 1)].name
                gate = L.hand.cyl.loading == "gate"
                return {"open": "Opening the loading gate" if gate else "Swinging out the cylinder",
                        "eject": "Ejecting the fired cases",
                        "load": "Loading a round" if gate else "Speedloader in",
                        "turn": "Turning the next chamber to the gate",
                        "close": "Closing the gate" if gate else "Closing the cylinder"}.get(st)

            if self.reload is not None:
                if self.reload.cylinder:
                    what = cylinder()
                elif F.belt:
                    what = belt()
                elif F.rackStatic:
                    what = "Restocking the ready rack"
                elif L.autoloader is not None:
                    what = "Restocking the autoloader"
                elif L.rotary:
                    what = "Loading a fresh " + F.label
                else:
                    what = "Changing the magazine"
            elif c is not None:
                what = working
            elif self.cyl is not None:
                if self.chamber == "live":
                    what = "Cocked: a round under the hammer"
                elif self._live_count():
                    what = "Hammer down: the next pull turns a round up"
                else:
                    what = "Empty: reload the cylinder"
            elif self.chamber == "jammed":
                what = f"Jammed ({nz(self.jam, 'feed')}): {'rack the slide' if pistol else 'work the bolt'} to clear it"
            elif self.chamber == "live":
                what = "Ready: round chambered"
            elif self.chamber == "spent":
                what = "Spent case in the chamber"
            elif self.stuck is not None and self.stuck.open:
                what = "Breech open: ready to load"
            elif self.stuck is not None:
                what = "Empty: slide locked back" if pistol else "Empty: bolt held open"
            elif self.mag == 0:
                what = "Empty"
            else:
                what = "Chamber empty"
            return Obj(title=what, rows=[ammo])
        r = s.result
        if self.T < PIN_FALL:
            phase = "Firing pin falls"
        elif self.exitT is None:
            phase = "Ignition" if self.tSim < 0.05 * r.muzzle_time else "Projectile in the bore"
        elif not s.exited:
            phase = "Projectile stuck in the bore"
        elif self.tSim - self.exitT < 0.003:
            phase = "Muzzle exit: flash" if s.plume is not None else "Muzzle exit (flash not solved)"
        elif self._auto:
            a = self._action
            def label(e):
                if e.name == "fires":
                    return f"Shot {e.shot} fires"
                return e.name[0].upper() + e.name[1:]

            # The latest step of the cycle; the first shot's firing is the flash above.
            steps = [e for e in a.events if e.time <= self.tSim and not (e.name == "fires" and e.shot == 1)]
            last = steps[-1] if steps else None
            done = self.tSim > a.time[-1]
            breech = self._breech
            if self.cycle is not None:
                if breech == "bolt":
                    phase = "Clearing: racking the slide" if pistol else "Clearing: working the bolt by hand"
                else:
                    phase = working
            elif s.cycled:
                phase = "Smoke · loaded by hand" if self.chamber == "live" else "Smoke"
            else:
                alt = self._al_text()
                if alt is not None:
                    phase = alt
                elif last is not None and not done:
                    phase = label(last)
                elif last is None and not done:
                    if breech == "wedge":
                        phase = "Recoiling"
                    elif breech == "chain":
                        phase = "The chain carries the bolt on"
                    elif breech == "revolver":
                        phase = "Recoiling"
                    elif pistol and L.mech.kind == "short_recoil":
                        phase = "Barrel and slide recoil locked together"
                    else:
                        phase = "Gas drives the piston"
                elif a.status == "cycled":
                    phase = "Smoke · reloaded"
                elif a.status == "fired":
                    phase = "Smoke"
                elif a.status == "breech opened":
                    phase = "Smoke · breech open"
                else:
                    phase = f"Smoke · {a.status}"
        else:
            phase = working if self.cycle is not None else "Smoke"
        if L.rotary:
            phase = rotary_phase(self, phase)
        if self.rate >= 0.999:
            slow = "real time"
        elif self.rate > 0:
            slow = f"{math.floor(1 / self.rate + 0.5):,}× slower"     # Math.round(...).toLocaleString()
        else:
            slow = ""
        t = min(self.tSim, r.time[-1])
        in_bore = self.exitT is None
        travel = interp(r.time, r.travel, t) * 1e3 if in_bore else None
        v = interp(r.time, r.velocity, t) if in_bore else r.muzzle_velocity
        pb = interp(r.time, r.breech_pressure, t) / 1e6
        pbase = interp(r.time, r.base_pressure, t) / 1e6
        tms = self.tSim * 1e3
        rows = [
            ("t", f"{to_fixed(tms, 3)} ms" if tms < 100 else f"{to_fixed(tms / 1e3, 2)} s"),
            ("speed", slow),
        ]
        if in_bore:
            rows.extend([("travel", f"{to_fixed(travel, 1)} mm"), ("velocity", f"{to_fixed(v, 0)} m/s"),
                         ("breech", f"{to_fixed(pb, 1)} MPa"), ("base", f"{to_fixed(pbase, 1)} MPa")])
        elif s.exited:
            rows.extend([("muzzle velocity", f"{to_fixed(r.muzzle_velocity, 0)} m/s"),
                         ("exit pressure", f"{to_fixed(s.exitPressure / 1e6, 1)} MPa")])
            if s.plume is not None:
                rows.extend([("afterburning", f"{to_fixed(s.plume.afterburn / 1e3, 1)} kJ"),
                             ("hottest gas", f"{to_fixed(s.plume.peak_temperature, 0)} K")])
                if nz(s.plume.smoke, 1) > 1.005:
                    rows.append(("smoke (suppressant)", f"×{to_fixed(s.plume.smoke, 1)}"))
        if self._action is not None and self.T >= PIN_FALL:
            recoil = self._gun_pose().recoil
            pitch = self._action_at("pitch", self.tSim)
            vel = self._action_at("recoil_velocity", self.tSim)
            rows.extend([("recoil", f"{to_fixed(recoil, 1)} mm at {to_fixed(vel, 2)} m/s"),
                         ("muzzle rise", f"{to_fixed(pitch * 180 / math.pi, 2)}°")])
            if self._auto and not s.cycled and self.cyl is None and not L.rotary:
                bolt = self._action_at("bolt", self.tSim) * 1e3
                bv = self._action_at("bolt_velocity", self.tSim)
                # A sliding wedge's block drops (and is open, or shut) rather than going back and forward.
                if self._breech == "wedge":
                    rows.append(("breech block", f"{to_fixed(bolt, 0)} mm down at {to_fixed(abs(bv), 2)} m/s"))
                else:
                    rows.append(("slide" if pistol else "bolt",
                                 f"{to_fixed(bolt, 0)} mm, {'back' if bv >= 0 else 'forward'} at {to_fixed(abs(bv), 1)} m/s"))
        rows.append(ammo)
        if L.rotary:
            rows.extend(rotary_rows(self))
        if len(self._shot_times) > 1 and self.T >= PIN_FALL:
            rows.insert(0, ("shot", f"{self._shot_at(self.tSim)} of {len(self._shot_times)}"))
        return Obj(title=phase, rows=rows)
