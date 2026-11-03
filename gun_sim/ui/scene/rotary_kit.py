"""Shared geometry and helpers for rotary guns (rotary.py and the styles in rotary_styles/).

Units are millimetres, in the gun's frame as gun.py has it: x along the bore towards the muzzle
with x = 0 at the case head of a chambered round (the bolt face when the bolt is shut), y up, z to
the right. The firing station is on the bore line (y = 0, z = 0). The rotor's axis runs along x
at y = -R (geo.axisY), z = 0, R being the cluster radius.

Station angles. A station's angle theta (rad) is measured from the firing position (the top) in
the direction the rotor turns, which is counter-clockwise seen from behind the gun. In the gun's
frame the station is at (y, z) = (axisY + R cos theta, -R sin theta): theta = 90 deg is on the
LEFT side (z < 0), 180 deg at the bottom, 270 deg on the right. A lathe's own angle, measured from
+y towards +z, is the negative of theta.

ROTOR FRAME. Parts that turn with the rotor are modelled with the rotor's axis as the x axis through
the origin (so station 0 is at (y, z) = (R, 0), station k at (R cos(2 pi k / K), -R sin(2 pi k / K))).
range_view.py turns them by the rotor's angle. Every other part is modelled in the gun's frame.

A "part" is either mesh data or a (mesh, matrix) pair, as meshops.py merge() takes.
"""

from __future__ import annotations

import math

from .jsobj import Obj, clamp, nz
from .lathe import lathe
from .mat4 import chain, rotation_x, rotation_y, rotation_z, translation
from .meshops import merge
from .shapes import box, rod_profile, tube_profile

MM = 1e3
TAU = 2 * math.pi
DEG = math.pi / 180
# As gun_sim/rotary.py: the cam's legs (degrees from the firing position).
EXTRACT_END, REAR_DWELL, LOCK_IN = 180 * DEG, 30 * DEG, 30 * DEG


def cam_angles(dwell_deg):
    """The cam's angles (rad) for a dwell angle in degrees, as rotary.py cam_angles()."""
    dwell = dwell_deg * DEG
    extract = EXTRACT_END
    rear = extract + REAR_DWELL
    lock = TAU - LOCK_IN
    return Obj(dwell=dwell, extract=extract, rear=rear, lock=lock, feed=(extract + rear) / 2)


def cam_travel(theta, ang, stroke):
    """A bolt's travel back from battery at angle theta, in the units of `stroke` (rotary.py cam())."""
    theta = math.fmod(math.fmod(theta, TAU) + TAU, TAU)
    a, e, r, l = ang.dwell, ang.extract, ang.rear, ang.lock
    if theta < a or theta >= l:
        return 0
    if theta < e:
        b = (theta - a) / (e - a)
        return stroke * (b - math.sin(TAU * b) / TAU)
    if theta < r:
        return stroke
    b = (theta - r) / (l - r)
    return stroke * (1 - b + math.sin(TAU * b) / TAU)


def eject_angle(ang, stroke, eject):
    """Angle on the stroke back at which the bolt has drawn the case `eject` clear (rotary.py eject_angle())."""
    lo, hi = ang.dwell, ang.extract
    for _ in range(50):
        mid = (lo + hi) / 2
        if cam_travel(mid, ang, stroke) < eject:
            lo = mid
        else:
            hi = mid
    return hi


def rotary_geo(gun, cart):
    """Everything about the rotor's layout that the styles need, from the gun config and its cartridge."""
    a = nz(gun.action, Obj())
    d = cart.dims
    revolver = a.rotary_layout == "revolver"
    K = math.floor((nz(a.chambers, 5) if revolver else nz(a.barrels, 6)) + 0.5)
    sinK = math.sin(math.pi / K)
    if a.cluster_radius is not None:
        R = a.cluster_radius * MM
    elif revolver:
        R = (gun.case.rim_diameter * MM * 1.35) / (2 * sinK)
    else:
        R = (gun.barrel.breech_diameter * MM + 2) / (2 * sinK)
    stroke = a.bolt_travel * MM if a.bolt_travel is not None else gun.case.overall_length * MM + 11
    ang = cam_angles(nz(a.dwell_angle, 40))
    eject = gun.case.length * MM + 3
    ang.eject = eject_angle(ang, stroke, eject)

    oal = max(gun.case.overall_length * MM, d.length)
    rb = (gun.barrel.bore_diameter * MM) / 2
    boreR = rb + 0.02
    c = 0.05
    rearX = d.rimT + 0.6
    throatX = d.length + 0.25
    leadeX = throatX + max(0.6, (d.neckR + c - boreR) * 2.5)
    boltR = max(d.rimR + 2.2, d.baseR * 1.3)
    boltLen = clamp(0.8 * d.length, 30, 160)
    breechR = (gun.barrel.breech_diameter * MM) / 2
    breechR = max(breechR, max(d.baseR, d.shR, d.rimR) + c + 2)
    muzzleR = max((gun.barrel.muzzle_diameter * MM) / 2, boreR + 1)
    muzzleR = min(muzzleR, breechR)
    muzzleX = max(cart.seat + gun.barrel.travel * MM, leadeX + 5)
    # A revolver's barrel stands ahead of the drum, across a gap; a gatling's barrels start at the chamber.
    barrelX0 = d.length + 8 if revolver else rearX
    shankEnd = min(d.length + 25, barrelX0 + (muzzleX - barrelX0) * 0.35)
    taperEnd = shankEnd + (muzzleX - shankEnd) * 0.55

    def barrel_r(x):
        s = clamp((x - shankEnd) / (taperEnd - shankEnd), 0, 1)
        return breechR + (muzzleR - breechR) * s * s * (3 - 2 * s)

    plateT = max(10, 1.4 * boltR)
    geo = Obj(
        K=K, layout="revolver" if revolver else "gatling", revolver=revolver,
        drive=nz(a.rotary_drive, "electric"),
        style=nz(nz(gun.appearance, Obj()).style, "rotary"),
        R=R, axisY=-R, stroke=stroke, ang=ang, pitchAngle=TAU / K,
        recoilStroke=(nz(a.recoil_stroke, 0.02) * MM) if a.rotary_drive == "recoil" else 0,
        d=d, oal=oal, caseLength=d.length, rimR=d.rimR, baseR=d.baseR, head=d.head,
        boreR=boreR, breechR=breechR, muzzleR=muzzleR, muzzleX=muzzleX, rearX=rearX, throatX=throatX,
        leadeX=leadeX, barrelX0=barrelX0, shankEnd=shankEnd, taperEnd=taperEnd, barrelR=barrel_r,
        boltR=boltR, boltLen=boltLen, plateT=plateT,
        rotorRear=-(stroke + boltLen + 14),        # x of the rotor's rear face
        rollerR=R + boltR + 7,                     # how far out the bolts' rollers reach from the rotor axis
        envelopeR=R + breechR,                     # radius of the rotor's barrel end
        linkPitch=2 * d.rimR + 2,                  # round to round along a belt or chute
        seat=cart.seat, seatCase=gun.case.overall_length * MM,
    )
    fy, fz = station_yz(geo, ang.feed)
    ey, ez = station_yz(geo, ang.eject)
    geo.feedPoint = [-stroke, fy, fz]           # the case head of a round as the feeder drops it in
    geo.ejectPoint = [-cam_travel(ang.eject, ang, stroke), ey, ez]   # and of a case as it clears the chamber
    geo.feedDir = [math.cos(ang.feed), -math.sin(ang.feed)]         # [y, z] unit vectors, outward from the axis
    geo.ejectDir = [math.cos(ang.eject), -math.sin(ang.eject)]
    return geo


def station_yz(geo, theta):
    """[y, z] of the station at angle theta, in the gun's frame."""
    return [geo.axisY + geo.R * math.cos(theta), -geo.R * math.sin(theta)]


def station_matrix(geo, k):
    """
    Matrix placing a part built for the TOP station (barrel axis on the x axis at the origin, +y outward from the
    rotor's axis) onto station k, in the ROTOR frame. Use it for things that ride with one barrel (a gas cylinder
    beside it, a piston, a perforated sleeve...): chain(station_matrix(geo, k), translation(...)) or (mesh, station_matrix(geo, k)).
    """
    return chain(rotation_x(-TAU * k / geo.K), translation(0, geo.R, 0))


def barrel_mesh(geo, chamber=True):
    """
    One barrel, built with its axis on the x axis: chamber and bore cut to the cartridge, tapering
    from the breech to the muzzle, from geo.barrelX0 to geo.muzzleX. chamber = False for a revolver
    cannon's fixed barrel (a bore only, with a short lead-in).
    """
    d = geo.d
    boreR, breechR, muzzleR, muzzleX = geo.boreR, geo.breechR, geo.muzzleR, geo.muzzleX
    shankEnd, taperEnd, x0, throatX, leadeX = geo.shankEnd, geo.taperEnd, geo.barrelX0, geo.throatX, geo.leadeX
    c = 0.05
    r0 = d.baseR + (d.shR - d.baseR) * clamp((x0 - d.bodyStart) / max(d.xs - d.bodyStart, 1e-6), 0, 1) + c
    ch = min(0.8, (breechR - r0) / 3)
    crown = min(1.0, (muzzleR - boreR) * 0.4)
    mc = min(0.8, (muzzleR - boreR - crown) * 0.5)
    contour = []
    for k in range(17):
        s = k / 16
        e = s * s * (3 - 2 * s)
        contour.append([breechR + (muzzleR - breechR) * e, shankEnd + (taperEnd - shankEnd) * s])
    outside = [
        [[breechR - ch, x0], [breechR, x0 + ch]],
        [[breechR, x0 + ch], [breechR, shankEnd]],
        contour,
        [[muzzleR, taperEnd], [muzzleR, muzzleX - mc]],
        [[muzzleR, muzzleX - mc], [muzzleR - mc, muzzleX]],
        [[muzzleR - mc, muzzleX], [boreR + crown, muzzleX]],
        [[boreR + crown, muzzleX], [boreR, muzzleX - crown]],
    ]
    if not chamber:
        return lathe([[[boreR, x0], [breechR - ch, x0]], *outside, [[boreR, muzzleX - crown], [boreR, x0]]], 64)
    chamber_body = (
        [[d.shR + c, d.xs], [d.baseR + c, d.bodyStart], [r0, x0]] if d.bodyStart > x0
        else [[d.shR + c, d.xs], [r0, x0]]
    )
    return lathe([
        [[r0, x0], [breechR - ch, x0]],
        *outside,
        [[boreR, muzzleX - crown], [boreR, leadeX]],
        [[boreR, leadeX], [d.neckR + c, throatX]],
        [[d.neckR + c, throatX], [d.neckR + c, d.xn]],
        [[d.neckR + c, d.xn], [d.shR + c, d.xs]],
        chamber_body,
    ], 64)


def bolt_mesh(geo):
    """
    One bolt (a revolver cannon's rammer), face at x = 0 and the body running back to x = -geo.boltLen,
    built for a station at the top: a roller stud stands out of its back towards +y, the way the
    housing's cam groove is.
    """
    boltR, boltLen, d = geo.boltR, geo.boltLen, geo.d
    noseR = d.rimR + 1.0
    recessR = d.rimR + 0.12
    body = lathe([
        [[1.0, -boltLen], [boltR - 0.8, -boltLen]],
        [[boltR - 0.8, -boltLen], [boltR, -boltLen + 0.8]],
        [[boltR, -boltLen + 0.8], [boltR, -0.6]],
        [[boltR, -0.6], [boltR - 0.6, 0]],
        [[boltR - 0.6, 0], [noseR, 0]],
        [[noseR, 0], [noseR, d.rimT + 0.35]],
        [[noseR, d.rimT + 0.35], [recessR, d.rimT + 0.35]],
        [[recessR, d.rimT + 0.35], [recessR, -0.05]],
        [[recessR, -0.05], [1.0, -0.05]],
        [[1.0, -0.05], [1.0, -boltLen]],
    ], 48)
    stud = max(3, 0.28 * boltR)
    return merge(
        body,
        (box(2.4 * stud, geo.rollerR - geo.R - boltR + 2, 1.6 * stud),
         translation(-boltLen * 0.55, boltR + (geo.rollerR - geo.R - boltR) / 2, 0)),
        (lathe(rod_profile(stud * 1.1, -1.5 * stud, 1.5 * stud), 16),
         chain(translation(-boltLen * 0.55, geo.rollerR - geo.R, 0), rotation_z(math.pi / 2))),
    )


# ---------- helpers for the styles ----------

def tube_x(ri, ro, x0, x1, y=0, z=0, seg=48):
    """A tube (ri = 0 for a solid rod) along x from x0 to x1, centred at (y, z). A part."""
    return (lathe(tube_profile(ri, ro, x0, x1) if ri > 0 else rod_profile(ro, x0, x1), seg), translation(0, y, z))


def axis_tube(geo, ri, ro, x0, x1, a0=0, a1=TAU, seg=64):
    """
    A tube about the rotor's axis in the gun's frame (for housings), from x0 to x1. a0..a1 are lathe
    angles (rad, from +y towards +z) if only part of the way round is wanted, e.g. a housing with an opening
    at the bottom: lathe angle = -theta, so the opening at theta = 195 deg is at lathe angle -195 deg = 165 deg.
    """
    return (lathe(tube_profile(ri, ro, x0, x1), seg, a0, a1), translation(0, geo.axisY, 0))


def axis_shell(geo, ri, ro, x0, x1, windows=(), seg=64):
    """
    A shell (tube) about the rotor's axis with windows cut in it, from x0 to x1. windows: [{theta, half}], each an
    opening centred at station angle theta (rad, see the top of this file; geo.ang.feed is the feeder's, geo.ang.eject
    the ejection port's) and 2 * half wide. Returns parts (one arc between each pair of windows).
    """
    if len(windows) == 0:
        return [axis_tube(geo, ri, ro, x0, x1, 0, TAU, seg)]
    # Each window as an interval of lathe angle (= -theta), start in [0, 2 pi).
    gaps = sorted(
        [Obj(a=math.fmod(math.fmod(-(w.theta + w.half), TAU) + TAU, TAU), len=2 * w.half) for w in windows],
        key=lambda p: p.a,
    )
    parts = []
    for i, g in enumerate(gaps):
        nxt = gaps[(i + 1) % len(gaps)]
        from_ = g.a + g.len
        to = nxt.a
        if to <= from_:
            to += TAU
        if to - from_ > 0.02:
            parts.append(axis_tube(geo, ri, ro, x0, x1, from_, to, seg))
    return parts


def axis_rod(geo, r, x0, x1, seg=64):
    """A solid disc or rod about the rotor's axis in the gun's frame."""
    return (lathe(rod_profile(r, x0, x1), seg), translation(0, geo.axisY, 0))


def segment(r, p0, p1, seg=16):
    """A cylinder of radius r from point p0 to p1 (each [x, y, z]). A part."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    length = math.hypot(dx, dy, dz)
    yaw, pitch = math.atan2(-dz, dx), math.atan2(dy, math.hypot(dx, dz))
    return (lathe(rod_profile(r, 0, length, min(r * 0.3, length / 4)), seg),
            chain(translation(*p0), rotation_y(yaw), rotation_z(pitch)))


def slab(h, w, p0, p1):
    """A box h tall and w wide (across its length) from p0 to p1: a straight slab of a chute or a strap. A part."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    length = math.hypot(dx, dy, dz)
    yaw, pitch = math.atan2(-dz, dx), math.atan2(dy, math.hypot(dx, dz))
    return (box(length, h, w),
            chain(translation(*p0), rotation_y(yaw), rotation_z(pitch), translation(length / 2, 0, 0)))


def tube_path(r, path, seg=16):
    """A tube following a polyline [[x, y, z], ...]: a cylinder per leg and a ball-less joint (a short overlap). Parts."""
    return [segment(r, path[i], p, seg) for i, p in enumerate(path[1:])]


def chute_path(h, w, path):
    """A square-section chute (h tall, w wide) following a polyline: a slab per leg. Parts."""
    return [slab(h, w, path[i], p) for i, p in enumerate(path[1:])]


def chute_frame(geo, path):
    """
    A carrier channel for the rounds of a feed or return path: along each leg, two thin end plates, one just
    behind each round's case head and one just ahead of its nose, so the rounds ride between them. The plates
    are axis-aligned, so the legs of the path should run along y or z (they may also run along x). Parts.
    """
    d = 2 * geo.rimR + 6
    parts = []
    for i in range(1, len(path)):
        a = path[i - 1]
        b = path[i]
        sy = abs(b[1] - a[1]) + d
        sz = abs(b[2] - a[2]) + d
        cy = (a[1] + b[1]) / 2
        cz = (a[2] + b[2]) / 2
        for x in (min(a[0], b[0]) - 3, max(a[0], b[0]) + geo.oal + 3):
            parts.append((box(3, sy, sz), translation(x, cy, cz)))
        if abs(b[0] - a[0]) > 1:   # a leg along x: plates above and below instead
            cx = (a[0] + b[0]) / 2 + geo.oal / 2
            length = abs(b[0] - a[0]) + geo.oal + 6
            for s in (-1, 1):
                parts.append((box(length, 3, d), translation(cx, a[1] + s * (geo.rimR + 3), a[2])))
    return parts


def path_length(path):
    """Length of a polyline."""
    s = 0.0
    for i in range(1, len(path)):
        s += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1], path[i][2] - path[i - 1][2])
    return s


def path_point(path, s):
    """The point `s` along a polyline from its FIRST point (clamped to its ends): [x, y, z]."""
    rest = max(s, 0)
    for i in range(1, len(path)):
        a, b = path[i - 1], path[i]
        length = math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        if rest <= length or i == len(path) - 1:
            f = min(rest / length, 1) if length > 0 else 0
            return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
        rest -= length
    return path[0]
