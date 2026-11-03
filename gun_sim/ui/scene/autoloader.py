"""Tank gun autoloaders in 3D, as gun_sim/autoloader.py has them: where each mechanism's
parts are, and where they are at a time in its cycle. Millimetres, in the gun's frame
(gun.js): x along the bore from the case head, y up, z to the right. The mechanism is
fixed in the turret, so range.js draws it in the turret's frame (the gun at its loading
angle, or pitching with the cradle for an oscillating turret); the rounds it rams go
on into the gun's.

* az (T-72, T-90): a carousel under the gun, a cassette round it for every round, the
  projectile lying flat in the cassette's upper lane and the charge in the lane under it,
  noses to the middle. The cassette under the breech is raised behind it by the lift
  (two posts and a carriage), then raised on one more lane to bring the charge into line.
* mz (T-64, T-80): a bigger carousel, the charges standing upright round its outside and
  the projectiles lying flat inside them. The raised cassette's tray swings its charge
  down into line behind the projectile.
* bustle (Leclerc, Type 90): a conveyor in the turret bustle, an oval of cells (two rows,
  joined by round sprockets) each holding a round nose-forwards. The front cell's round
  drops onto the ramming tray in line with the bore, in front of the bustle, where a blast
  door slides up to let the rammer push it through.
* oscillating (AMX-13): two revolver drums side by side over the loading tray, rounds
  nose-forwards, and a spring rammer behind it; the case goes out through a rear trapdoor.

A rammer (a chain, or a spring) pushes each piece along from where it lies lined up behind
the breech. That is a longer way than the simulation's stroke (the reach of its drive), so
the head's travel on the screen is scaled to seat each piece when the simulation says it does.
"""

from __future__ import annotations

import math

from .jsobj import Obj, clamp, nz, smooth
from .lathe import lathe
from .mat4 import chain, rotation_x, rotation_y, rotation_z, translation
from .meshops import box_at, merge
from .shapes import box, rod_profile, tube_profile

MM = 1e3
TAU = 2 * math.pi
AUTOLOADERS = ["az", "mz", "bustle", "oscillating"]
# As gun_sim/autoloader.py: rims between positions, up to the rammer's line, between an AZ cassette's tiers, an
# oscillating turret's round's fall; the rammer's head starts this far behind its piece (m).
PITCH, LIFT, TIER, DROP, RAM_GAP = 1.2, 4.5, 1.2, 1.1, 0.1
DEFAULTS = {"az": {"n": 22, "two": True, "load": 3}, "mz": {"n": 28, "two": True, "load": 3},
            "bustle": {"n": 22, "two": False, "load": 0}, "oscillating": {"n": 12, "two": False, "load": None}}
LABELS = {"az": "carousel", "mz": "carousel", "bustle": "bustle conveyor", "oscillating": "drums"}
SEAT_EVENT = {"projectile": "the projectile seats in the forcing cone", "round": "the round seats in the forcing cone",
              "charge": "the charge is rammed home"}


def wrap(v, n):
    """JS ((v % n) + n) % n: v taken into 0..n. JS % keeps the sign of v, so this is math.fmod, not Python's %."""
    return math.fmod(math.fmod(v, n) + n, n)


def lerp(xs, ys, x):
    """Linear interpolation in a sampled curve (xs ascending)."""
    n = len(xs) - 1
    if n < 0:
        return 0
    if x <= xs[0]:
        return ys[0]
    if x >= xs[n]:
        return ys[n]
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    return ys[lo] + ((ys[hi] - ys[lo]) * (x - xs[lo])) / ((xs[hi] - xs[lo]) or 1)


def vertical(ri, ro, y0, y1, cx=0, cz=0, seg=64):
    """A tube (ri > 0) or rod turned about a vertical axis through (cx, cz), from y0 to y1."""
    return (lathe(tube_profile(ri, ro, y0, y1) if ri > 0 else rod_profile(ro, y0, y1), seg),
            chain(translation(cx, 0, cz), rotation_z(math.pi / 2)))


def along(ri, ro, x0, x1, y=0, z=0, seg=32):
    """A tube or rod along x from x0 to x1 at (y, z)."""
    return (lathe(tube_profile(ri, ro, x0, x1) if ri > 0 else rod_profile(ro, x0, x1), seg), translation(0, y, z))


def pin_z(r, half, x, y):
    """A pin along z through (x, y)."""
    return (lathe(rod_profile(r, -half, half), 24), chain(translation(x, y, 0), rotation_y(math.pi / 2)))


def build_autoloader(gun, ctx):
    """The autoloader for a gun: its meshes and layout. ctx: {d (the cartridge's dims), oal, cart, wedge (gun.js's
    wedgeLayout, or null), mountStroke}."""
    d, oal, cart = ctx.d, ctx.oal, ctx.cart
    f = nz(gun.feed, Obj())
    type_ = f.type
    df = DEFAULTS.get(type_)
    D = gun.case.rim_diameter * MM
    rimR = D / 2
    Dc = 2 * max(d.baseR, d.shR)
    n = max(2, math.floor(nz(f.capacity, df["n"]) + 0.5))         # Math.round
    two_piece = df["two"] if f.ammunition is None else f.ammunition == "two_piece"
    load_angle = None if df["load"] is None else nz(f.load_angle, df["load"])
    gun_elev = nz(f.gun_elevation, 0)
    W = nz(ctx.wedge, Obj(ringRear=-max(1.8 * rimR, 20) - 0.3 * rimR, ringHalf=2.2 * rimR))
    pl, cl, seat = cart.projectileLength, d.length, cart.seat
    # A sabot round's rod (a finned round's boom) reaches behind its origin, so less of it is ahead of that.
    if cart.subCalibre or cart.finned:
        fins = cart.fins
        fins_x0 = nz(fins.x0 if fins is not None else None, 0)
        ahead_cut = max(-fins_x0, pl - (oal - seat))
    else:
        ahead_cut = 0
    ahead = pl - ahead_cut
    stroke = nz(ctx.mountStroke, 0)
    P = PITCH * D
    lift = LIFT * D
    tier = TIER * D
    drop = DROP * D
    bore = gun.barrel.bore_diameter * MM
    A = Obj(type=type_, label=LABELS.get(type_), n=n, twoPiece=two_piece, loadAngle=load_angle, gunElev=gun_elev,
            D=D, rimR=rimR, Dc=Dc, P=P, lift=lift, tier=tier, drop=drop, oal=oal, pl=pl, cl=cl, seat=seat, ahead=ahead)
    # Rounds behind the breech: a carousel's lift stops just behind the ring; the others load across the gun's
    # recoil path, which the breech goes back along.
    carousel = type_ == "az" or type_ == "mz"
    x_line = W.ringRear - (10 if carousel else stroke + 0.6 * rimR)
    A.xLine = x_line
    # What is rammed, in order: where its base (a case's head) lies lined up, and where it seats. A projectile and a
    # charge share one lane (the charge behind) unless the lifts hold them in two.
    lanes = 2 if type_ == "az" else 1
    raw = ([Obj(name="projectile", len=pl, xEnd=seat), Obj(name="charge", len=cl, xEnd=0)] if two_piece
           else [Obj(name="round", len=oal, xEnd=0)])
    pieces = []
    for i, p in enumerate(raw):
        base0 = (x_line - pl - 20 - cl) if (i and lanes == 1) else x_line - (ahead if p.name == "projectile" else p.len)
        pieces.append(Obj(name=p.name, len=p.len, xEnd=p.xEnd, base0=base0, delta=p.xEnd - base0, ram=p.len / MM + RAM_GAP))
    A.pieces = pieces
    x_home = min(p.base0 for p in pieces) - RAM_GAP * MM
    A.xHome = x_home
    for p in A.pieces:
        p.k = (p.xEnd - x_home) / (p.ram * MM)       # head travel on screen per m of the simulation's
    parts = {}

    def add(name, *entries):
        parts.setdefault(name, []).extend(entries)

    # ---- the rammer: its head and chain, and the housing the chain stows in behind it ----
    rh = 0.5 * rimR
    rr = 0.2 * rimR
    parts["alRammer"] = [lathe(rod_profile(rh, -26, 0, 2), 32), lathe(rod_profile(rr, -280, -26), 24)]
    add("alFrame", along(rr + 3, 0.64 * rimR, x_home - 330, x_home + 30), along(rr + 3, 0.8 * rimR, x_home - 40, x_home + 30),
        along(rr + 3, 0.8 * rimR, x_home - 330, x_home - 290))

    if carousel:
        build_carousel(A, add, W, bore, stroke, rimR, x_line)
    elif type_ == "bustle":
        build_bustle(A, add, W, rimR, x_line)
    else:
        build_drums(A, add, W, rimR, x_line)

    meshes = Obj()
    for name, list_ in parts.items():
        meshes[name] = merge(*list_)
    return Obj(meshes=meshes, layout=A)


def build_carousel(A, add, W, bore, stroke, rim_r, x_line):
    """The carousel's cassettes and ring, the lift's frame and carriage, and an MZ's tray (az and mz)."""
    n, D, Dc, P, lift, tier, pl, cl, type_ = A.n, A.D, A.Dc, A.P, A.lift, A.tier, A.pl, A.cl, A.type
    mz = type_ == "mz"
    zcas = 0.5 * max(D, Dc) + 14
    # The cassette's frame: its origin the projectile lane's middle, x towards the carousel's middle (noses first).
    Lh = pl / 2 if mz else max(pl, cl) / 2
    laneC = 0 if mz else -tier                                  # an AZ's charge lane is under the projectile's
    reach = max(n * P / TAU, 2 * D)                              # the simulation's pitch radius
    xch, yb, hx, hy, xt = 0, 0, 0, 0, 0
    outer = -Lh - 10
    shelfY = -0.5 * Dc - 5
    if mz:
        # The charge stands behind the projectile's base, on its head; its tray swings it down into line about a
        # pivot behind it: head at (xt, 0) lying along the bore when it is done.
        xch = -Lh - 14 - Dc / 2
        xt = -Lh - 20 - cl
        hx = xch - Dc / 2 - 6
        hy = Dc / 2 + 6
        yb = xt - hx + hy
        outer = hx - 18
        floorY = yb - 6
    else:
        floorY = laneC - 0.5 * Dc - 5
    # Far enough out that neighbouring rounds clear each other where they are closest: a charge at its nose, an MZ's
    # projectile where its bearing part is (a fifth of its length from the nose).
    need = (n * 1.1 * bore / TAU + 0.2 * pl) if mz else (n * 1.12 * Dc / TAU + Lh)
    Rcp = max(reach, need)
    xc = x_line + Rcp - Lh                                       # the carousel's centre
    yRest = -lift                                                # the projectile lane's height with the cassette down
    top = 0.5 * Dc + 10
    # The cassette: shelves under its lanes, side walls, a bar across its front.
    cass = [box_at(2 * Lh + 20, 6, 2 * zcas, 0, shelfY - 3, 0), box_at(8, 24, 2 * zcas, Lh + 12, floorY + 12, 0)]
    if not mz:
        cass.append(box_at(2 * Lh + 20, 6, 2 * zcas, 0, floorY - 3, 0))
    # Low side walls (up to the lower lane's top, or an MZ's projectile's axis), so the rounds in them show.
    wallTop = 0 if mz else laneC + 0.5 * Dc + 10
    wallH = wallTop - (floorY - 6)
    cass.extend((box_at(Lh + 10 - outer, wallH, 4, (Lh + 10 + outer) / 2, (wallTop + floorY - 6) / 2, zcas),
                 box_at(Lh + 10 - outer, wallH, 4, (Lh + 10 + outer) / 2, (wallTop + floorY - 6) / 2, -zcas)))
    if mz:
        cass.extend((box_at(Dc + 30, 5, 2 * zcas, xch, yb - 3, 0), pin_z(7, zcas + 6, hx, hy),
                     box_at(8, hy - yb + 12, 6, hx, (hy + yb) / 2, zcas), box_at(8, hy - yb + 12, 6, hx, (hy + yb) / 2, -zcas)))
        add("alTray", box_at(cl, 8, 0.8 * Dc, cl / 2, -(Dc / 2 + 6), 0), box_at(8, Dc + 16, 0.9 * Dc, -6, 0, 0))
    add("alCassette", *cass)
    # The ring the cassettes ride on (its y from the lane's height): a floor, rim, hub, and a divider between cassettes.
    r1 = Rcp - Lh - 40
    r2 = Rcp - outer + 30
    fy = floorY - 12
    add("alRing", vertical(r1, r2, fy - 12, fy, 0, 0, 96), vertical(r2 - 5, r2, fy, fy + 70, 0, 0, 96),
        vertical(0, 0.12 * r1, fy, fy + 0.5 * Dc + 20, 0, 0, 32), vertical(r1 - 4, r1, fy, fy + 50, 0, 0, 96))
    divLen = Lh + 10 - outer
    divAt = Rcp - (Lh + 10 + outer) / 2
    for k in range(n):
        add("alRing", (box(divLen, 36, 4), chain(rotation_y(TAU * (k + 0.5) / n), translation(-divAt, fy + 18, 0))))
    # The lift: two posts beside the rear cassette, a beam across their tops, and the carriage on them that
    # holds the cassette (arms to its sides).
    xPost = min(x_line - 1.5 * Lh, W.ringRear - stroke - rim_r)
    zpost = zcas + 26
    postTop = top + tier + 70
    for s in (1, -1):
        add("alFrame", (lathe(rod_profile(12, yRest + fy - 30, postTop), 20), chain(translation(xPost, 0, s * zpost), rotation_z(math.pi / 2))))
    add("alFrame", box_at(36, 20, 2 * zpost + 40, xPost, postTop + 10, 0))
    carryH = top - floorY + 20
    carryY = yRest + (top + floorY) / 2
    for s in (1, -1):
        add("alCarriage", box_at(48, carryH, 40, xPost, carryY, s * zpost),
            box_at(30, 26, zpost - zcas, xPost, yRest + floorY + 40, s * (zcas + zpost) / 2))
    A.Lh = Lh
    A.laneC = laneC
    A.zcas = zcas
    A.Rcp = Rcp
    A.xc = xc
    A.yRest = yRest
    A.xch = xch
    A.yb = yb
    A.hx = hx
    A.hy = hy
    A.xt = xt
    A.xPost = xPost
    A.outer = outer
    A.floorY = floorY
    A.top = top
    A.ringY = fy
    A.bounds = Obj(x0=A.xHome - 340, x1=W.ringRear + 520, y0=yRest + floorY - 60, y1=top + tier + 120)


def build_bustle(A, add, W, rim_r, x_line):
    """The bustle's frame, conveyor cells and sprockets, ramming tray and blast door."""
    n, D, Dc, P, drop, oal = A.n, A.D, A.Dc, A.P, A.drop, A.oal
    re = 0.65 * D
    rowGap = 2 * re
    S = max((n * P - TAU * re) / 2, 2 * P)                      # a row's straight length
    yb = drop
    yt = drop + rowGap
    ym = drop + re
    x0 = x_line - oal                                            # a round's base on the tray
    halfW = S / 2 + re + 90
    xFront = x_line + 36
    xBack = x0 - 70
    yBot = -0.8 * D
    yTop = yt + 0.75 * D
    # The shell: floor, a front wall with the door's opening, posts and rails, low sills along the sides.
    hole = 1.3 * D
    holeW = 1.5 * D
    side = halfW - holeW / 2
    add("alFrame",
        box_at(xFront - xBack, 10, 2 * halfW, (xFront + xBack) / 2, yBot, 0),
        box_at(14, yTop - hole / 2, 2 * halfW, xFront, (yTop + hole / 2) / 2, 0),             # the front wall, round the hole
        box_at(14, -hole / 2 - yBot, 2 * halfW, xFront, (yBot - hole / 2) / 2, 0),
        box_at(14, hole, side, xFront, 0, (halfW + holeW / 2) / 2), box_at(14, hole, side, xFront, 0, -(halfW + holeW / 2) / 2))
    for s in (1, -1):
        for x in (xFront, xBack):
            add("alFrame", box_at(16, yTop - yBot, 16, x, (yTop + yBot) / 2, s * halfW))
        add("alFrame", box_at(xFront - xBack, 14, 14, (xFront + xBack) / 2, yTop, s * halfW),
            box_at(xFront - xBack, 60, 6, (xFront + xBack) / 2, yBot + 35, s * halfW))
    add("alFrame", box_at(14, 14, 2 * halfW, xBack, yTop, 0), box_at(14, 14, 2 * halfW, xFront, yTop, 0),
        box_at(xFront - xBack, 14, 14, (xFront + xBack) / 2, yTop, 0))
    # Chain rails along both rows, at the two saddles' stations.
    stations = [x0 + 0.2 * oal, x0 + 0.8 * oal]
    for x in stations:
        for y in (yb, yt):
            add("alFrame", box_at(24, 6, S, x, y - 0.5 * Dc - 16, 0))
    # A cell: two saddles under the round (origin on its axis at its base). A sprocket: a disc with a bar across
    # it, so its turning shows.
    for x in stations:
        add("alCell", box_at(44, 12, P - 8, x - x0, -0.5 * Dc - 8, 0))
    add("alSprocket", lathe(rod_profile(re, -5, 5, 2), 32), box_at(10, 2 * re - 8, 16, 0, 0, 0))
    # The ramming tray (origin: the round's base on the axis) and the blast door.
    add("alRamTray", box_at(oal, 8, 0.8 * Dc, oal / 2, -0.5 * Dc - 6, 0), box_at(oal, 0.3 * Dc, 6, oal / 2, -0.28 * Dc, 0.4 * Dc + 3),
        box_at(oal, 0.3 * Dc, 6, oal / 2, -0.28 * Dc, -(0.4 * Dc + 3)))
    doorH = 1.45 * D
    add("alDoor", box_at(10, doorH, holeW + 40, 0, 0, 0))
    A.re = re
    A.S = S
    A.yb = yb
    A.yt = yt
    A.ym = ym
    A.x0 = x0
    A.halfW = halfW
    A.xFront = xFront
    A.xBack = xBack
    A.yBot = yBot
    A.yTop = yTop
    A.stations = stations
    A.doorX = xFront - 12
    A.holeW = holeW
    A.hole = hole
    A.bounds = Obj(x0=A.xHome - 340, x1=W.ringRear + 520, y0=yBot - 40, y1=yTop + 60)


def build_drums(A, add, W, rim_r, x_line):
    """The oscillating turret's two drums, loading tray, spring rammer's wall, and the trapdoor."""
    n, D, Dc, P, drop, oal = A.n, A.D, A.Dc, A.P, A.drop, A.oal
    per = math.ceil(n / 2)
    Rd = max(per * P / TAU, 0.8 * D)
    x0 = x_line - oal
    yd = Rd + drop
    zd = Rd + 0.6 * D + 6
    rn = 0.5 * Dc

    # A drum, centred on its axis: a rear plate and a bar across it, two rings round the rounds and a hub.
    def ring(x):
        return along(Rd + rn + 2, Rd + rn + 10, x - 5, x + 5, 0, 0, 48)

    add("alDrum", (lathe(rod_profile(Rd + rn + 10, x0 - 14, x0 - 4, 2), 48), translation(0, 0, 0)),
        box_at(10, 2 * Rd - 20, 24, x0 - 9, 0, 0), ring(x0 + 0.5 * oal), ring(x_line - 40),
        along(0, max(Rd - rn - 6, 0.2 * Rd), x0 - 14, x_line - 30, 0, 0, 24))
    # The tray the round drops onto, and the turret's rear wall with the trapdoor below the rammer.
    add("alTray", box_at(oal, 6, 0.8 * Dc, oal / 2, -rn - 6, 0), box_at(oal, 0.3 * Dc, 5, oal / 2, -0.28 * Dc, 0.4 * Dc + 2),
        box_at(oal, 0.3 * Dc, 5, oal / 2, -0.28 * Dc, -(0.4 * Dc + 2)))
    xBack = x0 - 40
    yTop = yd + Rd + rn + 40
    yBot = -1.7 * Dc
    halfW = zd + Rd + rn + 40
    flapTop = -0.3 * Dc
    flapH = 1.2 * Dc
    # A frame round the drums.
    for s in (1, -1):
        for x in (xBack, x_line + 10):
            add("alFrame", box_at(16, yTop - yBot, 16, x, (yTop + yBot) / 2, s * halfW))
        add("alFrame", box_at(x_line + 10 - xBack, 14, 14, (x_line + 10 + xBack) / 2, yTop, s * halfW),
            box_at(x_line + 10 - xBack, 14, 14, (x_line + 10 + xBack) / 2, yBot, s * halfW),
            box_at(x_line + 10 - xBack, 60, 6, (x_line + 10 + xBack) / 2, -rn - 30, s * halfW))
    # The rear wall under the flap (the rammer goes through the open part above it).
    add("alFrame", box_at(14, 14, 2 * halfW, xBack, yTop, 0), box_at(14, flapTop - flapH - yBot, 2 * halfW, xBack, (yBot + flapTop - flapH) / 2, 0))
    add("alFlap", box_at(6, flapH, 1.6 * Dc, 0, -flapH / 2, 0))
    A.per = per
    A.Rd = Rd
    A.x0 = x0
    A.yd = yd
    A.zd = zd
    A.rn = rn
    A.xBack = xBack
    A.yTop = yTop
    A.yBot = yBot
    A.halfW = halfW
    A.flapTop = flapTop
    A.flapH = flapH
    A.bounds = Obj(x0=A.xHome - 340, x1=W.ringRear + 520, y0=yBot - 20, y1=yTop + 60)


# ---------- the cycle ----------

def _track_of(al, part):
    """al.tracks[part], or None if there is no such track (JS al?.tracks?.[part])."""
    if al is None or al.tracks is None:
        return None
    return al.tracks.get(part)


def _event_time(al, name):
    """The time of the first event called `name`, or None (JS al.events?.find(...)?.time)."""
    if al is None or al.events is None:
        return None
    for e in al.events:
        if e.name == name:
            return e.time
    return None


def _count(lst):
    """How many of a list of flags are set."""
    return sum(1 for v in lst if v)


def track(al, part, t, none=0):
    """A track's value at time t, or `none` if the cycle has no such part."""
    tr = _track_of(al, part)
    return lerp(tr.t, tr.x, t) if (tr is not None and len(tr.t)) else none


def track_max(al, part, t0, t):
    """The most a track has been, from t0 to t."""
    tr = _track_of(al, part)
    if tr is None or not len(tr.t):
        return 0
    best = max(lerp(tr.t, tr.x, t0), lerp(tr.t, tr.x, t))
    for i in range(len(tr.t)):
        if t0 < tr.t[i] < t:
            best = max(best, tr.x[i])
    return best


def loader_pose(A, al, t):
    """The mechanism's pose t s into a cycle (al: the autoloader's result, or a canned cycle; null: at rest).
    Returns {carousel, conveyor, drum (positions turned), lift (mm), door, tray (0..1), block (1 open .. 0 shut),
    rammer (m), head (mm: the rammer's head), trapdoor (rad), elevation (deg or null), pieces: [{dx}]}: dx is how far
    (mm) a piece has been pushed from where it lies lined up, up to its way to its seat.
    """
    def g(part):
        return track(al, part, t)

    pose = Obj(carousel=g("carousel"), conveyor=g("conveyor"), drum=g("drum"), lift=g("lift") * MM, door=g("door"),
               tray=g("tray"), block=track(al, "block", t, 1) if al is not None else 0, rammer=g("rammer"), head=A.xHome,
               trapdoor=0, elevation=g("elevation") if _track_of(al, "elevation") is not None else None, pieces=[])
    active = None
    for p in A.pieces:
        st = None
        if al is not None and al.stages is not None:
            st = next((s for s in al.stages if s.piece == p.name), None)
        dx = 0
        if st is not None and t >= st.start:
            seat = _event_time(al, SEAT_EVENT[p.name])
            head_max = A.xHome + track_max(al, "rammer", st.start, t) * p.k * MM
            dx = p.delta if (seat is not None and t >= seat) else clamp(max(p.base0, head_max) - p.base0, 0, p.delta)
            active = p
        pose.pieces.append(Obj(dx=dx))
    if active is not None:
        pose.head = A.xHome + pose.rammer * active.k * MM
    if A.type == "oscillating" and al is not None:
        opened = _event_time(al, "the case bangs out through the rear trapdoor")
        shut = _event_time(al, "the trapdoor swings shut")
        if opened is not None:
            pose.trapdoor = 1.2 * smooth((t - opened) / 0.05) * (1 if shut is None else 1 - smooth((t - (shut - 0.08)) / 0.08))
    return pose


def loader_pitch(A, al, t):
    """How far the gun is pitched (rad, muzzle up) from its aimed elevation to the loading angle at time t."""
    if A.loadAngle is None or _track_of(al, "elevation") is None:
        return 0
    span = A.loadAngle - A.gunElev
    if abs(span) < 1e-9:
        return 0
    x = track(al, "elevation", t, A.gunElev)
    return clamp(abs(x - A.gunElev) / abs(span), 0, 1) * span * math.pi / 180


def turret_pitch(A):
    """The turret's pitch (rad) of the mechanism, fixed to it, off the gun's aimed elevation."""
    return 0 if A.loadAngle is None else (A.loadAngle - A.gunElev) * math.pi / 180


# ---------- what it holds ----------

def loader_state(A, mag):
    """A new state of what the autoloader holds: n rounds (or `mag` of them), where its carousel has got to."""
    if A.type == "oscillating":
        S = Obj(drums=[[False] * A.per, [False] * A.per], at=[0, 0], next=0, cycle=None)
    else:
        S = Obj(slots=[False] * A.n, at=0, cycle=None)
    return sync_state(A, S, mag)


def sync_state(A, S, mag):
    """Make the state hold exactly `mag` rounds, filled in order from the one after where it has got to."""
    mag = clamp(math.floor(mag + 0.5), 0, A.n)                  # Math.round
    if A.type == "oscillating":
        have = _count(S.drums[0]) + _count(S.drums[1])
        if have == mag:
            return S
        counts = [math.ceil(mag / 2), math.floor(mag / 2)]
        for k in range(2):
            S.drums[k][:] = [False] * len(S.drums[k])
            for i in range(1, counts[k] + 1):
                S.drums[k][(S.at[k] + i) % A.per] = True
        return S
    if _count(S.slots) == mag:
        return S
    S.slots[:] = [False] * len(S.slots)
    for i in range(1, mag + 1):
        S.slots[(S.at + i) % A.n] = True
    return S


def begin_cycle(A, S, al):
    """A cycle is about to start (al: its result): which cassette, cell or drum round it will take, once what the
    carousel, conveyor or drum turns takes it round.
    """
    part = "conveyor" if A.type == "bustle" else ("drum" if A.type == "oscillating" else "carousel")
    tr = _track_of(al, part)
    steps = math.floor(tr.x[-1] + 0.5) if (tr is not None and len(tr.x)) else 0      # Math.round
    if A.type == "oscillating":
        d = S.next
        if not any(S.drums[d]):
            d = 1 - d
        slots = S.drums[d]
        used = (S.at[d] + steps) % A.per
        if not any(slots):
            S.cycle = Obj(drum=d, used=-1, at0=S.at[d], steps=steps)
            return S
        if not slots[used]:
            slots[slots.index(True)] = False
            slots[used] = True
        S.cycle = Obj(drum=d, used=used, at0=S.at[d], steps=steps)
        return S
    used = (S.at + steps) % A.n
    if not any(S.slots):
        S.cycle = Obj(used=-1, at0=S.at, steps=steps)
        return S
    if not S.slots[used]:
        S.slots[S.slots.index(True)] = False
        S.slots[used] = True
    S.cycle = Obj(used=used, at0=S.at, steps=steps)
    return S


def end_cycle(A, S, loaded):
    """The cycle is over: the round it took is gone from its slot (if it loaded), and the carousel has turned."""
    c = S.cycle
    S.cycle = None
    if c is None:
        return S
    if A.type == "oscillating":
        S.at[c.drum] = c.used if c.used >= 0 else S.at[c.drum]
        if c.used >= 0 and loaded:
            S.drums[c.drum][c.used] = False
            S.next = 1 - c.drum
        return S
    if c.used >= 0:
        S.at = c.used
        if loaded:
            S.slots[c.used] = False
    return S


def held_rounds(A, S):
    """Rounds the state holds."""
    return _count(S.drums[0]) + _count(S.drums[1]) if A.type == "oscillating" else _count(S.slots)


# ---------- drawing ----------

def oval(A, s):
    """A point on the bustle conveyor's oval, s mm along it from the middle of its lower row: {y, z}."""
    row, re, yb, yt, ym = A.S, A.re, A.yb, A.yt, A.ym
    half = row / 2
    arc = math.pi * re
    s = wrap(s, 2 * row + 2 * arc)
    if s <= half:
        return Obj(y=yb, z=s)
    if s <= half + arc:
        a = (s - half) / re
        return Obj(y=ym - re * math.cos(a), z=half + re * math.sin(a))
    if s <= half + arc + row:
        return Obj(y=yt, z=half - (s - half - arc))
    if s <= half + 2 * arc + row:
        a = (s - half - arc - row) / re
        return Obj(y=ym + re * math.cos(a), z=-half - re * math.sin(a))
    return Obj(y=yb, z=-half + (s - half - 2 * arc - row))


def loader_draw(A, S, pose, T, G):
    """What to draw: {parts: [{mesh, model, material}], pieces: [{kind, model}]} for the autoloader in state S at `pose`.
    T: the turret's frame (what the mechanism is fixed in), G: the gun's; a piece the rammer has taken is the gun's.
    """
    parts, pieces = [], []

    def part(mesh, model, material):
        parts.append(Obj(mesh=mesh, model=model, material=material))

    c = S.cycle

    # The cycle's round, once the rammer has taken piece i: lined up behind the breech (the gun's frame) and pushed on.
    def taken(i):
        return c is not None and c.used >= 0 and pose.pieces[i].dx > 0

    part("alFrame", T, "steel")
    part("alRammer", chain(T, translation(pose.head, 0, 0)), "bolt")
    if A.type == "az" or A.type == "mz":
        draw_carousel(A, S, pose, T, part, pieces, taken)
    elif A.type == "bustle":
        draw_bustle(A, S, pose, T, part, pieces, taken)
    else:
        draw_drums(A, S, pose, T, part, pieces, taken)
    for i, p in enumerate(A.pieces):
        if taken(i):
            pieces.append(Obj(kind=p.name, model=chain(G, translation(p.base0 + pose.pieces[i].dx, 0, 0))))
    return Obj(parts=parts, pieces=pieces)


def draw_carousel(A, S, pose, T, part, pieces, taken):
    n, Rcp, Lh, pl, cl, laneC, xc, yRest = A.n, A.Rcp, A.Lh, A.pl, A.cl, A.laneC, A.xc, A.yRest
    mz = A.type == "mz"
    c = S.cycle
    turn = (c.at0 if c is not None else S.at) + pose.carousel
    around = rotation_y(-TAU * turn / n)
    part("alRing", chain(T, translation(xc, yRest, 0), around), "paint")
    part("alCarriage", chain(T, translation(0, pose.lift, 0)), "steel")
    theta = pose.tray * math.pi / 2
    for k in range(n):
        mine = c is not None and c.used == k and c.used >= 0
        # The cycle's cassette rides up with the lift.
        cass = chain(T, translation(0, pose.lift if mine else 0, 0), translation(xc, yRest, 0), around,
                     rotation_y(TAU * k / n), translation(-Rcp, 0, 0))
        part("alCassette", cass, "paint")
        # An MZ's charge stands upright on its tray, which swings it about its pivot into line (the cycle's cassette).
        upright = chain(translation(A.xch, A.yb, 0), rotation_z(math.pi / 2))
        if not mz:
            charge = chain(cass, translation(Lh - cl, laneC, 0))
        else:
            charge = chain(cass, translation(A.hx, A.hy, 0), rotation_z(-theta if mine else 0),
                           translation(-A.hx, -A.hy, 0), upright)
        if mz:
            part("alTray", charge, "steel")
        if not S.slots[k] and not mine:
            continue
        if A.twoPiece:
            if not (mine and taken(0)):
                pieces.append(Obj(kind="projectile", model=chain(cass, translation(Lh - A.ahead, 0, 0))))
            if not (mine and taken(1)):
                pieces.append(Obj(kind="charge", model=charge))
        elif not (mine and taken(0)):
            pieces.append(Obj(kind="round", model=chain(cass, translation(Lh - A.oal, 0, 0))))


def draw_bustle(A, S, pose, T, part, pieces, taken):
    n, P, drop, re, row, x0, ym = A.n, A.P, A.drop, A.re, A.S, A.x0, A.ym
    c = S.cycle
    turn = (c.at0 if c is not None else S.at) + pose.conveyor
    # The conveyor's cells and their rounds; the front cell's round goes down onto the ramming tray.
    for k in range(n):
        p = oval(A, (k - turn) * P)
        front = c is not None and c.used == k and c.used >= 0
        part("alCell", chain(T, translation(x0, p.y, p.z)), "black")
        if not S.slots[k] and not front:
            continue
        if not front:
            pieces.append(Obj(kind="round", model=chain(T, translation(x0, p.y, p.z))))
        else:
            y = p.y - drop * pose.tray
            for i, q in enumerate(A.pieces):
                if not taken(i):
                    pieces.append(Obj(kind=q.name, model=chain(T, translation(q.base0, y, p.z))))
    spin = -turn * P / re
    for z in (row / 2, -row / 2):
        for x in A.stations:
            part("alSprocket", chain(T, translation(x, ym, z), rotation_x(spin)), "steel")
    part("alRamTray", chain(T, translation(x0, drop * (1 - pose.tray), 0)), "steel")
    part("alDoor", chain(T, translation(A.doorX, 1.4 * A.D * pose.door, 0)), "steel")


def draw_drums(A, S, pose, T, part, pieces, taken):
    per, Rd, x0, yd, zd, drop = A.per, A.Rd, A.x0, A.yd, A.zd, A.drop
    c = S.cycle
    part("alTray", chain(T, translation(x0, 0, 0)), "steel")
    part("alFlap", chain(T, translation(A.xBack, A.flapTop, 0), rotation_z(-pose.trapdoor)), "steel")
    for d in range(2):
        mine = c is not None and c.drum == d
        z = zd if d else -zd
        turn = (c.at0 + pose.drum) if mine else S.at[d]
        drum = chain(T, translation(0, yd, z), rotation_x(-TAU * turn / per))
        part("alDrum", drum, "paint")
        for j in range(per):
            phi = math.pi + TAU * j / per
            front = mine and c.used == j and c.used >= 0
            if not S.drums[d][j] and not front:
                continue

            def slot(base):
                return chain(drum, translation(base, Rd * math.cos(phi), Rd * math.sin(phi)))

            if not front:
                pieces.append(Obj(kind="round", model=slot(x0)))
                continue
            # The round the drum has brought to its bottom drops onto the tray, sliding in towards the middle.
            f = pose.tray
            y = yd - Rd - drop * f
            zz = z * (1 - smooth(f))
            for i, q in enumerate(A.pieces):
                if not taken(i):
                    pieces.append(Obj(kind=q.name, model=chain(T, translation(q.base0, y, zz)) if f > 0 else slot(q.base0)))


# ---------- a cycle of its own ----------

def canned_cycle(A, open=False, empty=False, mag=None):
    """A canned cycle, shaped like the simulation's: the autoloader taking a round from where it is, in the same
    tracks, stages and events, from a breech that is open (or shut with a spent case in it, which it opens first).
    opts: {open: the block is shut, empty: nothing to load, mag: rounds held}.
    """
    if mag is None:
        mag = A.n
    tracks = Obj()
    events = []
    stages = []

    def at(part, t, x):
        q = tracks.get(part)
        if q is None:
            q = Obj(t=[], x=[])
            tracks[part] = q
        q.t.append(t)
        q.x.append(x)

    def val(part, none=0):
        q = tracks.get(part)
        return q.x[-1] if q is not None else none

    def ease(part, t0, dur, to, name=None, piece=None):
        frm = val(part)
        at(part, t0, frm)
        for i in range(1, 13):
            at(part, t0 + dur * i / 12, frm + (to - frm) * smooth(i / 12))
        if name:
            stages.append(Obj(name=name, part=part, start=t0, end=t0 + dur, piece=piece))
        return t0 + dur

    def event(time, name):
        events.append(Obj(time=time, name=name, detail="", energy=0, mass=0, where="turret"))

    for part in ("rammer", "lift", "door", "tray", "carousel", "conveyor", "drum"):
        at(part, 0, 0)
    at("block", 0, 0 if open else 1)
    at("elevation", 0, A.gunElev)
    now = 0.1
    if open:
        now = ease("block", 0, 0.5, 1, "open the breech")
        event(now, {"az": "the stub is thrown out through the turret's hatch", "mz": "the stub catcher takes the stub",
                    "oscillating": "the case bangs out through the rear trapdoor"}.get(A.type, "the extractors throw the case"))
        if A.type == "oscillating":
            event(now + 0.32, "the trapdoor swings shut")
    if empty:
        return finish(A, Obj(tracks=tracks, events=events, stages=stages, loaded=False, mag=mag, status="empty"))
    start = now + 0.05
    ready = start
    lay = A.loadAngle is not None and abs(A.loadAngle - A.gunElev) > 1e-6
    if lay:
        ready = max(ready, ease("elevation", start, 1.0, A.loadAngle, "bring the gun to its loading angle"))
    if A.type == "oscillating":
        ready = max(ready, ease("drum", start, 0.4, 1, "turn the drum a round on"))
    elif A.type == "bustle":
        ready = max(ready, ease("conveyor", start, 0.9, 1, "run the conveyor"), ease("door", start, 0.6, 1, "open the blast door"))
    else:
        ready = max(ready, ease("carousel", start, 0.9, 1, "turn the carousel"))
    now = ready + 0.1
    L = A.lift / MM
    Tr = A.tier / MM
    if A.type == "az" or A.type == "mz":
        now = ease("lift", now, 1.0, L, "raise the cassette behind the breech")
        if A.type == "mz":
            now = ease("tray", now, 0.7, 1, "swing the charge tray into line")
    elif A.type == "bustle":
        now = ease("tray", now, 0.5, 1, "transfer the round onto the ramming tray")
        event(now, "the round drops onto the ramming tray")
    else:
        now = ease("tray", now, 0.25, 1, "the round drops onto the loading tray")
        event(now, "the round drops onto the loading tray")
        now += 0.1
    seat_at = now
    for i, p in enumerate(A.pieces):
        if i and A.type == "az":
            now = ease("lift", now, 0.5, L + Tr, "raise the charge's tier into line")
        t0 = now
        dur = 0.75
        ease("rammer", t0, dur, p.ram, f"ram the {p.name}", p.name)
        seat_at = t0 + dur + 0.04
        event(seat_at, SEAT_EVENT[p.name])
        at("rammer", seat_at, p.ram)
        now = ease("rammer", seat_at, 0.6, 0, "draw the rammer back")
    shut = 0.35
    ease("block", seat_at, shut, 0, "the block springs shut")
    event(seat_at + shut, "the block springs shut")
    if A.type == "az" or A.type == "mz":
        if A.type == "mz":
            ease("tray", now, 0.5, 0, "swing the charge tray back")
        now = ease("lift", now, 1.0, 0, "lower the empty cassette")
    elif A.type == "bustle":
        ease("tray", now, 0.5, 0, "return the ramming tray")
        now = ease("door", now, 0.6, 0, "shut the blast door")
    if lay:
        now = max(now, ease("elevation", now, 1.0, A.gunElev, "lay the gun again"))
    return finish(A, Obj(tracks=tracks, events=events, stages=stages, loaded=True, mag=mag, status="loaded"))


def finish(A, al):
    tracks = list(al.tracks.entries())
    end = max([0] + [s.end for s in al.stages] + [e.time for e in al.events] + [q.t[-1] for _, q in tracks])
    for _, q in tracks:
        if q.t[-1] < end:
            q.t.append(end)
            q.x.append(q.x[-1])
    return Obj(al, type=A.type, two_piece=A.twoPiece, load_angle=A.loadAngle, rounds_before=al.mag,
               rounds_after=(al.mag - 1) if al.loaded else al.mag, end=end)
