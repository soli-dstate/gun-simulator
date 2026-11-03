"""Procedural magazines and belts, as gun_sim/feed.py has them: where the next
round is presented and at what angle, the magazine body or belt mechanism,
and where every round left sits.

* Box magazines (single, double, quad stack): the stack curves forward as it
  goes down, by as much as the case's taper makes it (the base end of each
  round is thicker, so each one lies tilted on the one below): an AK's 7.62 x
  39 magazine curves hard, an AR's 5.56 a little. A staggered stack's rounds
  alternate sides, so the top round changes side every shot. A quad stack is
  two double stacks side by side under a double-stack funnel.
* Drum: a straight tower, then the rounds wound in a spiral round a sprung
  rotor whose arm follows the last round.
* Belt: the rounds lie in a feed tray over the bolt, the belt running off to
  the left, hanging down to the ground and lying along it (the range swings
  it as a chain). A cam groove on top of the bolt group swings a feed lever in
  the hinged top cover, whose front end slides the feed pawl across, drawing
  the belt one link per cycle; empty links fall out to the right. A chain
  gun's feeder is driven off its chain, so its bolt group carries no cam. A
  dual feed has a belt coming in from each side; the selected one feeds, and
  the other waits a link out from the feed position.
* Hand: a loader's ready rack, the rounds lying side by side in rows, noses
  forwards, beside and behind the breech. It is fixed in the turret, so it
  doesn't recoil with the gun.
* Cylinder: a revolver's. Its rounds sit in the cylinder's chambers, which
  handgun.js builds and range.js turns, so there is nothing here.
* A tank gun's autoloader (az, mz, bustle, oscillating): autoloader.js builds
  and animates it, so there is nothing here either.

A handgun's box magazine rakes back with its grip (ctx.rake): each round
lies level on the one below, a little behind it.

The feed ramp runs from the chamber's edge back towards the magazine (from
the top, for a belt). Units are mm, in the gun's frame (gun.js).
"""

from __future__ import annotations

import math

import numpy as np

from .autoloader import AUTOLOADERS
from .jsobj import Obj, clamp, nz
from .lathe import Mesh, lathe
from .mat4 import chain, rotation_x, rotation_y, rotation_z, translation
from .meshops import box_at
from .shapes import box, prism, rod_profile, tube_profile

MM = 1e3
CAPACITY = {"single_stack": 10, "double_stack": 30, "quad_stack": 60, "drum": 75, "belt": 100, "dual_belt": 100, "hand": 15,
            "cylinder": 6, "az": 22, "mz": 28, "bustle": 22, "oscillating": 12}
RACK_ROW = 8                # rounds side by side in each row of a ready rack
# As gun_sim/feed.py.
PITCH = {"single_stack": 1.0, "double_stack": 0.6, "quad_stack": 0.3, "drum": 1.0}
STAGGER, FUNNEL, DRUM_TOWER, LINK_PITCH = 0.4, 4, 4, 1.2
PRESENT, BELT_RAISE, RAMP_FRICTION = 0.2, 0.5, 0.3
WALL = 1.0


def _zero(*_args):
    """A layout function that is 0 whatever it is given (JS: () => 0)."""
    return 0


def _no_rounds(*_args):
    """A layout's rounds for a feed that holds none of its own (JS: () => [])."""
    return []


def feed_geometry(gun, dims):
    """Where the next round is presented and the feed angle (mm, rad), as feed.py geometry()."""
    f = nz(gun.feed, Obj())
    type_ = nz(f.type, "double_stack")
    belt = type_ == "belt" or type_ == "dual_belt"
    hand = type_ == "hand"
    cylinder = type_ == "cylinder"
    d = 2 * dims.rimR
    oal = max(gun.case.overall_length * MM, dims.length)
    boltR = max(dims.rimR + 2.2, dims.baseR * 1.3)
    sign = -1 if belt else 1
    present = 0 if (belt or hand or cylinder) else PRESENT * d
    under = boltR + d / 2
    if belt:
        under = under + BELT_RAISE * d
        drop = under
    elif hand or cylinder:
        drop = under = 0
    else:
        drop = -(under - present)
        under = -under
    angle = sign * f.feed_angle * math.pi / 180 if f.feed_angle is not None else math.asin(min(-drop / oal, 0.9))
    capacity = math.floor(nz(f.capacity, CAPACITY.get(type_)) + 0.5)     # Math.round
    return Obj(
        type=type_, belt=belt, hand=hand, cylinder=cylinder, autoloader=type_ in AUTOLOADERS, dual=type_ == "dual_belt",
        sign=sign, d=d, oal=oal, present=present, drop=drop, under=under, angle=angle,
        capacity=capacity,
        mouth=dims.baseR + 0.05, tip=max(nz(gun.projectile.meplat_diameter, 0) * MM / 2, 0.3),
        ramp=nz(f.ramp_angle, 35) * math.pi / 180, face=dims.rimT + 0.6,
    )


def feed_check(g, lift=1, feed_at=None):
    """What the round does as the bolt drives it, as feed.py check(): {jam, travel (mm), angle}."""
    if feed_at is None:
        feed_at = g.oal + 3
    s = g.sign
    y = s * g.drop - (1 - lift) * g.present
    th = s * g.angle
    tip = y + g.oal * math.sin(th)
    clear = g.mouth - g.tip
    foot = s * g.under
    tipX = -feed_at + g.oal * math.cos(th)
    out = Obj(jam=None, travel=0, angle=g.angle)
    if tip > clear:
        return Obj(out, jam="stub", travel=max(g.face - tipX, 0.5))
    if tip >= -clear:
        return out
    if tip < foot:
        return Obj(out, jam="nosedive", travel=max(g.face - (-clear - foot) / math.tan(g.ramp) - tipX, 0.5))
    if g.ramp - th > math.pi / 2 - math.atan(RAMP_FRICTION):
        return Obj(out, jam="nosedive", travel=max(g.face - (-clear - tip) / math.tan(g.ramp) - tipX, 0.5))
    return out


def rail_xz(x0, z0, x1, z1, y, h, w):
    """A box along the segment (x0, z0)-(x1, z1) at height y: a rail of the feed cam."""
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    return (box(length, h, w), chain(translation((x0 + x1) / 2, y, (z0 + z1) / 2), rotation_y(math.atan2(-dz, dx))))


def build_feed(gun, ctx):
    """The feed for a gun. ctx: {dims, boltR, recR, stroke (mm), camTop (y of the bolt group's top),
    groupFront (bolt group's front, local x)}.
    Returns {geo, furniture: [parts], magazine: [parts] (its body), steel: [parts], meshes: {name: mesh}, cam: [parts] (onto the
    bolt group), layout} where layout places a magazine's rounds: rounds(n, lift) -> [{m, round}]; a belt's
    links are placed by point(u) along it (the range hangs the rest as a chain).
    """
    g = feed_geometry(gun, ctx.dims)
    d, oal = g.d, g.oal
    f = nz(gun.feed, Obj())
    headX = -oal - 2.5                        # the next round's head, just ahead of the bolt face at the feed point
    xm = headX + oal / 2
    furniture, magazine, steel, cam = [], [], [], []
    meshes = Obj()
    layout = Obj(geo=g, headX=headX, type=g.type, belt=g.belt, capacity=g.capacity)

    def result():
        return Obj(geo=g, furniture=furniture, magazine=magazine, steel=steel, meshes=meshes, cam=cam, layout=layout)

    if g.autoloader:
        # A tank gun's autoloader holds its rounds itself (autoloader.js builds it and range.js draws them).
        layout.autoloaderFeed = True
        layout.rounds = _no_rounds
        layout.lowered = _zero
        layout.depth = 0
        return result()

    # The feed ramp from the chamber's edge to where the top round lies under the bolt; only the part
    # below the bolt's path is drawn (the rest is cut into the barrel extension around the bolt).
    s = g.sign
    top = max(g.mouth, ctx.boltR + 0.3)
    foot = abs(g.under)
    if foot > top + 0.3:
        t = math.tan(g.ramp)
        x0 = g.face - (top - g.mouth) / t
        x1 = g.face - (foot - g.mouth) / t
        steel.append(prism([[x0, s * -top], [x1, s * -foot], [x1, s * -(foot + 2)], [x0, s * -(foot + 2)]], 2 * g.mouth))

    if g.belt:
        build_belt(gun, ctx, g, Obj(headX=headX, xm=xm, furniture=furniture, steel=steel, meshes=meshes, cam=cam, layout=layout, f=f))
        return result()
    if g.hand:
        build_rack(ctx, g, Obj(meshes=meshes, layout=layout))
        return result()
    if g.cylinder:
        # A revolver's rounds are in its cylinder (handgun.js; range.js puts them in their chambers).
        layout.cylinder = True
        layout.rounds = _no_rounds
        layout.lowered = _zero
        layout.depth = 0
        return result()

    yTop = g.drop
    Lx = oal + 4

    def lowered(lift):
        return (1 - lift) * g.present

    layout.lowered = lowered

    if g.type == "drum":
        # Tower, then a spiral of rounds round the rotor (y, z), the drum's axis along the bore.
        r0 = max(1.6 * d, 12)
        Rs = math.sqrt(max(g.capacity - DRUM_TOWER, 1) * d * d / math.pi + r0 * r0) + 0.5 * d
        yc = yTop - DRUM_TOWER * d - Rs
        track = [Obj(u=0, y=yc + Rs, z=0, a=0)]
        a = 0.02
        while True:
            r = Rs - d * a / (2 * math.pi)
            if r < r0:
                break
            y = yc + r * math.cos(a)
            z = r * math.sin(a)
            p = track[-1]
            track.append(Obj(u=p.u + math.hypot(y - p.y, z - p.z), y=y, z=z, a=a))
            a += 0.02

        def along(u):
            k = 0
            while k < len(track) - 2 and track[k + 1].u < u:
                k += 1
            ta = track[k]
            tb = track[k + 1] if k + 1 < len(track) else ta
            w = clamp((u - ta.u) / ((tb.u - ta.u) or 1), 0, 1)
            return Obj(y=ta.y + (tb.y - ta.y) * w, z=ta.z + (tb.z - ta.z) * w, a=ta.a + (tb.a - ta.a) * w)

        def slot(i):
            if i < DRUM_TOWER:
                return Obj(y=yTop - i * d, z=0, a=0)
            return along((i - DRUM_TOWER) * d)

        # Tower walls and the drum: shell, end plates and hub.
        w = d + 1
        towerBottom = yc + Rs + 0.5 * d
        towerTop = yTop + 0.6 * d
        H = towerTop - towerBottom
        magazine.extend([
            box_at(Lx + 2 * WALL, H, WALL, xm, (towerTop + towerBottom) / 2, w / 2 + WALL / 2),
            box_at(Lx + 2 * WALL, H, WALL, xm, (towerTop + towerBottom) / 2, -w / 2 - WALL / 2),
            box_at(WALL, H, w, xm + Lx / 2 + WALL / 2, (towerTop + towerBottom) / 2, 0),
            box_at(WALL, H, w, xm - Lx / 2 - WALL / 2, (towerTop + towerBottom) / 2, 0),
        ])
        R = Rs + 0.5 * d + 0.6
        x0 = xm - Lx / 2
        x1 = xm + Lx / 2
        magazine.extend([
            (lathe(tube_profile(R, R + 1.6, x0 - 2, x1 + 2), 96), translation(0, yc, 0)),
            (lathe(rod_profile(R + 1.6, x0 - 4, x0 - 2, 0.6), 96), translation(0, yc, 0)),
            (lathe(rod_profile(R + 1.6, x1 + 2, x1 + 4, 0.6), 96), translation(0, yc, 0)),
            (lathe(rod_profile(r0 - 0.5 * d - 0.5, x0 - 2, x1 + 2, 0.6), 48), translation(0, yc, 0)),
        ])
        # The rotor's arm, pushing the last round round the spiral.
        rIn = r0 - 0.5 * d - 0.5
        rOut = Rs + 0.5 * d
        meshes.follower = box_mesh(Lx - 2, rOut - rIn, 3, 0, (rIn + rOut) / 2, 0)

        def follower(n, lift):
            a = 0 if n < DRUM_TOWER else slot(n).a + 0.5 * d / max(Rs, 1)
            return chain(translation(xm, yc - layout.lowered(lift), 0), rotation_x(a))

        layout.follower = follower

        def rounds(n, lift):
            out = []
            dy = layout.lowered(lift)
            for i in range(n):
                p = slot(i)
                out.append(Obj(round=True, m=chain(translation(headX, p.y - dy, 0), rotation_z(g.angle * lift))
                               if i == 0 else translation(headX, p.y - dy, p.z)))
            return out

        layout.rounds = rounds
        layout.drum = Obj(yc=yc, R=R)
        layout.depth = yTop - (yc - R)
        return result()

    # Box magazines: the stack's centre line curves forward by the case's taper.
    taper = max(0, 2 * (ctx.dims.baseR - ctx.dims.shR)) / max(ctx.dims.xs, 1)
    kappa = taper / d                          # rad per mm of depth
    pitch = PITCH[g.type] * d

    def sigma(i):
        if g.type == "quad_stack" and i > FUNNEL:
            return FUNNEL * PITCH["double_stack"] * d + (i - FUNNEL) * pitch
        return i * (PITCH["double_stack"] * d if g.type == "quad_stack" else pitch)

    sEnd = sigma(g.capacity) + 0.5 * d + 6
    kappa = min(kappa, 1.0 / max(sEnd, 1))           # no more than a radian in all
    # In a handgun's grip the stack rakes back with it: each round lies on the one below, a little behind it.
    rake = math.tan(nz(ctx.rake, 0))

    def P(s):
        if kappa < 1e-7:
            px, py, th = 0, -s, 0
        else:
            px, py, th = (1 - math.cos(kappa * s)) / kappa, -math.sin(kappa * s) / kappa, kappa * s
        return [px + rake * py, py, th]

    sFunnel = sigma(FUNNEL)

    def inner(s):
        if g.type == "single_stack":
            return d + 1
        if g.type == "double_stack":
            return (1 + 2 * STAGGER) * d + 1
        k = clamp((s - sFunnel) / d, 0, 1)
        return (1 + 2 * STAGGER) * d * (1 + k * k * (3 - 2 * k)) + 1

    def side_z(i, n):
        """Which side of centre a round sits, counting from the bottom of the stack so the top one alternates."""
        b = n - 1 - i
        if g.type == "single_stack":
            return 0
        if g.type == "quad_stack" and i > FUNNEL:
            return [-1.3, 0.5, -0.5, 1.3][b % 4] * d
        return (1 if b % 2 else -1) * STAGGER * d

    # Body: side, front and back walls in short segments along the curve, and the floorplate.
    s0 = -0.6 * d
    segs = 18

    def at(s):
        px, py, th = P(s)
        return Obj(x=xm + px, y=yTop + py, th=th)

    def edge(p, off):
        return [p.x + math.cos(p.th) * off, p.y + math.sin(p.th) * off]

    for k in range(segs):
        sa = s0 + (sEnd - s0) * k / segs
        sb = s0 + (sEnd - s0) * (k + 1) / segs
        a = at(sa)
        b = at(sb)
        w = inner((sa + sb) / 2)
        hl = Lx / 2
        side = prism([edge(a, -hl - WALL), edge(a, hl + WALL), edge(b, hl + WALL), edge(b, -hl - WALL)], WALL)
        magazine.append((side, translation(0, 0, w / 2 + WALL / 2)))
        magazine.append((side, translation(0, 0, -w / 2 - WALL / 2)))
        for sgn in (1, -1):
            magazine.append((prism([edge(a, sgn * hl), edge(a, sgn * (hl + WALL)), edge(b, sgn * (hl + WALL)), edge(b, sgn * hl)], w),
                             translation(0, 0, 0)))
    e = at(sEnd)
    magazine.append((box(Lx + 2 * WALL + 4, 3.5, inner(sEnd) + 2 * WALL + 3), chain(translation(e.x, e.y - 1.5, 0), rotation_z(e.th))))
    # Feed lips: the walls turn in over the top round's rear.
    lipY = yTop + 0.5 * d + 0.4
    lipW = max(0.5, (inner(0) - 0.55 * d) / 2)
    for sgn in (1, -1):
        magazine.append(box_at(Lx * 0.45, 1, lipW, xm - Lx * 0.27, lipY, sgn * (inner(0) / 2 - lipW / 2)))

    meshes.follower = box_mesh(Lx - 1.5, 4, (1 + 2 * STAGGER) * d - 0.6, 0, 0, 0)

    def follower(n, lift):
        p = at(sigma(n - 1) + 0.5 * d + 2 if n > 0 else -0.5 * d + 2)
        return chain(translation(p.x, p.y - layout.lowered(lift), 0), rotation_z(p.th))

    layout.follower = follower

    def rounds(n, lift):
        out = []
        dy = layout.lowered(lift)
        for i in range(n):
            z = side_z(i, n)
            if i == 0:
                out.append(Obj(round=True, m=chain(translation(headX, yTop - dy, z), rotation_z(g.angle * lift))))
                continue
            p = at(sigma(i))
            out.append(Obj(round=True, m=chain(translation(p.x, p.y - dy, z), rotation_z(p.th), translation(-oal / 2, 0, 0))))
        return out

    layout.rounds = rounds
    layout.width = inner(0) + 2 * WALL
    layout.depth = yTop - e.y
    layout.rake = nz(ctx.rake, 0)
    return result()


def box_mesh(sx, sy, sz, x, y, z):
    """A box mesh centred at (x, y, z)."""
    b = box(sx, sy, sz)
    # JS adds x, y, z to the Float32Array's entries: each sum is rounded to float32 once, when it is stored.
    p = b.positions.astype(np.float64)
    p[0::3] += x
    p[1::3] += y
    p[2::3] += z
    return Mesh(p, b.normals, b.indices)


def build_belt(gun, ctx, g, o):
    """The belt's tray, the hinged top cover, and the feed lever, slide and cam that draw it. The
    belt itself is a hanging chain the range simulates (range.js): the links in the tray are held
    there, the rest hangs `belt_hang` from the tray's edge and lies on the ground beyond.
    """
    headX, xm, steel, meshes, cam, layout, f = o.headX, o.xm, o.steel, o.meshes, o.cam, o.layout, o.f
    d, oal = g.d, g.oal
    pitch = LINK_PITCH * d
    yB = g.drop
    trayLen = ctx.recR + 2 * pitch
    # The belt comes in from the left (-z); a dual feed has a second from the right, and feeds from the
    # selected one. fs is the feeding belt's side.
    sides = [-1, 1] if g.dual else [-1]
    fs = 1 if (g.dual and f.select == "right") else -1

    def point(u, side=None):
        """Where the link u mm along the belt from the feed position lies, on side `side`: in the tray, or beyond its edge (rising, held up to it)."""
        if side is None:
            side = fs
        if u <= trayLen:
            return [headX, yB, side * u]
        return [headX, yB + 0.35 * (u - trayLen), side * u]

    # Trays under the rounds (open over the bolt at the feed position) and the cover over them,
    # hinged at its front to swing up for a new belt.
    trayY = yB - d / 2 - 1.2
    trayFrom = 0.6 * pitch
    for s in sides:
        zc = s * (trayFrom + trayLen) / 2
        w = trayLen - trayFrom
        steel.append(box_at(oal, 1.5, w, xm, trayY, zc))
        steel.append(box_at(oal * 0.3, 3, w, xm + oal * 0.3, trayY + 1.5, zc))   # cartridge guide
    coverY = yB + d / 2 + 4
    coverLen = oal + 26
    coverFrom = trayLen + 2 if g.dual else 2 * pitch
    coverTo = -trayLen - 2
    meshes.cover = box_mesh(coverLen, 3, coverFrom - coverTo, xm - 6, coverY, (coverFrom + coverTo) / 2)
    hingeX = xm - 6 + coverLen / 2
    hingeY = coverY + 1.5

    # The ground the rest of the belt lies on, belt_hang below the tray, beside the gun (both sides for a dual feed).
    hang = nz(f.belt_hang, 0.25) * MM
    floor = yB - hang - d / 2
    far = trayLen + g.capacity * pitch + 60
    if g.dual:
        meshes.ground = box_mesh(oal + 80, 6, 2 * far, xm, floor - 3, 0)
    else:
        meshes.ground = box_mesh(oal + 80, 6, far - trayLen, xm, floor - 3, -(trayLen + far) / 2)

    # A link: two clips round the case body and a loop out to the next one.
    r = ctx.dims.baseR
    x1 = 0.2 * oal
    x2 = 0.45 * oal
    meshes.link = merge_local([
        lathe(tube_profile(r + 0.05, r + 0.6, x1, x1 + 3), 32),
        lathe(tube_profile(r * 0.95, r * 0.95 + 0.55, x2, x2 + 3), 32),
        box_mesh(x2 + 3 - x1, 0.6, pitch - 2 * r + 1.5, (x1 + x2 + 3) / 2, -r * 0.3, -(pitch / 2)),
    ])

    # Feed slide and pawl (moves towards the middle as the cam draws the belt), and the lever that drives it.
    slideX = xm + 0.15 * oal
    ySlide = yB + d / 2 + 1.6
    meshes.feedSlide = merge_local([
        box_mesh(16, 1.4, 3 * pitch, slideX, ySlide, fs * pitch),
        box_mesh(10, 0.55 * d, 1.6, slideX, ySlide - 0.3 * d, fs * 1.5 * pitch),
    ])
    studX = headX - 8
    xp = studX + 0.4 * (slideX - studX)
    armF = slideX - xp
    camTop = ctx.camTop
    meshes.feedLever = merge_local([
        box_mesh(slideX - studX, 1.6, 3.5, (studX + slideX) / 2 - xp, 0, 0),
        box_mesh(2.4, ySlide - camTop - 0.5, 2.4, studX - xp, -(ySlide - camTop - 0.5) / 2, 0),
        moved(lathe(rod_profile(2.2, -2.5, 1.5), 24), rotation_z(math.pi / 2)),     # pivot pin, upright
    ])
    strokeMM = ctx.stroke
    cs = f.belt_cam_start * MM if f.belt_cam_start is not None else 0.2 * strokeMM
    ce = min(cs + (f.belt_cam * MM if f.belt_cam is not None else 0.35 * strokeMM), 0.95 * strokeMM)

    def lever_angle(frac):
        return fs * math.asin(clamp(frac * pitch / armF, -0.95, 0.95))

    zEnd = (xp - studX) * math.sin(lever_angle(1))
    # The groove on the bolt group the stud rides in (bolt group's own coordinates: travel c puts the
    # stud over x = studX + c): straight, a slant over the cam's travel, straight again.
    if not ctx.chainDriven:
        end = min(studX + strokeMM + 4, ctx.groupFront - 2)
        yRail = camTop + 1.2
        segsXZ = [[studX - 4, 0, studX + cs, 0], [studX + cs, 0, studX + ce, zEnd], [studX + ce, zEnd, max(end, studX + ce + 2), zEnd]]
        for ax, az, bx, bz in segsXZ:
            length = math.hypot(bx - ax, bz - az) or 1
            nx = -(bz - az) / length
            nzv = (bx - ax) / length
            for sgn in (1, -1):
                cam.append(rail_xz(ax + sgn * nx * 2.2, az + sgn * nzv * 2.2, bx + sgn * nx * 2.2, bz + sgn * nzv * 2.2, yRail, 2.4, 1.2))

    def camFrac(travel):
        return clamp((travel - cs) / max(ce - cs, 1e-6), 0, 1)

    def slide(frac):
        return translation(0, 0, -fs * frac * pitch)

    def lever(frac):
        return chain(translation(xp, ySlide, 0), rotation_y(lever_angle(frac)))

    def coverAt(angle):
        """The top cover (and the feed lever and slide in it) swung up `angle` rad about its front hinge."""
        return chain(translation(hingeX, hingeY, 0), rotation_z(-angle), translation(-hingeX, -hingeY, 0))

    def ejectLink():
        return [headX, yB, -fs * pitch]

    layout.pitch = pitch
    layout.cam = [cs, ce]
    layout.drop = yB
    layout.trayLen = trayLen
    layout.point = point
    layout.floor = floor
    layout.rest = floor + d / 2
    layout.sides = sides
    layout.feedSide = fs
    layout.camFrac = camFrac
    layout.slide = slide
    layout.lever = lever
    layout.coverAt = coverAt
    layout.lowered = _zero
    layout.ejectLink = ejectLink
    layout.depth = 0


def build_rack(ctx, g, o):
    """A loader's ready rack: rows of RACK_ROW rounds side by side, noses forwards, heads at ctx.rack.x,
    the first row's first round at (ctx.rack.y, ctx.rack.z) and the rest going on to the left and down.
    The loader takes them from the first slot on, so with n left they are in the last n slots. The
    rack is fixed (it doesn't recoil): its matrices are in the world's frame.
    """
    meshes, layout = o.meshes, o.layout
    d, oal = g.d, g.oal
    at = ctx.rack
    gap = 1.15 * d
    rows = math.ceil(g.capacity / RACK_ROW)
    across = min(g.capacity, RACK_ROW)

    def slot(i):
        return translation(at.x, at.y - math.floor(i / RACK_ROW) * gap, at.z - (i % RACK_ROW) * gap)

    # A shelf under each row, and a stop the noses bear against.
    parts = []
    zc = at.z - (across - 1) * gap / 2
    wz = across * gap + 10
    for r in range(rows):
        y = at.y - r * gap - d / 2 - 3
        parts.append(box_mesh(0.25 * oal, 4, wz, at.x + 0.2 * oal, y, zc))
        parts.append(box_mesh(0.25 * oal, 4, wz, at.x + 0.75 * oal, y, zc))
    parts.append(box_mesh(6, rows * gap + 10, wz, at.x + oal + 8, at.y - (rows - 1) * gap / 2, zc))
    meshes.rack = merge_local(parts)

    def rounds(n, *_):
        count = int(max(0, min(n, g.capacity)))
        return [Obj(round=True, m=slot(g.capacity - n + k)) for k in range(count)]

    def next_round(n):
        """Where the next round is taken from, with n left."""
        return slot(max(g.capacity - n, 0))

    layout.rackStatic = True
    layout.slot = slot
    layout.rounds = rounds
    layout.next = next_round
    layout.lowered = _zero
    layout.depth = 0


def moved(mesh, m):
    """Mesh data under a rigid transform."""
    p = mesh.positions
    n = mesh.normals
    mm = [float(v) for v in m]
    positions = np.zeros(len(p), np.float32)
    normals = np.zeros(len(n), np.float32)
    for i in range(0, len(p), 3):
        x, y, z = float(p[i]), float(p[i + 1]), float(p[i + 2])
        a, b, c = float(n[i]), float(n[i + 1]), float(n[i + 2])
        for k in range(3):
            positions[i + k] = mm[k] * x + mm[4 + k] * y + mm[8 + k] * z + mm[12 + k]
            normals[i + k] = mm[k] * a + mm[4 + k] * b + mm[8 + k] * c
    return Mesh(positions, normals, mesh.indices)


def merge_local(meshes):
    """Merge bare meshes (no transforms)."""
    nv = sum(len(m.positions) for m in meshes)
    ni = sum(len(m.indices) for m in meshes)
    positions = np.zeros(nv, np.float32)
    normals = np.zeros(nv, np.float32)
    indices = np.zeros(ni, np.uint32)
    vo = 0
    io = 0
    for m in meshes:
        positions[vo:vo + len(m.positions)] = m.positions
        normals[vo:vo + len(m.normals)] = m.normals
        indices[io:io + len(m.indices)] = m.indices.astype(np.int64) + vo // 3     # vo is a whole number of vertices
        vo += len(m.positions)
        io += len(m.indices)
    return Mesh(positions, normals, indices)
