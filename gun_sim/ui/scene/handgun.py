"""Handguns for gun.py: pistols (a slide over the barrel, a frame with a raked
grip holding the magazine) and revolvers (a frame round a cylinder that
turns its chambers in line with the barrel). Units are mm, in the gun's
frame: x along the bore from the case head of the round in battery, y up,
z to the right.

Pistols ([appearance] style "1911", "beretta" or "polymer"; any self-loading
action): the slide is the bolt group, a shell round the barrel with the
breech face at x = 0, an ejection port on the right, sights and serrations.
Short recoil moves the barrel with it: "tilt" (Browning: 1911, Glock) has a
hood over the chamber that locks into the port and a lug under it, and the
barrel's breech drops as it unlocks; "block" (Beretta) has a locking block
under the chamber whose wings drop out of the slide. The recoil spring lies
on a guide rod under the barrel, its coils bunching as the slide comes back.
The frame carries the slide on its rails, the dust cover over the spring,
the trigger guard, the trigger and, raked back with the grip, the magazine.
A hammer (1911 spur, Beretta round spur) turns on its pin at the frame's
rear; a striker-fired gun has none.

Revolvers (action "revolver"; style "revolver" or "single_action"): the
cylinder is a ring of chamber walls round a hub (so it is fluted between
them), turning about its axis rC below the bore; the recoil shield behind it
carries the firing pin, the top strap runs over it to the frame's front,
into which the barrel screws a cylinder gap ahead of it. "revolver" is a
double-action frame: the cylinder swings out to the left on its crane, with
an ejector rod and star; a full-length underlug and a ventilated rib on the
barrel. "single_action" is the army's: a fixed cylinder on its base pin, a
loading gate on the right of the recoil shield, the ejector rod in its
housing beside the barrel, and a plow-handle grip.
"""

from __future__ import annotations

import math

from .jsobj import Obj, clamp, nz
from .lathe import lathe
from .mat4 import chain, rotation_x, rotation_y, translation
from .meshops import box_at, cut_x, merge, rod_x
from .shapes import box, prism, rod_profile, torus_profile, tube_profile

MM = 1e3
HANDGUN_STYLES = ["1911", "beretta", "polymer", "revolver", "single_action"]
# As gun_sim/revolver.py.
WEB, WALL, INDEX = 1.5, 1.8, [0.2, 0.85]
COILS = 14           # turns of the recoil spring drawn
RAKE = {"1911": 18, "beretta": 20, "polymer": 22, "revolver": 18, "single_action": 28}   # degrees


def grip_rake(style):
    """How far the grip rakes back (rad) for a style; 0 for a long gun."""
    return ((RAKE.get(style, 0)) * math.pi) / 180


def cylinder_dims(gun, dims):
    """A revolver's cylinder (mm), as gun_sim/revolver.py has it."""
    n = math.floor(nz(gun.feed.capacity if gun.feed is not None else None, 6) + 0.5)
    a = nz(gun.action, Obj())
    bar = gun.barrel
    rim = max(2 * dims.rimR, 2 * dims.baseR)
    rC = a.cylinder_radius * MM if a.cylinder_radius is not None else (2 * dims.rimR + WEB) / (2 * math.sin(math.pi / n))
    Lc = bar.cylinder_length * MM if bar.cylinder_length is not None else gun.case.overall_length * MM + 1
    return Obj(n=n, rC=rC, Ro=rC + rim / 2 + WALL, Lc=Lc, gap=nz(bar.cylinder_gap, 0) * MM, index=INDEX)


def revolver_barrel(c):
    """A revolver's barrel: from the cylinder gap (its forcing cone) to the muzzle."""
    boreR, muzzleX, barrelR, style = c.boreR, c.muzzleX, c.barrelR, c.style
    cyl = c.cyl
    x0 = cyl.Lc + cyl.gap
    cone = max(1.2, nz(c.leade, 5) * 0.12 * boreR)
    crown = min(0.8, (barrelR(muzzleX) - boreR) * 0.3)
    pts = []
    for k in range(13):
        x = x0 + ((muzzleX - x0) * k) / 12
        pts.append([barrelR(x), x])
    tube = lathe([
        [[boreR + cone, x0], [barrelR(x0), x0]],
        pts,
        [[barrelR(muzzleX), muzzleX], [boreR + crown, muzzleX]],
        [[boreR + crown, muzzleX], [boreR, muzzleX - crown]],
        [[boreR, muzzleX - crown], [boreR, x0 + 4]],
        [[boreR, x0 + 4], [boreR + cone, x0]],                # the forcing cone
    ], 96)
    parts = [tube]
    rB = barrelR(muzzleX)
    length = muzzleX - x0
    if style == "single_action":
        # A blade front sight.
        parts.append(prism([[muzzleX - 12, rB - 1], [muzzleX - 3, rB - 1], [muzzleX - 5, rB + 6], [muzzleX - 10, rB + 6]], 2.2))
    else:
        # Full-length underlug shrouding the ejector rod, and a ventilated rib on top.
        lugTop = -rB * 0.5
        lugBot = -(cyl.rC + 0.15 * cyl.Ro)
        parts.append(box_at(length, lugTop - lugBot, 2 * rB * 0.85, x0 + length / 2, (lugTop + lugBot) / 2, 0))
        ribY = rB + 1.2
        posts = max(3, math.floor(length / 22 + 0.5))
        parts.append(box_at(length, 1.6, 2 * rB * 0.7, x0 + length / 2, ribY + 4, 0))
        for k in range(posts + 1):
            parts.append(box_at(4, 4.2, 2 * rB * 0.7, x0 + 2 + ((length - 4) * k) / posts, ribY + 1.6, 0))
        parts.append(prism([[muzzleX - 14, ribY + 4.8], [muzzleX - 2, ribY + 4.8], [muzzleX - 2, ribY + 10], [muzzleX - 9, ribY + 10]], 2.6))
    return merge(*parts)


def handgun_receiver(c):
    """
    Dimensions of the slide (a pistol) or the frame round the cylinder (a revolver), before the feed is
    known, and the values gun.js keeps for the rest of the gun (recR, boltRear, ...).
    """
    d, oal, boltR, breechR, muzzleX, style = c.d, c.oal, c.boltR, c.breechR, c.muzzleX, c.style
    if c.revolver:
        cyl = c.cyl
        shield = max(4, 0.35 * d.rimR * 2)
        top = cyl.Ro - cyl.rC                                    # the cylinder's top, over the bore
        return Obj(
            revolver=True, cyl=cyl, shield=shield, top=top, recR=cyl.Ro, boltRear=-shield + 24 - 8,
            portFront=cyl.Lc, portRearL=-shield - 30,
            bridgeRear=-shield - 30, magTop=-cyl.rC - cyl.Ro, frontOfReceiver=cyl.Lc + cyl.gap + 14,
            yGas=top + 6, yTube=top + 6,
        )
    wide = 1.1 if style == "polymer" else 1
    bw = max(boltR + 4, breechR + 2.6) * wide                    # half the slide's width
    yT = max(breechR + 3, boltR + 4.5) * (1.05 if style == "polymer" else 1)
    yB = -(max(boltR, breechR) + 6)
    xF = muzzleX + (1.5 if style == "1911" else (-1 if style == "beretta" else 0))
    xR = -(2 * oal + 10)
    return Obj(
        pistol=True, bw=bw, yT=yT, yB=yB, xF=xF, xR=xR, portA=-4, portB=d.length + 5,
        recR=bw, boltRear=xR + 24, portFront=d.length + 5, portRearL=-(oal + 20), bridgeRear=xR, magTop=yB,
        frontOfReceiver=xF, yGas=yT, yTube=yT,
    )


def hammer_mesh(length, w, t, spur, round_):
    """A hammer: arm up from its pin, the head (its face forwards, at the top) and a spur back from it."""
    headH = max(5, length * 0.28)
    parts = [
        box_at(w, length - headH / 2, t, 0, (length - headH / 2) / 2, 0),
        box_at(w * 1.4, headH, t, w * 0.2, length - headH / 2, 0),
        (lathe(rod_profile(w * 0.45, -t * 0.7, t * 0.7), 24), rotation_y(-math.pi / 2)),     # the pin
    ]
    if round_:
        # A rounded spur with a hole through it (Beretta's).
        parts.append((lathe(torus_profile(spur * 0.45, spur * 0.18), 24),
                      chain(translation(-spur * 0.6, length + spur * 0.05, 0), rotation_y(math.pi / 2))))
    else:
        parts.append(prism([[0, length - headH], [0, length], [-spur, length + spur * 0.35], [-spur, length + spur * 0.1]], t * 0.9))
    return Obj(mesh=merge(*parts), headH=headH)


def trigger_mesh(x, y, h, w):
    """A trigger blade hanging from (x, y), curved back towards its foot."""
    return merge(prism([[x + 2.4, y + 3], [x - 2.4, y + 3], [x - 3.2, y - h * 0.55], [x - 0.6, y - h], [x + 1.6, y - h * 0.6]], w))


def guard_parts(x0, x1, y0, drop, w, t=3):
    """A rounded-rectangle trigger guard below the frame from x0 to x1, hanging `drop` below y0."""
    return [
        box_at(x1 - x0, t, w, (x0 + x1) / 2, y0 - drop + t / 2, 0),
        prism([[x1 - t, y0 - drop], [x1, y0 - drop], [x1 + t * 0.6, y0], [x1 - t * 0.4, y0]], w),
    ]


def build_handgun_frame(c, R, feed):
    """
    The frame, grip, trigger guard and the fixed parts of a handgun, once the feed (a pistol's magazine,
    raked in the grip) is known. Returns {steel, furniture, wood, bright, pivotX, buttX, cgX, recR, ...}.
    """
    act, style, pivotY = c.act, c.style, c.pivotY
    out = Obj(steel=[], furniture=[], wood=[], bright=[])
    rake = grip_rake(style)
    tan = math.tan(rake)
    if R.revolver:
        return revolver_frame(c, R, out, tan)
    bw, yT, yB, xF, xR = R.bw, R.yT, R.yB, R.xF, R.xR
    d, oal = c.d, c.oal
    # The recoil spring's guide rod under the barrel, and the frame round it (the dust cover).
    springR = max(3, 0.32 * c.breechR)
    ySpring = -(c.muzzleR + springR + 0.8)
    coverBottom = min(yB - 6, ySpring - springR - 2.2)
    xD = xF - (42 if style == "1911" else (30 if style == "beretta" else 10))
    headX = feed.headX
    magBack = headX - 2
    magFront = headX + oal + 3
    frame = out.steel if style == "1911" else out.furniture
    frame.extend(cut_x(xR + 6, xD, magBack - 1, magFront + 1,
                       lambda a, b: box_at(b - a, yB - coverBottom, 2 * bw - 1, (a + b) / 2, (yB + coverBottom) / 2, 0)))
    # Rails the slide rides on: a lip each side.
    for s in (1, -1):
        frame.append(box_at(xD - xR - 10, 1.5, 1.4, (xD + xR + 4) / 2, yB + 0.75, s * (bw - 1.6)))
    if style == "polymer":
        rail = max(xD - d.length - 30, 10)
        frame.append(box_at(rail, 3, 2 * bw - 6, xD - rail / 2, coverBottom - 1.5, 0))   # accessory rail
    # The grip, raked back round the magazine, from under the frame down past its floorplate.
    y0 = coverBottom
    yBot = feed.geo.drop - feed.depth - 4
    H = y0 - yBot
    front0 = magFront + 3
    back0 = magBack - (9 if style == "1911" else 7)
    gw = 2 * bw * (1.05 if style == "polymer" else 0.95)
    grip = [[front0, y0], [front0 - tan * H, yBot], [back0 - tan * H - 2, yBot], [back0, y0]]
    frame.append(prism(grip, gw))
    # The frame's ears either side of the hammer (or striker) behind the slide, and the tang over the web
    # of the hand under them (a 1911's grip safety, a beavertail on the rest).
    slot = 4.2
    for s in (1, -1):
        frame.append(box_at(xR + 6 - (xR - 12), yT - 4 - y0, bw - slot, (xR + 6 + xR - 12) / 2, (yT - 4 + y0) / 2, s * (bw + slot) / 2))
    tang = [[back0 + 2, y0 + 0.5], [back0 - 2 - tan * 14, y0 - 14], [xR - 16, y0 - 3], [xR - 14, y0 + 0.5]]
    target = out.steel if style == "1911" else frame
    target.append(prism(tang, gw * 0.8))
    # Grip panels: walnut on a 1911, black plastic on a Beretta; the polymer frame's is moulded in.
    if style != "polymer":
        inset = 4
        panel = [[front0 - 2, y0 - inset], [front0 - 2 - tan * (H - 2 * inset), yBot + inset],
                 [back0 + 2 - tan * (H - 2 * inset), yBot + inset], [back0 + 2, y0 - inset]]
        for s in (1, -1):
            (out.wood if style == "1911" else out.furniture).append((prism(panel, 2.4), translation(0, 0, s * (gw / 2 + 1.1))))
    else:
        for k in range(1, 8):
            y = y0 - (H * k) / 8
            for s in (1, -1):
                frame.append((prism([[front0 - 3 - tan * (y0 - y), y], [back0 + 3 - tan * (y0 - y), y],
                                     [back0 + 3 - tan * (y0 - y + 1.2), y - 1.2], [front0 - 3 - tan * (y0 - y + 1.2), y - 1.2]], 0.8),
                              translation(0, 0, s * (gw / 2 + 0.3))))
    # The trigger guard and trigger.
    gx0 = front0 - 2
    gx1 = front0 + (40 if style == "polymer" else 44)
    drop = 22 if style == "1911" else 24
    frame.extend(guard_parts(gx0, gx1, y0, drop, 6))
    tx = front0 + 14
    out.trigger = trigger_mesh(0, 0, drop - 6, 5 if style == "1911" else 6)
    out.triggerAt = Obj(x=tx, y=y0)
    # The slide stop on the left over the trigger, a 1911's thumb safety, the magazine release.
    out.steel.append(box_at(18, 4, 1.6, tx + 6, y0 + 5, -(bw + 0.8)))
    if style == "1911":
        out.steel.append(box_at(12, 4, 1.6, back0 + 6, y0 + 6, -(bw + 0.8)))
    if style == "beretta":
        out.bright.append(box_at(8, 3, 1.6, tx - 6, yB - 3, -(bw + 0.8)))   # the takedown lever
    frame.append(box_at(5, 5, 2, front0 - 4, y0 - 4, -(gw / 2 + 0.5)))
    # Spring and guide rod.
    out.spring = Obj(x0=d.length + 8, x1=xF - (6 if style == "beretta" else 8), y=ySpring, r=springR, n=COILS)
    out.steel.append(rod_x(springR * 0.45, out.spring.x0 - 4, out.spring.x1 - 6, ySpring))
    out.steel.append(box_at(4, 2 * springR, 2 * springR, out.spring.x0 - 2, ySpring, 0))      # the guide rod's head
    out.coil = lathe(torus_profile(springR - 0.5, 0.55), 20)
    # Where the gun pivots in the hand: the web of the hand against the back of the grip at bore_height
    # below the bore; its centre of mass cg_distance ahead of that.
    yWeb = clamp(pivotY, yBot + 10, y0)
    out.pivotX = back0 - tan * (y0 - yWeb) - 2
    out.pivotY = yWeb
    out.cgX = out.pivotX + nz(act.cg_distance, 0.04) * MM
    out.buttX = min(xR - 6, back0 - tan * H - 4)
    out.recR = 0.35 * (yT - yBot)
    out.gripBottom = yBot
    out.rake = rake
    return out


def revolver_frame(c, R, out, tan):
    d, style, pivotY, breechR = c.d, c.style, c.pivotY, c.breechR
    cyl, shield, top = R.cyl, R.shield, R.top
    saa = style == "single_action"
    rC, Ro, Lc, gap = cyl.rC, cyl.Ro, cyl.Lc, cyl.gap
    yAxis = -rC
    finish = out.steel if saa else out.bright
    front = Lc + gap
    yFrameBot = yAxis - Ro - 1
    # Recoil shield behind the cylinder (a gate's notch on the right of a single action's).
    finish.append((lathe(rod_profile(Ro * 0.97, -shield, -0.35, 0.8), 64), translation(0, yAxis, 0)))
    # Top strap over the cylinder, and the frame's front round the barrel's shank.
    strapW = max(Ro * 0.45, breechR + 1)
    finish.append(box_at(front + 14 + shield, 5.5, 2 * strapW, (front + 14 - shield) / 2, top + 3.4, 0))
    finish.append(box_at(14, top + 6 - (yAxis - Ro * 0.45), 2 * max(strapW, breechR + 3), front + 7, (top + 6 + yAxis - Ro * 0.45) / 2, 0))
    # The frame under the cylinder, and behind it round the hammer (two side plates with the hammer between).
    finish.append(box_at(front + 14 + shield + 8, 7, 2 * Ro * 0.62, (front + 14 - shield - 8) / 2, yFrameBot - 3.5, 0))
    rear0, rear1, hw, slot = -shield, -shield - 30, Ro * 0.45, 4.6
    for s in (1, -1):
        finish.append(box_at(rear0 - rear1, top + 6 - yFrameBot + 7, hw - slot, (rear0 + rear1) / 2, (top + 6 + yFrameBot - 7) / 2, s * (hw + slot) / 2))
    # The grip frame, raked down and back, and the grips round it.
    y0 = yFrameBot - 7
    H = 92 if saa else 98
    g0, g1 = -shield - 4, -shield - 36
    yBot = y0 - H
    flare = 8 if saa else 3
    grip = [[g0, y0], [g0 - tan * H + flare, yBot], [g1 - tan * H - flare, yBot], [g1, y0]]
    finish.append(prism(grip, 2 * hw * 0.7))
    pad = [[g0 + 2, y0 - 2], [g0 - tan * H + flare + 2.5, yBot - 1], [g1 - tan * H - flare - 2.5, yBot - 1], [g1 - 3, y0 + 2]]
    if saa:
        out.wood.extend([(prism(pad, 3.5), translation(0, 0, s * (hw * 0.7 + 1.6))) for s in (1, -1)])
    else:
        out.furniture.append(prism(pad, 2 * hw * 0.7 + 7))
    # The trigger guard and trigger.
    gx0 = g0 - 4
    gx1 = g0 + (34 if saa else 40)
    drop = 26 if saa else 28
    finish.extend(guard_parts(gx0, gx1, y0, drop, 6))
    out.trigger = trigger_mesh(0, 0, drop - 7, 6)
    out.triggerAt = Obj(x=g0 + 12, y=y0)
    # The firing pin through the shield, and its bushing (a single action's is on the hammer's face).
    if saa:
        out.firingPin = merge(rod_x(0.6, -shield + 0.5, -shield + 1))
    else:
        out.firingPin = merge(rod_x(1.0, -shield - 0.6, -0.8), rod_x(2.2, -shield, -shield + 1))
    if saa:
        # The base pin along the cylinder's axis, from the frame's front, and its catch.
        out.steel.append(rod_x(2.6, -1, front + 18, yAxis))
        out.steel.append(box_at(6, 5, 5, front + 16, yAxis - 4, 4))
        # The ejector rod's housing beside the barrel, lined up with the chamber at the loading gate.
        a = c.gateAngle
        gy = yAxis + rC * math.cos(a)
        gz = rC * math.sin(a)
        out.steel.append((lathe(tube_profile(2.0, 3.6, front + 2, front + 0.55 * (c.muzzleX - front)), 32), translation(0, gy, gz)))
        out.rod = Obj(y=gy, z=gz, x0=front + 2)
        out.ejectorRod = merge(rod_x(1.7, -c.oal * 0.0, c.oal * 1.3), box_at(6, 4, 4, c.oal * 1.3 + 2, -3.5, 1.5))
        # The loading gate, hinged at its lower edge, over the chamber on the right.
        out.gate = merge(box_at(4, 2 * d.rimR + 2, 3, -shield / 2 - 0.3, 0, 0))
        out.gateAt = Obj(x=0, y=gy, z=gz + max(d.rimR, d.baseR) * 0.6 + 1.5)
    else:
        # The crane under the cylinder's front, carrying it out to the left; the ejector rod along its axis.
        out.crane = merge(box_at(5, Ro * 0.9, 6, Lc + 1.8, -Ro * 0.45, -Ro * 0.25),
                          (lathe(tube_profile(2.7, 4.2, Lc + 0.3, Lc + gap + 10), 32), translation(0, 0, 0)))
        ej = min(0.9 * (c.muzzleX - front), 50)
        out.ejector = merge(rod_x(2.2, Lc, Lc + ej), rod_x(3.2, Lc + ej, Lc + ej + 5))
        out.craneAt = Obj(y=yAxis - Ro * 0.9, z=-Ro * 0.5, out=1.25)   # its pivot, under and left of the cylinder
        # Rear sight on the strap, the cylinder latch on the left.
        out.bright.append(box_at(10, 4, 8, -shield + 6, top + 8, 0))
        out.steel.append(box_at(10, 4, 2, -shield - 10, yAxis + 3, -(hw + 1)))
    # The web of the hand against the back of the grip, bore_height below the bore.
    yWeb = clamp(pivotY, yBot + 10, y0)
    out.pivotX = g1 - tan * (y0 - yWeb) - 2
    out.pivotY = yWeb
    out.cgX = out.pivotX + nz(c.act.cg_distance, 0.06) * MM
    out.buttX = g1 - tan * H - 6
    out.recR = 0.35 * (top + 10 - yBot)
    out.gripBottom = yBot
    out.rake = math.atan(tan)
    return out


def build_pistol_parts(c, R):
    """
    A pistol's moving parts: the slide (the bolt group's shell), the bolt (the extractor and breech face, bright
    steel), the short-recoil barrel and a locking block, and the hammer. Returns meshes and layout.
    """
    d, style, barrel, deviceMesh = c.d, c.style, c.barrel, c.deviceMesh
    breechR, muzzleR, act, kind = c.breechR, c.muzzleR, c.act, c.kind
    bw, yT, yB, xF, xR, portA, portB = R.bw, R.yT, R.yB, R.xF, R.xR, R.portA, R.portB
    wall = 2.4
    open_ = style == "beretta"
    parts = []

    def plate(a, b, w=None, z=0):
        if w is None:
            w = 2 * bw
        return box_at(b - a, 3, w, (a + b) / 2, yT - 1.5, z)

    # Top: a 1911's closed over the port (it opens only on the side); a Beretta's only over the breech and
    # a bridge at the front sight, the barrel bare between; the rest open over the port on the right.
    if open_:
        parts.extend([plate(xR, portA), plate(xF - 16, xF)])
    elif style == "1911":
        parts.append(plate(xR, xF))
    else:
        parts.extend(cut_x(xR, xF, portA, portB, lambda p, q: plate(p, q)))
        parts.append(plate(portA, portB, bw * 0.9, -bw * 0.55))
    # Sides: the right one cut for the ejection port; a Beretta's cut down along its open top.
    yPort = -breechR * 0.2 if open_ else -breechR * 0.35
    low = breechR * 0.25

    def wall_seg(s, a, b, top):
        return box_at(b - a, top - yB, wall, (a + b) / 2, (top + yB) / 2, s * (bw - wall / 2))

    runs = [[xR, portB, yT], [portB, xF - 16, low], [xF - 16, xF, yT]] if open_ else [[xR, xF, yT]]
    for s in (1, -1):
        for a, b, top in runs:
            parts.extend(cut_x(a, b, portA if s > 0 else 1e9, portB if s > 0 else 1e9, lambda p, q: wall_seg(s, p, q, top)))
    parts.append(wall_seg(1, portA, portB, yPort))
    # The breech block behind the breech face, round the firing pin (the striker's channel is left open in the cutaway).
    parts.append(box_at(-0.3 - xR, yT - yB - 3, 2 * (bw - wall), (xR - 0.3) / 2, (yT + yB - 3) / 2, 0))
    # The nose round the muzzle: a 1911's bushing, the others' solid front.
    hb = muzzleR + 0.35
    if style == "1911":
        # The bushing round the muzzle, and the housing of the recoil spring's plug under it.
        parts.append(lathe(tube_profile(hb, min(bw, yT) - 0.3, xF - 14, xF + 1.5), 48))
        parts.append(box_at(14, -hb - yB, 2 * bw, xF - 7, (-hb + yB) / 2, 0))
    else:
        parts.append(box_at(14, yT - hb, 2 * bw, xF - 7, (yT + hb) / 2, 0))
        parts.append(box_at(14, -hb - yB, 2 * bw, xF - 7, (-hb + yB) / 2, 0))
        for s in (1, -1):
            parts.append(box_at(14, 2 * hb, bw - hb, xF - 7, 0, s * (bw + hb) / 2))
    # Sights and the cocking serrations at the rear.
    parts.append(box_at(7, 5, 2 * bw * 0.7, xR + 10, yT + 2.5, 0))
    parts.append(prism([[xF - (10 if open_ else 9), yT], [xF - 3, yT], [xF - 4, yT + 5.5], [xF - 8, yT + 5.5]], 2.6))
    for k in range(7):
        for s in (1, -1):
            parts.append(box_at(1.2, (yT - yB) * 0.8, 0.5, xR + 6 + 2.6 * k, (yT + yB) / 2, s * (bw + 0.2)))
    if style == "beretta":
        for s in (1, -1):
            parts.append(box_at(9, 3.5, 2, xR + 18, yT - 6, s * (bw + 1)))   # safety/decocker
    slide = merge(*parts)
    # The bolt: an extractor along the right, its claw at the breech face.
    bolt = merge(box_at(-xR * 0.45, 3, 1.2, xR * 0.225, 1.5, bw - wall - 0.2), box_at(1.4, 2.2, 1.6, 0.5, 0.6, d.rimR + 0.2))
    # The barrel: its hood (over the chamber, locking in the port) and the lug or block under it.
    barrelMesh = None
    lock = None
    lockDrop = 0
    tilt = None
    if kind == "short_recoil":
        hood = box_at(portB - 1 - c.rearX, yT - 3 - breechR * 0.4, 2 * breechR * 0.95, (portB - 1 + c.rearX) / 2, (yT - 3 + breechR * 0.4) / 2, 0)
        extra = [hood]
        if nz(act.locking, "block") == "tilt":
            # A lug under the chamber, on a link (1911) or against a cam (the rest); the breech drops about the bushing.
            extra.append(prism([[d.length * 0.25, -breechR + 1], [d.length + 8, -breechR + 1], [d.length + 4, -breechR - 6], [d.length * 0.4, -breechR - 6]], breechR))
            tilt = Obj(x=xF - 10, drop=max(1.6, breechR * 0.18))
        else:
            lh = 3.4
            lock = merge(box_at(10, lh, 2 * bw - 2 * wall - 0.4, d.length * 0.7, -breechR - lh / 2 + 1.2, 0))
            lockDrop = lh
        barrelMesh = merge(barrel, *([deviceMesh] if deviceMesh is not None else []), *extra)
    # The hammer at the frame's rear, its face on the firing pin.
    hammer = None
    hammerAt = None
    if act.hammer:
        sear = (nz(act.hammer_angle, 60) * math.pi) / 180
        length = clamp((nz(act.hammer_cock_travel, 0.012) * MM) / math.sin(min(sear * 1.15, math.pi / 2)), 14, 26)
        w = 5.5
        t = min(7.5, 2 * bw * 0.4)
        h = hammer_mesh(length, w, t, 9 if style == "beretta" else 10, style == "beretta")
        hammer = h.mesh
        hammerAt = Obj(px=xR - w * 0.9, py=-length + h.headH / 2, sear=sear)
    return Obj(slide=slide, bolt=bolt, barrelMesh=barrelMesh, lock=lock, lockDrop=lockDrop, tilt=tilt,
               hammer=hammer, hammerAt=hammerAt)


def build_revolver_parts(c, R):
    """The meshes of a revolver's cylinder (local: its axis on x, chamber 0 at +y, rC out), and its hammer."""
    d, style, act = c.d, c.style, c.act
    cyl = R.cyl
    n, rC, Ro, Lc = cyl.n, cyl.rC, cyl.Ro, cyl.Lc
    saa = style == "single_action"
    hole = d.baseR + 0.05
    rimHole = d.rimR + 0.15
    wallR = Ro - rC
    parts = []
    for k in range(n):
        a = (k * 2 * math.pi) / n
        y = rC * math.cos(a)
        z = rC * math.sin(a)
        # Each chamber: counterbored for the rim at the rear, the case's bore, and the throat.
        parts.append((lathe([
            [[rimHole, 0], [wallR - 0.6, 0]], [[wallR - 0.6, 0], [wallR, 0.6]], [[wallR, 0.6], [wallR, Lc - 0.6]],
            [[wallR, Lc - 0.6], [wallR - 0.6, Lc]], [[wallR - 0.6, Lc], [c.boreR, Lc]], [[c.boreR, Lc], [c.boreR, d.length + 1]],
            [[c.boreR, d.length + 1], [hole, d.length]], [[hole, d.length], [hole, d.rimT]], [[hole, d.rimT], [rimHole, d.rimT]],
            [[rimHole, d.rimT], [rimHole, 0]],
        ], 40), translation(0, y, z)))
    # The hub between the chambers, the ratchet behind it, and (a double action's) the ejector star in its face.
    parts.append(lathe(tube_profile(3.0, rC * 0.62, 0.2, Lc - 0.2), 48))
    parts.append(lathe(tube_profile(2.4, rC * 0.45, -1.4, 0.2), 24))
    cylinder = merge(*parts)
    star = None
    if not saa:
        star_parts = [lathe(tube_profile(2.6, rC * 0.55, -0.05, d.rimT * 0.9), 6)]
        for k in range(n):
            a = (k * 2 * math.pi) / n
            star_parts.append((box(d.rimT * 0.9, rC * 0.5, 3), chain(rotation_x(a), translation(d.rimT * 0.45, rC * 0.55, 0))))
        star = merge(*star_parts)
    # The hammer: big, behind the shield, its nose (a single action's firing pin) on the primer.
    sear = (nz(act.hammer_angle, 55) * math.pi) / 180
    length = 30 if saa else 27
    w = 7
    t = 7 if saa else 8
    h = hammer_mesh(length, w, t, 15 if saa else 11, False)
    parts2 = [h.mesh]
    if saa:
        parts2.append(rod_x(0.9, w * 0.9, w * 0.9 + R.shield + 0.4, length - h.headH / 2))   # the firing pin on its face
    hammer = merge(*parts2)
    hammerAt = Obj(px=-R.shield - w * 0.9 - 0.5, py=-length + h.headH / 2, sear=sear)
    return Obj(cylinder=cylinder, star=star, hammer=hammer, hammerAt=hammerAt)
