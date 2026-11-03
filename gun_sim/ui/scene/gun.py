"""Procedural rifle around the cartridge: a barrel (chamber, throat, bore and
crown cut to fit the case), a receiver, the parts of the action that move,
and furniture whose butt sits where [action] puts the shoulder (cg_distance
behind the centre of mass, bore_height below the bore).

The moving parts follow [action] type:
* bolt: a two-lug rotating bolt with a handle, extractor and firing pin.
* gas: a carrier with an op rod running forward to a piston in the gas
  cylinder over the gas block (at the gas port), and a bolt head that turns
  in it (two lugs in an AK, six or seven otherwise).
* direct_impingement: no piston; a gas tube runs from the gas block back to
  a key on top of the carrier, and a seven-lug bolt head turns in it.
* blowback: a plain heavy bolt with a charging knob.
* short_recoil: the barrel (and its extension) is its own part and recoils
  with the bolt until it stops; a locking block under the bolt drops out of
  it as it does.
* roller_delayed / lever_delayed: a light bolt head and a carrier behind it
  that runs ahead of it while the delay lasts; two rollers come in from the
  sides of the head, or a lever on top of it tips back.
* gas_delayed: a sleeve around the barrel, tied to the bolt by two rods,
  whose front closes on a piston ring on the barrel just ahead of the port.

With action.hammer, a hammer on a pivot behind the bolt group turns as the
action simulation has it.
[appearance] style dresses it: "rifle" a sporting stock round a turned
receiver; "ar15" an aluminium upper and lower, rail, A-frame front sight,
round handguard, buffer tube and collapsible stock; "ak" a stamped receiver
and dust cover, rear sight block, gas tube with its wooden handguards and a
wooden stock. A muzzle device is turned from the same dimensions the 2D
solver draws (gun_sim/devices.py). The magazine or belt is [feed]'s, built
by feed.js. Handguns ("1911", "beretta", "polymer"; and any revolver,
"revolver" or "single_action") are handgun.js's: a pistol's slide, frame
and raked grip, or a revolver's frame, cylinder and barrel; they pivot in
the hand at the web of the grip.

Units are millimetres. x runs along the bore towards the muzzle, with x = 0
at the case head of a chambered round (= the bolt face when the bolt is
closed); y is up and z is to the right, where the bolt handle and the
ejection port are.
"""

from __future__ import annotations

import math

from .autoloader import build_autoloader
from .cartridge import build_cartridge, round_layout, round_meshes
from .feed import build_feed, feed_geometry
from .handgun import (HANDGUN_STYLES, build_handgun_frame, build_pistol_parts, build_revolver_parts,
                      cylinder_dims, grip_rake, handgun_receiver, revolver_barrel)
from .jsobj import Obj, clamp, nz
from .lathe import lathe
from .mat4 import chain, rotation_x, rotation_y, rotation_z, translation
from .meshops import bake, box_at, cut_x, grip_at, merge, rod_x, rod_y, scaled
from .rotary import build_rotary
from .shapes import box, prism, rod_profile, sphere_profile, torus_profile, tube_profile

MM = 1e3
# As gun_sim/action.py fills them in: unlock travel (mm; carrier travel for a delayed blowback) and delay ratio.
UNLOCK = {"gas": 6, "direct_impingement": 7, "short_recoil": 3, "roller_delayed": 5, "lever_delayed": 6, "chain": 5}
CHAIN_PITCH = 12.7   # mm, a chain gun's drive chain (half-inch roller chain)
GATE_ANGLE = math.pi / 3   # a single-action revolver's loading gate: the chamber this far round from the top, to the right
DELAY_RATIO = {"roller_delayed": 4, "lever_delayed": 6}


def chain_track(gun, stroke):
    """
    A chain gun's track as gun_sim/action.py chain_track() has it (mm): its legs from the firing point,
    in the middle of the front dwell. Returns {width, radius, stroke, perimeter, legs, at(q) -> {s, x, y, angle}}
    where (x, y) is the master link in the track's plane, x back from the front leg and y up from its middle.
    """
    a = nz(gun.action, Obj())
    oal = gun.case.overall_length * MM
    width = a.chain_width * MM if a.chain_width is not None else 0.35 * oal
    r = min(a.sprocket_radius * MM if a.sprocket_radius is not None else width / 4, 0.4 * width, 0.4 * stroke)
    dwell = width - 2 * r
    side = stroke - 2 * r
    arc = math.pi * r / 2
    legs = [["front", dwell / 2], ["out", arc], ["back", side], ["in_rear", arc], ["rear", dwell],
            ["out_rear", arc], ["forward", side], ["in", arc], ["front2", dwell / 2]]
    perimeter = 0
    for _name, l in legs:
        perimeter = perimeter + l

    def at(q):
        q = math.fmod(math.fmod(q, perimeter) + perimeter, perimeter)
        name = "front2"
        for n, l in legs:
            if q <= l:
                name = n
                break
            q -= l
        th = q / r
        h = width / 2
        c = dwell / 2
        # angle: the direction the link moves in, in the track's (x, y).
        if name == "front":
            return Obj(s=0, x=0, y=q, angle=math.pi / 2)
        if name == "out":
            return Obj(s=r * (1 - math.cos(th)), x=r * (1 - math.cos(th)), y=c + r * math.sin(th), angle=math.pi / 2 - th)
        if name == "back":
            return Obj(s=r + q, x=r + q, y=h, angle=0)
        if name == "in_rear":
            return Obj(s=stroke - r + r * math.sin(th), x=stroke - r + r * math.sin(th), y=c + r * math.cos(th), angle=-th)
        if name == "rear":
            return Obj(s=stroke, x=stroke, y=c - q, angle=-math.pi / 2)
        if name == "out_rear":
            return Obj(s=stroke - r * (1 - math.cos(th)), x=stroke - r * (1 - math.cos(th)), y=-c - r * math.sin(th), angle=-math.pi / 2 - th)
        if name == "forward":
            return Obj(s=stroke - r - q, x=stroke - r - q, y=-h, angle=math.pi)
        if name == "in":
            return Obj(s=r - r * math.sin(th), x=r - r * math.sin(th), y=-c - r * math.cos(th), angle=math.pi - th)
        return Obj(s=0, x=0, y=-c + q, angle=math.pi / 2)

    starts = {}
    q = 0
    for n, l in legs:
        if starts.get(n) is None:
            starts[n] = q
        q = q + l
    return Obj(width=width, radius=r, stroke=stroke, perimeter=perimeter, legs=legs, at=at,
               rearStart=starts["rear"], rearLength=dwell)


def device_dims(gun):
    """Muzzle device dimensions in mm, filled in as gun_sim/devices.py dimensions() does; null for none."""
    d = nz(gun.muzzle_device, Obj())
    if not d.type or d.type == "none":
        return None
    bore = gun.barrel.bore_diameter
    # Bores long, bores across and baffles (prongs) of each kind, as devices.py fills them in.
    long, across, count = {"brake": (8, 2.8, 3), "flash_hider": (6, 2.4, 4)}.get(d.type, (23, 5.1, 8))
    wall = nz(d.wall, 2e-3)
    length = nz(d.length, long * bore)
    od = nz(d.outer_diameter, max(gun.barrel.muzzle_diameter + 4 * wall, across * bore))
    rh = bore / 2 + nz(d.bore_clearance, 1e-3) / 2
    flare = math.tan((nz(d.flare_angle, 4) * math.pi) / 180)
    return Obj(
        type=d.type, L=length * MM, R=(od / 2) * MM, n=nz(d.baffles, count),
        rh=rh * MM, w=wall * MM,
        blast=nz(d.blast_chamber, min(5 * bore, 0.4 * length)) * MM,
        angle=nz(d.baffle_angle, 0), vent=nz(d.vent_fraction, 0.5),
        # Flash hider: the collar (FLASH_COLLAR in devices.py), then the bore's radius as it opens.
        slotStart=0.3 * length * MM,
        boreAt=lambda x: min(rh * MM + x * flare, (od / 2 - wall) * MM),
    )


def build_device(dd, x0, boreR, rMuzzle):
    """Brake, suppressor or flash hider on the muzzle at x0 (mm)."""
    L, R, rh, w = dd.L, dd.R, dd.rh, dd.w
    ri = R - w
    parts = []

    def tube(a, b):
        if b - a > 0.2:
            parts.append(lathe(tube_profile(ri, R, x0 + a, x0 + b), 64))

    if dd.type == "flash_hider":
        # Collar, its bore opening up, then prongs with slots between them to the open front.
        xs = dd.slotStart
        rs = dd.boreAt(xs)
        parts.append(lathe([
            [[rh, x0], [R, x0]], [[R, x0], [R, x0 + xs]], [[R, x0 + xs], [rs, x0 + xs]], [[rs, x0 + xs], [rh, x0]],
        ], 64))
        inner = 0.5 * (rs + dd.boreAt(L))
        mid = 0.5 * (inner + R)
        width = 2 * mid * math.sin(max(0.05, ((1 - dd.vent) * math.pi) / dd.n))
        for k in range(dd.n):
            parts.append((box(L - xs, R - inner, width),
                          chain(rotation_x(((k + 0.5) * 2 * math.pi) / dd.n), translation(x0 + (xs + L) / 2, mid, 0))))
    elif dd.type == "suppressor":
        tube(0, L)
        parts.append(lathe(tube_profile(boreR + 0.05, ri, x0, x0 + w), 64))         # rear cap
        parts.append(lathe(tube_profile(rh, ri, x0 + L - w, x0 + L), 64))           # front cap
        start = w + dd.blast
        end = L - w
        tan = math.tan((dd.angle * math.pi) / 180)
        for k in range(dd.n):
            xk = x0 + start + ((end - start) * k) / dd.n
            rise = min((ri - rh) * tan, x0 + end - xk - w)
            if rise <= 0.05:
                parts.append(lathe(tube_profile(rh, ri, xk, xk + w), 64))
            else:  # a cone, tip (the hole) towards the muzzle
                parts.append(lathe([
                    [[rh, xk], [ri, xk + rise]], [[ri, xk + rise], [ri, xk + rise + w]],
                    [[ri, xk + rise + w], [rh, xk + w]], [[rh, xk + w], [rh, xk]],
                ], 64))
    else:
        pitch = L / dd.n
        parts.append(lathe(tube_profile(rMuzzle, R, x0, x0 + w), 64))                # rear ring
        for k in range(1, dd.n + 1):
            xb = k * pitch
            parts.append(lathe(tube_profile(rh, R, x0 + xb - w, x0 + xb), 64))        # baffle
            xs = (k - 1) * pitch + (w if k > 1 else 0) + w
            xe = xb - 2 * w
            tube((k - 1) * pitch + (w if k > 1 else 0), xs)
            tube(xe, xb - w)
            # Bars top and bottom between the side vents.
            half = max(0.05, (1 - dd.vent) * math.pi / 2)
            chord = 2 * R * math.sin(half)
            if xe - xs > 0.2:
                for sgn in (1, -1):
                    parts.append(bake(box(xe - xs, w, chord), translation(x0 + (xs + xe) / 2, sgn * (R - w / 2), 0)))
    return merge(*parts)


def build_rifle(gun):
    """Geometry and layout of the rifle for a gun config (SI in, mm out)."""
    cart = build_cartridge(gun)
    d = cart.dims
    warnings = list(cart.warnings)
    rb = (gun.barrel.bore_diameter * MM) / 2
    boreR = rb + 0.02                  # a hair over the projectile, so the surfaces don't z-fight
    c = 0.05                           # chamber clearance around the case
    oal = max(gun.case.overall_length * MM, d.length)
    act = nz(gun.action, Obj())
    kind = nz(act.type, "bolt")
    style = nz(gun.appearance.style if gun.appearance is not None else None, "rifle")
    # A rotary gun (rotary.js): a Gatling's barrel cluster or a revolver cannon's drum, with its own styles.
    if kind == "rotary":
        return build_rotary(gun, cart, warnings)
    ar = style == "ar15"
    ak = style == "ak"
    autocannon = style == "autocannon"
    tank = style == "tank"
    wedge = kind == "sliding_wedge"
    chainGun = kind == "chain"
    mounted = (gun.shooter.stance if gun.shooter is not None else None) == "mount"
    mountStroke = nz(gun.mount.stroke if gun.mount is not None else None, 0.03) * MM
    # A handgun (handgun.js): a pistol's slide and frame, or a revolver's frame and cylinder.
    revolverGun = kind == "revolver"
    handgun = style in HANDGUN_STYLES or revolverGun
    pistol = handgun and not revolverGun and kind not in ("bolt", "chain", "sliding_wedge")
    cyl = cylinder_dims(gun, d) if revolverGun else None

    # ---- barrel ----
    rearX = d.rimT + 0.6               # the bolt nose fits in front of the case head
    throatX = d.length + 0.25
    leadeX = throatX + max(0.6, (d.neckR + c - boreR) * 2.5)
    muzzleX = cart.seat + gun.barrel.travel * MM
    if muzzleX < leadeX + 5:
        warnings.append("barrel is shorter than the chamber; lengthened for display")
        muzzleX = leadeX + 5

    def body_r(x):
        return d.baseR + (d.shR - d.baseR) * clamp((x - d.bodyStart) / max(d.xs - d.bodyStart, 1e-6), 0, 1)

    r0 = body_r(rearX) + c
    breechR = (gun.barrel.breech_diameter * MM) / 2
    minBreech = max(d.baseR, d.shR, d.rimR) + c + 2
    if breechR < minBreech:
        warnings.append("barrel is thinner than the chamber walls allow; widened")
        breechR = minBreech
    muzzleR = (gun.barrel.muzzle_diameter * MM) / 2
    if muzzleR < boreR + 1:
        warnings.append("muzzle is thinner than the bore allows; widened")
        muzzleR = boreR + 1
    muzzleR = min(muzzleR, breechR)

    shankEnd = min(d.length + 25, rearX + (muzzleX - rearX) * 0.35)
    taperEnd = shankEnd + (muzzleX - shankEnd) * 0.55

    def barrel_r(x):
        """Outside radius of the barrel at x."""
        s = clamp((x - shankEnd) / (taperEnd - shankEnd), 0, 1)
        return breechR + (muzzleR - breechR) * s * s * (3 - 2 * s)

    contour = []
    for k in range(17):
        s = k / 16
        e = s * s * (3 - 2 * s)
        contour.append([breechR + (muzzleR - breechR) * e, shankEnd + (taperEnd - shankEnd) * s])
    ch = min(0.8, (breechR - r0) / 3)
    crown = min(1.0, (muzzleR - boreR) * 0.4)
    mc = min(0.8, (muzzleR - boreR - crown) * 0.5)
    chamberBody = ([[d.shR + c, d.xs], [d.baseR + c, d.bodyStart], [r0, rearX]] if d.bodyStart > rearX
                   else [[d.shR + c, d.xs], [r0, rearX]])
    # A revolver's barrel starts across the gap from its cylinder, which holds the chambers.
    if revolverGun:
        barrel = revolver_barrel(Obj(boreR=boreR, muzzleX=muzzleX, barrelR=barrel_r, style=style, cyl=cyl,
                                     leade=gun.barrel.leade_angle))
    else:
        barrel = lathe([
            [[r0, rearX], [breechR - ch, rearX]],
            [[breechR - ch, rearX], [breechR, rearX + ch]],
            [[breechR, rearX + ch], [breechR, shankEnd]],
            contour,
            [[muzzleR, taperEnd], [muzzleR, muzzleX - mc]],
            [[muzzleR, muzzleX - mc], [muzzleR - mc, muzzleX]],
            [[muzzleR - mc, muzzleX], [boreR + crown, muzzleX]],      # muzzle face
            [[boreR + crown, muzzleX], [boreR, muzzleX - crown]],     # crown
            [[boreR, muzzleX - crown], [boreR, leadeX]],              # bore
            [[boreR, leadeX], [d.neckR + c, throatX]],                # throat
            [[d.neckR + c, throatX], [d.neckR + c, d.xn]],            # chamber neck
            [[d.neckR + c, d.xn], [d.shR + c, d.xs]],                 # chamber shoulder
            chamberBody,                                              # chamber body
        ], 128)
    device = device_dims(gun)
    deviceMesh = build_device(device, muzzleX, boreR, muzzleR) if device is not None else None

    # ---- action dimensions shared by every style ----
    boltR = max(d.rimR + 2.2, d.baseR * 1.3)
    lugH = max(2.5, boltR * 0.3)
    lugLen = max(6, boltR * 0.9)
    lugW = boltR * 0.8
    raceR = boltR + lugH + 0.4         # raceway the lugs turn in
    pinR = 1.0
    noseR = d.rimR + 1.0
    noseX = d.rimT + 0.35
    recessR = d.rimR + 0.12
    headR = max(boltR * 0.82, noseR + 0.6)
    delayed = kind == "roller_delayed" or kind == "lever_delayed"
    ratio = nz(act.delay_ratio, DELAY_RATIO[kind]) if delayed else 1
    unlockSet = act.unlock_travel * MM if act.unlock_travel is not None else UNLOCK.get(kind, 0)
    mech = Obj(kind=kind, ratio=ratio, unlock=unlockSet / ratio if delayed else unlockSet)
    # How far the bolt goes back: as the action simulation has it, or a bolt-action's throw.
    # A sliding wedge's stroke is its drop: enough to clear the rim.
    if kind == "bolt":
        stroke = oal + 5
    elif act.bolt_travel:
        stroke = act.bolt_travel * MM
    elif wedge:
        stroke = 2.1 * d.rimR + 5
    else:
        stroke = oal + 11
    pistonR = (nz(act.piston_diameter, 10e-3) / 2) * MM
    portX = cart.seat + nz(act.gas_port_position, (0.1 if kind == "gas_delayed" else 0.75) * gun.barrel.travel) * MM
    cylLen = max(nz(act.gas_stroke, 8e-3) * MM + 12, 22)
    pivotY = -nz(act.bore_height, 0.03) * MM
    # The feed (feed.js): a magazine under the round as the bolt strips it, or a belt over it.
    fgeo = feed_geometry(gun, d)
    belt = fgeo.belt
    magLen = oal + 6
    magX = -oal / 2 - 2.5
    magW = (fgeo.d if fgeo.type == "single_stack" else 1.8 * fgeo.d) + 3   # the magazine's top, in the magwell
    openA, openB = (-oal - 24, -1) if belt else (0, 0)                     # a belt's opening in the receiver's top
    portRear = -(d.length + 14)        # ejection port, the AR and AK; the rifle's is longer

    steelParts, furnParts, woodParts = [], [], []
    # Painted parts that recoil (a tank gun's thermal sleeve and evacuator), and the mount's: the cradle
    # and what is on it (pitched with the gun, not recoiling), and the pedestal (fixed).
    paintParts, mountParts, pedestalParts = [], [], []
    brightParts = []                   # stainless or bright parts that don't move (a revolver's frame)
    shortRecoil = kind == "short_recoil"
    chainLayout = None
    wedgeLayout = None
    rackGround = None
    crankMesh = None
    if not shortRecoil:
        steelParts.append(barrel)
        if deviceMesh is not None:
            steelParts.append(deviceMesh)

    # ---- receiver and furniture, by style. Each sets where the bolt group ends at the back
    # (boltRear), the receiver's size for the camera (recR), and where the gas runs. ----
    recR = boltRear = magTop = cgX = buttX = portFront = portRearL = bridgeRear = None
    yGas = yTube = frontOfReceiver = None
    pivotX = None                      # a mount's trunnions, or the web of the hand on a handgun's grip (else the butt)
    handR = None                       # a handgun's slide, or its frame round the cylinder (handgun.js)

    def rod_at(r, x0, x1, y, z, seg=24):
        """Rods along x at (y, z), and cylinders round them."""
        return (lathe(rod_profile(r, x0, x1), seg), translation(0, y, z))

    def tube_at(ri, ro, x0, x1, y, z, seg=48):
        return (lathe(tube_profile(ri, ro, x0, x1), seg), translation(0, y, z))

    def pin_z(r, half, x, y):
        """A pin along z through (x, y)."""
        return (lathe(rod_profile(r, -half, half), 32), chain(translation(x, y, 0), rotation_y(math.pi / 2)))

    def slabs_round(x0, x1, hb, w, y0, y1):
        """Four slabs round the barrel's breech end from x0 to x1, out to the half-width w and from y0 to y1."""
        return [
            box_at(x1 - x0, y1 - hb, 2 * w, (x0 + x1) / 2, (y1 + hb) / 2, 0),
            box_at(x1 - x0, -hb - y0, 2 * w, (x0 + x1) / 2, (-hb + y0) / 2, 0),
            box_at(x1 - x0, 2 * hb, w - hb, (x0 + x1) / 2, 0, -(w + hb) / 2),
            box_at(x1 - x0, 2 * hb, w - hb, (x0 + x1) / 2, 0, (w + hb) / 2),
        ]

    if handgun:
        # A pistol's slide or a revolver's frame; the frame and grip follow once the magazine is known.
        handR = handgun_receiver(Obj(d=d, oal=oal, boltR=boltR, breechR=breechR, muzzleX=muzzleX, style=style,
                                     revolver=revolverGun, cyl=cyl))
        recR = handR.recR
        boltRear = handR.boltRear
        portFront = handR.portFront
        bridgeRear = handR.bridgeRear
        magTop = handR.magTop
        frontOfReceiver = handR.frontOfReceiver
        yGas = handR.yGas
        yTube = handR.yTube
        portRearL = handR.portRearL
    elif tank:
        # A tank gun. The breech ring: behind the case head, cheeks either side of the slot the wedge
        # drops in, a bridge over it and a floor under it; ahead, slabs round the barrel's breech end.
        # The cradle round the barrel ahead of the ring carries the recoil cylinders (their rods are
        # fixed to the ring) and the trunnions; the deflector guard and the stub bag lie behind it.
        # Down the barrel: the thermal sleeve, the bore evacuator, and the muzzle reference mirror.
        rimR = d.rimR
        blockT = max(1.8 * rimR, 20)
        blockW = 2.9 * rimR
        blockTop = 1.15 * rimR
        blockH = 2.7 * rimR
        ringFront = rearX + 2.6 * rimR
        ringRear = -blockT - 0.3 * rimR
        cradleIn = breechR + 4
        cradleR = cradleIn + 0.35 * rimR
        cylR = 0.45 * rimR
        rc = cradleR + cylR + 6
        ringHalf = max(blockW / 2 + 0.7 * rimR, rc + cylR + 8)
        ringTop = max(blockTop + 0.55 * rimR, breechR + 0.4 * rimR)
        slotBottom = blockTop - stroke - blockH
        ringBottom = min(slotBottom - 0.3 * rimR, -rc - cylR - 8)
        cheek = ringHalf - blockW / 2
        rl = -ringRear
        ym = (ringTop + ringBottom) / 2
        steelParts.extend([
            box_at(rl, ringTop - ringBottom, cheek, ringRear / 2, ym, -(blockW / 2 + cheek / 2)),
            box_at(rl, ringTop - ringBottom, cheek, ringRear / 2, ym, blockW / 2 + cheek / 2),
            box_at(rl, ringTop - blockTop, blockW, ringRear / 2, (ringTop + blockTop) / 2, 0),
            box_at(rl, slotBottom - ringBottom, blockW, ringRear / 2, (slotBottom + ringBottom) / 2, 0),
            *slabs_round(0, ringFront, breechR, ringHalf, ringBottom, ringTop),
            # The extractors, either side of the chamber's mouth.
            box_at(0.35 * rimR, 1.6 * rimR, 0.2 * rimR, -0.2 * rimR, -0.35 * rimR, rimR + 0.2 * rimR),
            box_at(0.35 * rimR, 1.6 * rimR, 0.2 * rimR, -0.2 * rimR, -0.35 * rimR, -(rimR + 0.2 * rimR)),
        ])
        # The cradle and its recoil cylinders: two buffers either side, the recuperator under the barrel.
        xc0 = ringFront + 25
        cradleLen = mountStroke + 6 * rimR
        cylLenT = mountStroke + 3.2 * rimR
        cylPos = [[0, rc], [0, -rc], [-rc, 0]]
        mountParts.append(lathe(tube_profile(cradleIn, cradleR, xc0, xc0 + cradleLen), 64))
        for y, z in cylPos:
            mountParts.append(tube_at(cylR * 0.45, cylR, xc0 - 5, xc0 + cylLenT, y, z))
            steelParts.append(rod_at(cylR * 0.4, ringFront - 2, xc0 + mountStroke + 0.5 * rimR, y, z))
        xt = xc0 + 0.35 * cradleLen
        pivotX = xt
        mountParts.append(pin_z(0.5 * rimR, cradleR + 1.1 * rimR, xt, pivotY))
        # The turret's trunnion bearings (fixed).
        for s in (1, -1):
            pedestalParts.append(box_at(1.6 * rimR, 2.2 * rimR, 0.6 * rimR, xt, pivotY, s * (cradleR + 1.1 * rimR)))
        # The deflector guard either side of the breech's recoil path, and the bag the stub falls into.
        guardRear = ringRear - mountStroke - 3 * rimR
        zg = ringHalf + 0.4 * rimR
        for s in (1, -1):
            mountParts.append(box_at(xc0 - guardRear, ringTop - ringBottom + 40, 10, (xc0 + guardRear) / 2, ym, s * zg))
        bag0 = guardRear - 0.9 * oal
        bagTop = ringBottom - 0.2 * rimR
        # (A carousel's lift and an oscillating turret's trapdoor take the stub away, so they have no bag.)
        ftype = gun.feed.type if gun.feed is not None else None
        if ftype not in ("az", "mz", "oscillating"):
            mountParts.append(box_at(guardRear - bag0 + 2 * rimR, 2.2 * rimR, 2 * zg - 20, (bag0 + guardRear) / 2 + rimR, bagTop - 1.1 * rimR, 0))
        # Thermal sleeve: segments clamped round the barrel from ahead of the cradle (at full recoil) to
        # near the muzzle, broken by the evacuator.
        bar = gun.barrel
        t = max(4, 0.05 * 2 * rb)
        evX = cart.seat + bar.evacuator_position * MM if bar.evacuator_position else None
        ev0 = math.inf
        ev1 = -math.inf
        if evX is not None and evX < muzzleX:
            evR = barrel_r(evX) + 1.1 * rb
            vol = nz(bar.evacuator_volume, 0) * 1e9
            evLen = clamp(vol / (math.pi * (evR ** 2 - barrel_r(evX) ** 2)), 4 * rb, 40 * rb)
            cone = 0.18 * evLen
            ev0 = evX - evLen / 2
            ev1 = evX + evLen / 2
            rEv0 = barrel_r(ev0) + 1
            rEv1 = barrel_r(ev1) + 1
            paintParts.append(lathe([
                [[rEv0, ev0], [evR, ev0 + cone]], [[evR, ev0 + cone], [evR, ev1 - cone]],
                [[evR, ev1 - cone], [rEv1, ev1]], [[rEv1, ev1], [rEv0, ev0]],
            ], 64))
            steelParts.append(lathe(tube_profile(evR - 1, evR + 3, ev0 + cone - 6, ev0 + cone + 6), 64))
            steelParts.append(lathe(tube_profile(evR - 1, evR + 3, ev1 - cone - 6, ev1 - cone + 6), 64))
        s0 = xc0 + cradleLen + mountStroke + 15
        s1 = muzzleX - 3 * rb
        segLen = 14 * 2 * rb
        n = max(1, math.floor((s1 - s0) / segLen + 0.5))
        for k in range(n):
            a = s0 + ((s1 - s0) * k) / n + 6
            b = s0 + ((s1 - s0) * (k + 1)) / n - 6
            if b > ev0 - 8 and a < ev1 + 8:
                if a < ev0 - 8 and ev0 - 8 - a > 30:
                    b = ev0 - 8
                elif b > ev1 + 8 and b - ev1 - 8 > 30:
                    a = ev1 + 8
                else:
                    continue
            pts = []
            for j in range(7):
                x = a + ((b - a) * j) / 6
                pts.append([barrel_r(x) + t, x])
            paintParts.append(lathe([[[barrel_r(a) + 0.5, a], [barrel_r(a) + t, a]], pts,
                                     [[barrel_r(b) + t, b], [barrel_r(b) + 0.5, b]], [[barrel_r(b) + 0.5, b], [barrel_r(a) + 0.5, a]]], 64))
            steelParts.append(lathe(tube_profile(barrel_r(b + 6) + 0.5, barrel_r(b + 6) + t + 2.5, b, b + 12), 64))
        # The muzzle reference system's mirror, on top of the muzzle.
        paintParts.append(box_at(2.2 * rb, 0.35 * rb + 4, 1.4 * rb, muzzleX - 2.2 * rb, muzzleR + (0.35 * rb + 4) / 2, 0))
        recR = ringTop
        boltRear = ringRear - 10
        portFront = 0
        portRearL = -(oal + 400)
        bridgeRear = ringRear
        magTop = ringBottom
        frontOfReceiver = ringFront
        yGas = yTube = ringTop
        cgX = xt
        buttX = min(guardRear, bag0)
        wedgeLayout = Obj(blockT=blockT, blockW=blockW, blockTop=blockTop, blockH=blockH, ringHalf=ringHalf,
                          ringBottom=ringBottom, ringRear=ringRear, ringFront=ringFront, guardRear=guardRear,
                          bagTop=bagTop, bag0=bag0)
    elif autocannon:
        # A chain gun: a box receiver round the bolt's path, with the belts' opening in its top. On its
        # right side the drive: a back plate, the chain round four sprockets (the motor on the rear
        # lower one), the carrier's arm out through a slot in the wall to the T-slot the master link
        # rides in. Ahead: a cradle round the barrel with the recoil adapters, on trunnions in a yoke on
        # a pedestal. The cases leave forwards, out of the bottom of the receiver.
        rimR = d.rimR
        wR = max(2.2 * rimR, boltR + 14)
        yT = boltR + 10
        yBt = -(boltR + 14)
        carrierLen = 0.35 * oal
        xF = rearX + max(2 * boltR, 40)
        xR = -(stroke + carrierLen + 30)
        track = chain_track(gun, stroke)
        trayBottom = fgeo.drop - fgeo.d / 2 - 1.2 if belt else yT + 10
        zChain = wR + 12
        yC = min(0, trayBottom - 10 - track.width / 2)
        xPeg0 = -carrierLen + 10
        H = yT - yBt
        ym = (yT + yBt) / 2
        # Walls: the left; the right with a slot for the carrier's arm; the top cut for the belts; the bottom
        # cut for the cases to fall out of.
        slot0 = xPeg0 - stroke - 14
        slot1 = xPeg0 + 14
        sh = 8
        furnParts.extend([
            box_at(xF - xR, H, 3, (xF + xR) / 2, ym, -(wR - 1.5)),
            *cut_x(xR, xF, slot0, slot1, lambda a, b: box_at(b - a, H, 3, (a + b) / 2, ym, wR - 1.5)),
            box_at(slot1 - slot0, yT - (yC + sh), 3, (slot0 + slot1) / 2, (yT + yC + sh) / 2, wR - 1.5),
            box_at(slot1 - slot0, yC - sh - yBt, 3, (slot0 + slot1) / 2, (yC - sh + yBt) / 2, wR - 1.5),
            *cut_x(xR, xF, openA, openB, lambda a, b: box_at(b - a, 3, 2 * wR, (a + b) / 2, yT + 1.5, 0)),
            *cut_x(xR, xF, -(d.length + 12), -4, lambda a, b: box_at(b - a, 3, 2 * wR, (a + b) / 2, yBt - 1.5, 0)),
            box_at(4, H, 2 * wR, xR - 2, ym, 0),                                                     # back plate
        ])
        steelParts.extend(slabs_round(-2, xF, breechR, wR, yBt, yT))                                 # barrel extension
        # The drive.
        hw = track.width / 2
        r = track.radius
        furnParts.append(box_at(slot1 - slot0 + 2 * r, track.width + 28, 3, xPeg0 - stroke / 2, yC, wR + 3.5))
        corners = [[xPeg0 - r, yC + hw - r], [xPeg0 - stroke + r, yC + hw - r],
                   [xPeg0 - stroke + r, yC - hw + r], [xPeg0 - r, yC - hw + r]]
        for x, y in corners:
            steelParts.append((lathe(rod_profile(max(2, 0.18 * r), wR + 3, zChain + 4), 16), chain(translation(x, y, 0), rotation_y(-math.pi / 2))))
        mx, my = corners[2]
        motorR = max(1.3 * r, 0.9 * rimR)
        furnParts.append((lathe(rod_profile(motorR, zChain + 8, zChain + 8 + 2.6 * motorR, 2), 48),
                          chain(translation(mx, my, 0), rotation_y(-math.pi / 2))))
        chainLayout = Obj(track=track, xFront=xPeg0, yC=yC, z=zChain, carrierLen=carrierLen, wR=wR, corners=corners,
                          links=max(12, math.floor(track.perimeter / CHAIN_PITCH + 0.5)))
        # The cradle, the recoil adapters (their rods on lugs on the receiver's front), the trunnions.
        cIn = barrel_r(xF + 8) + 3
        cR = cIn + 0.6 * rimR
        cylR = 0.5 * rimR
        rc = cR + cylR + 4
        cradleLen = max(10 * rb, 120) + mountStroke
        xc0 = xF + 8
        mountParts.append(lathe(tube_profile(cIn, cR, xc0, xc0 + cradleLen), 64))
        for s in (1, -1):
            mountParts.append(tube_at(cylR * 0.45, cylR, xc0, xc0 + 0.7 * cradleLen, 0, s * rc))
            mountParts.append(box_at(0.5 * cradleLen, 2 * cylR, rc - cR, xc0 + 0.35 * cradleLen, 0, s * (cR + rc) / 2))
            steelParts.append(rod_at(cylR * 0.4, xF - 2, xc0 + mountStroke + 0.4 * rimR, 0, s * rc))
            steelParts.append(box_at(12, 2 * cylR, rc + cylR - wR, xF - 6, 0, s * (wR + rc + cylR) / 2))
        xt = xc0 + 0.4 * cradleLen
        zy = rc + cylR + 0.8 * rimR
        pivotX = xt
        mountParts.append(pin_z(0.45 * rimR, zy + 0.4 * rimR, xt, pivotY))
        # The yoke and pedestal are fixed: its arms from the trunnions down to a cross beam.
        yokeY = min(pivotY, yBt) - 2.2 * rimR - 30
        for s in (1, -1):
            pedestalParts.append(box_at(1.4 * rimR, pivotY - yokeY + 0.7 * rimR, 0.5 * rimR, xt, (pivotY + yokeY) / 2, s * zy))
        pedestalParts.append(box_at(1.4 * rimR, 0.8 * rimR, 2 * zy + 0.5 * rimR, xt, yokeY, 0))
        recR = max(wR, yT)
        boltRear = xR
        portFront = -2
        portRearL = xR
        bridgeRear = xR
        magTop = yBt
        frontOfReceiver = xF
        yGas = yTube = yT
        cgX = xt
        buttX = xR - 10
        rackGround = yokeY
    elif ar:
        # Upper: walls round the carrier, tall enough over it for the gas tube and the key.
        yTube = max(boltR + 4, breechR + 3.5)
        yGas = yTube
        wi = boltR + 1
        wall = 2.5
        W = wi + wall
        yTop = yTube + 4.5
        yBot = -(boltR + 2)
        upF = rearX + 28
        upLen = max(3.1 * oal, 120)
        upR = upF - upLen
        boltRear = upR - 5
        recR = W
        portFront = -2
        portRearL = portRear
        bridgeRear = upR
        magTop = yBot
        frontOfReceiver = upF + 14
        H = yTop - yBot
        xm = (upF + upR) / 2
        pTop = boltR * 0.75
        pBot = -boltR * 0.75
        # A belt's tray comes in over the left wall, through an opening in the top.
        cutA = max(openA, upR)
        cutB = min(openB, upF)
        furnParts.extend([
            *cut_x(upR, upF, openA, openB, lambda a, b: box_at(b - a, H, wall, (a + b) / 2, (yTop + yBot) / 2, -(wi + wall / 2))),  # left wall
            *([box_at(cutB - cutA, boltR - yBot, wall, (cutA + cutB) / 2, (boltR + yBot) / 2, -(wi + wall / 2))] if belt else []),
            *cut_x(upR, upF, openA, openB, lambda a, b: box_at(b - a, 3, 2 * W, (a + b) / 2, yTop + 1.5, 0)),                      # top
            *cut_x(upR + 3, upF - 3, openA, openB, lambda a, b: box_at(b - a, 3, 21, (a + b) / 2, yTop + 4.5, 0)),                  # rail
            box_at(upF - portFront, H, wall, (upF + portFront) / 2, (yTop + yBot) / 2, wi + wall / 2),       # right, ahead of the port
            box_at(portRear - upR, H, wall, (portRear + upR) / 2, (yTop + yBot) / 2, wi + wall / 2),         # right, behind it
            box_at(portFront - portRear, yTop - pTop, wall, (portFront + portRear) / 2, (yTop + pTop) / 2, wi + wall / 2),
            box_at(portFront - portRear, pBot - yBot, wall, (portFront + portRear) / 2, (pBot + yBot) / 2, wi + wall / 2),
            box_at(3, H, 2 * W, upF - 1.5, (yTop + yBot) / 2, 0),                                            # front
            box_at(10, 10, 4, portRear - 5, pTop + 4, W + 2),                                              # brass deflector
            (lathe(rod_profile(4, 0, 20), 24), translation(upR + 8, boltR * 0.55, W + 4)),                    # forward assist
            box_at(8, 4, 2 * W + 16, upR - 2, yTop - 1, 0),                                                  # charging handle
        ])
        x = upR + 8
        while x < upF - 6:
            if x + 2.5 < openA or x - 2.5 > openB:
                furnParts.append(box_at(5, 3, 21, x, yTop + 7.5, 0))   # rail teeth
            x += 10
        # Lower: body, magazine well, grip, guard and trigger.
        lowB = yBot - 16
        mwF = magX + magLen / 2 + 4
        mwR = magX - magLen / 2 - 4
        gx = mwR - 40
        furnParts.extend([
            box_at(mwF + 10 - (upR + 6), 16, 2 * W - 1, (mwF + 10 + upR + 6) / 2, yBot - 8, 0),
            *([] if belt else [box_at(mwF - mwR, 26, magW + 6, magX, lowB - 13 + 0.5, 0)]),
            grip_at(gx, lowB, 85, 26, 0.38, 24),
            box_at(mwR - (gx + 13), 3, 12, (mwR + gx + 13) / 2, lowB - 24, 0),
            box_at(4, 14, 4, gx + 24, lowB - 9, 0),
        ])
        # Buffer tube on the bore line, and the collapsible stock on it.
        tubeR = max(14.9, boltR + 3)
        tubeEnd = min(upR - 180, boltRear - stroke - 30)
        cgX = magX
        buttX = min(cgX - nz(act.cg_distance, 0.4) * MM, tubeEnd + 40)
        top = tubeR + 3
        bottom = pivotY - 52
        stockLen = 150
        furnParts.extend([
            lathe(tube_profile(tubeR - 1.5, tubeR, tubeEnd, upR), 48),
            lathe(tube_profile(tubeR - 0.5, tubeR + 4, upR - 8, upR), 48),                                   # castle nut
            prism([[buttX, top], [buttX + stockLen, top], [buttX + stockLen, -tubeR - 2], [buttX, bottom]], 2 * tubeR + 1),
            box_at(8, top - bottom + 4, 2 * tubeR + 6, buttX - 4, (top + bottom) / 2, 0),                  # butt pad
        ])
        # Barrel nut, delta ring and round handguard back from the front sight.
        hgR = max(breechR + 9, yTube + 6)
        rB = barrel_r(portX)
        ySight = yTop + 38
        furnParts.extend([
            lathe(tube_profile(breechR - 0.3, breechR + 4, upF, upF + 14), 48),
            lathe(tube_profile(hgR - 1.5, hgR + 2.5, upF + 14, upF + 22), 64),
        ])
        if portX - 14 > upF + 30:
            furnParts.append(lathe(tube_profile(hgR - 2.5, hgR, upF + 22, portX - 14), 64))
        # Front sight base, which is also the gas block.
        steelParts.extend([
            lathe(tube_profile(rB - 0.3, rB + 4.5, portX - 11, portX + 11), 48),
            box_at(20, yTube + 4 - rB, 12, portX, (yTube + 4 + rB) / 2, 0),
            prism([[portX - 9, yTube + 3], [portX + 9, yTube + 3], [portX + 2.5, ySight], [portX - 2.5, ySight]], 6),
            box_at(5, 14, 2.5, portX, ySight - 5, 6), box_at(5, 14, 2.5, portX, ySight - 5, -6),
            box_at(1.8, 9, 1.8, portX, ySight + 2.5, 0),
            box_at(14, 7, 6, portX - 2, -rB - 6, 0),                                                         # bayonet lug
        ])
    elif ak:
        rw = boltR + 6                 # receiver half-width
        yGas = max(rw, breechR + 2) + pistonR + 1.5
        yTube = yGas
        hDC = yGas + pistonR + 3       # top of the dust cover
        rxF = rearX + 40
        boltRear = -2 * oal - 4
        rxR = boltRear - stroke - 10
        rxLen = rxF - rxR
        xm = (rxF + rxR) / 2
        rbot = -(boltR + 9)
        yRight = -boltR * 0.35
        recR = rw
        portFront = -2
        portRearL = portRear
        bridgeRear = rxR
        magTop = rbot
        frontOfReceiver = rxF + 38
        # Stamped receiver: walls (the right one low, for the carrier's handle), floor, rear trunnion.
        well = [0, 0] if belt else [magX - magLen / 2 - 1, magX + magLen / 2 + 1]   # the magazine goes through the floor
        steelParts.extend([
            box_at(rxLen, -rbot, 1.2, xm, rbot / 2, -(rw - 0.6)),
            box_at(rxLen, yRight - rbot, 1.2, xm, (yRight + rbot) / 2, rw - 0.6),
            *cut_x(rxR, rxF, well[0], well[1], lambda a, b: box_at(b - a, 1.2, 2 * rw, (a + b) / 2, rbot + 0.6, 0)),
            box_at(10, -rbot, 2 * rw - 0.2, rxR + 5, rbot / 2, 0),
        ])
        # Dust cover: a half-round shell stretched up over the carrier, and its back.
        steelParts.extend(cut_x(rxR, rxF, openA, openB,
                                lambda a, b: scaled(lathe(tube_profile(rw - 1.2, rw, a, b), 48, -math.pi / 2, math.pi / 2), 1, hDC / rw, 1)))
        back = []
        for k in range(13):
            a = -math.pi / 2 + (k / 12) * math.pi
            back.append([rw * math.sin(a), hDC * math.cos(a)])
        steelParts.append((prism(back, 3), chain(translation(rxR + 1.5, 0, 0), rotation_y(math.pi / 2))))
        # Rear sight block, leaf, gas tube; the gas block's 45-degree port; front sight.
        rB = barrel_r(portX)
        steelParts.extend([
            box_at(38, 2 * breechR + 4, 2 * breechR + 4, rxF + 19, 0, 0),
            box_at(38, hDC - breechR, 2 * (pistonR + 4), rxF + 19, (hDC + breechR) / 2, 0),
            box_at(60, 2.5, 10, rxF - 20, hDC + 1.2, 0),
            (lathe(tube_profile(pistonR + 0.3, pistonR + 1.8, rxF + 38, portX - 4), 48), translation(0, yGas, 0)),
            prism([[portX - 6, -rB * 0.7], [portX + 10, -rB * 0.7], [portX + 10, yGas + pistonR + 2],
                   [portX - 8 - (yGas + pistonR + 2 + rB * 0.7) * 0.6, yGas + pistonR + 2]], 2 * (pistonR + 3)),
        ])
        fsX = muzzleX - 28
        rM = barrel_r(fsX)
        steelParts.extend([
            box_at(22, 2 * rM + 6, 2 * rM + 6, fsX, 0, 0),
            prism([[fsX - 8, rM + 3], [fsX + 8, rM + 3], [fsX + 3, rM + 24], [fsX - 3, rM + 24]], 7),
            box_at(4, 16, 2, fsX, rM + 17, 5), box_at(4, 16, 2, fsX, rM + 17, -5),
            box_at(1.6, 8, 1.6, fsX, rM + 22, 0),
            box_at(16, 6, 8, fsX - 4, -(rM + 5), 0),                                                         # bayonet lug
            rod_x(3, rxF + 40, fsX + 8, -(breechR + 4)),                                                     # cleaning rod
        ])
        # Wooden handguards: the upper round the gas tube, the lower under the barrel, and its retainer.
        hg0 = rxF + 38
        hg1 = hg0 + clamp(0.75 * (portX - hg0), 40, 165)
        yU = breechR * 0.5
        yL = -(breechR + 12)
        if portX - 62 > rxF + 50:
            woodParts.append((lathe(tube_profile(pistonR + 1.8, pistonR + 5.5, rxF + 40, portX - 62), 48), translation(0, yGas, 0)))
        woodParts.append(prism([[hg0, yU], [hg1, yU], [hg1 - 4, yL], [hg0 + 4, yL]], 2 * (breechR + 5)))
        steelParts.append(box_at(8, yU - yL + 2, 2 * (breechR + 5) + 2, hg1 + 4, (yU + yL) / 2, 0))
        # Trigger guard, grip, selector lever and the stock.
        xg0 = magX - magLen / 2 - 6
        gx = xg0 - 42
        steelParts.extend([
            box_at(xg0 - gx - 8, 2.5, 9, (xg0 + gx + 8) / 2, rbot - 26, 0),
            box_at(2.5, 26, 9, xg0, rbot - 13, 0),
            box_at(4, 14, 4, xg0 - 14, rbot - 8, 0),
            (box(85, 7, 1.2), chain(translation(rxR + 60, rbot * 0.35, rw + 0.6), rotation_z(-0.1))),
        ])
        woodParts.append(grip_at(gx, rbot, 88, 26, 0.32, 24))
        cgX = magX + 20
        buttX = min(cgX - nz(act.cg_distance, 0.4) * MM, rxR - 170)
        woodParts.append(prism([[rxR + 2, hDC * 0.55], [rxR + 2, rbot], [buttX, pivotY - 62], [buttX, pivotY + 42]], 34))
        steelParts.append(box_at(5, 108, 36, buttX - 2.5, pivotY - 10, 0))
    else:
        # Rifle: turned receiver rings with an ejection port between them, and a magazine below.
        recR = max(breechR + 2, raceR + 2.5)
        ringFront = rearX + max(18, breechR * 1.1)
        portFront = -(lugLen + 4)
        portLen = oal + 8
        portRearL = portFront - portLen
        bridgeLen = max(20, boltR * 2.4)
        bridgeRear = portRearL - bridgeLen
        boltRear = bridgeRear - 16
        magTop = -recR
        frontOfReceiver = ringFront
        yGas = recR + pistonR + 1.5
        yTube = max(boltR + 3.5, breechR + 3)
        rc = 1.0
        steelParts.append(lathe([
            [[raceR, portFront], [recR - rc, portFront]],
            [[recR - rc, portFront], [recR, portFront + rc]],
            [[recR, portFront + rc], [recR, ringFront - rc]],
            [[recR, ringFront - rc], [recR - rc, ringFront]],
            [[recR - rc, ringFront], [breechR - 0.3, ringFront]],
            [[breechR - 0.3, ringFront], [breechR - 0.3, rearX + 0.3]],  # barrel threads in here
            [[breechR - 0.3, rearX + 0.3], [raceR, rearX + 0.3]],
            [[raceR, rearX + 0.3], [raceR, portFront]],
        ]))
        steelParts.append(lathe(tube_profile(boltR + 0.3, recR, bridgeRear, portRearL, rc)))
        floorTop = -(boltR + 0.6)
        floorLen = ringFront - bridgeRear - 2
        well = [0, 0] if belt else [magX - magLen / 2 - 1, magX + magLen / 2 + 1]   # the magazine comes up through it
        steelParts.extend(cut_x(bridgeRear + 1, ringFront - 1, well[0], well[1],
                                lambda a, b: (box(b - a, recR + floorTop, recR * 1.3), translation((a + b) / 2, (-recR + floorTop) / 2, 0))))
        # Trigger and guard; the stock is a low wrist the bolt can run back over, rising to the butt.
        # The centre of mass is taken to be over the magazine.
        mX = magX
        guardR = max(13, recR * 0.85)
        guardX = portRearL - guardR * 0.7
        guardY = -recR - guardR * 0.55
        boltBack = max(oal + 15, stroke + 10)
        wristRear = bridgeRear - boltBack - 40
        cgX = mX
        buttX = min(cgX - nz(act.cg_distance, 0.4) * MM, wristRear - 60)
        wristTop = -(boltR + 4)
        wristBottom = -recR - max(22, guardR * 1.6)
        furnParts.extend([
            prism([[bridgeRear + 6, -recR * 0.2], [bridgeRear + 6, wristBottom], [wristRear, wristBottom], [wristRear, wristTop]], 2 * recR * 0.7),
            prism([[wristRear + 1, wristTop], [wristRear + 1, wristBottom], [buttX, min(pivotY - 60, wristBottom - 15)],
                   [buttX, max(pivotY + 45, wristTop)]], 2 * recR * 0.75),
            (lathe(torus_profile(guardR, 2.2), 64), chain(translation(guardX, guardY, 0), rotation_y(math.pi / 2))),
            box_at(4, guardR * 1.15, 5, guardX + 3, guardY + guardR * 0.05, 0),                     # trigger
        ])

    # ---- the feed: magazine or belt, and the feed cam the bolt group carries for a belt ----
    if kind == "gas" or kind == "direct_impingement":
        groupFront = -(lugLen + 10)
    elif delayed:
        groupFront = -max(14, boltR * 1.6)
    else:
        groupFront = -2
    # A loader's ready rack: behind the breech and the deflector guard, to the left.
    if wedgeLayout is not None:
        rack = Obj(x=wedgeLayout.guardRear - 250 - oal, y=0, z=-(wedgeLayout.ringHalf + 0.6 * d.rimR + 2 * d.rimR))
    else:
        rack = Obj(x=-2 * oal - 60, y=-(recR + 2 * d.rimR + 20), z=-(recR + 2 * d.rimR + 30))
    feed = build_feed(gun, Obj(dims=d, boltR=boltR, recR=recR, stroke=stroke, camTop=boltR, groupFront=groupFront,
                               rack=rack, chainDriven=chainGun,
                               rake=grip_rake(style) if handgun else 0))
    furnParts.extend(feed.furniture)
    steelParts.extend(feed.steel)
    # A tank gun's autoloader, behind and under the breech (autoloader.js): its own meshes, moved by range.js.
    loader = None
    if feed.geo.autoloader:
        loader = build_autoloader(gun, Obj(d=d, oal=oal, cart=cart, wedge=wedgeLayout, mountStroke=mountStroke))
    # A handgun's frame, grip and trigger guard, round its magazine; it pivots in the hand at the web.
    hand = None
    pivotYAt = pivotY
    if handgun:
        hand = build_handgun_frame(Obj(d=d, oal=oal, act=act, style=style, pivotY=pivotY, breechR=breechR,
                                       muzzleR=muzzleR, muzzleX=muzzleX, boreR=boreR, gateAngle=GATE_ANGLE),
                                   handR, feed.layout)
        steelParts.extend(hand.steel)
        furnParts.extend(hand.furniture)
        woodParts.extend(hand.wood)
        brightParts.extend(hand.bright)
        pivotX = hand.pivotX
        cgX = hand.cgX
        buttX = hand.buttX
        recR = hand.recR
        pivotYAt = hand.pivotY
    if autocannon:
        # The pedestal, from the yoke down to the ground the belts lie on.
        floor = nz(feed.layout.floor, rackGround - 600)
        pedestalParts.extend([rod_y(1.6 * d.rimR, floor + 8, rackGround, pivotX),
                              box_at(8 * d.rimR, 8, 8 * d.rimR, pivotX, floor + 4, 0)])

    # ---- the moving parts (local: bolt face at x = 0, closed) ----
    def bolt_body(r, rear, seg=96):
        """Body of a bolt or bolt head of radius r from `rear` to the face: nose ring, recess, firing-pin channel."""
        return lathe([
            [[pinR, rear], [r - 0.8, rear]],
            [[r - 0.8, rear], [r, rear + 0.8]],
            [[r, rear + 0.8], [r, -0.6]],
            [[r, -0.6], [r - 0.6, 0]],
            [[r - 0.6, 0], [noseR, 0]],
            [[noseR, 0], [noseR, noseX]],                  # nose ring around the rim
            [[noseR, noseX], [recessR, noseX]],
            [[recessR, noseX], [recessR, -0.05]],          # bolt-face recess
            [[recessR, -0.05], [pinR, -0.05]],
            [[pinR, -0.05], [pinR, rear]],                 # firing-pin channel
        ], seg)

    def extractor(length, r):
        return box_at(length + noseX, 3, 1.2, (noseX - length) / 2, 0, r + 0.3)

    def knob(x, r):
        """A knob on a stem out of the right side at x, for a bolt or carrier that is cocked by hand."""
        return [
            (lathe(rod_profile(2.5, 0, 16), 24), chain(translation(x, 0, r - 1), rotation_y(-math.pi / 2))),
            (lathe(sphere_profile(5, 16), 24), chain(translation(x, 0, r - 1), rotation_y(-math.pi / 2))),
        ]

    handKnob = not ar                  # an AR is cocked by the T-handle on the upper

    def rotating_head(length, n):
        """A bolt head that turns in a carrier: n lugs and an extractor."""
        lugs = []
        w = lugW * min(0.9, 2.6 / n)
        for k in range(n):
            lugs.append((box(lugLen * 0.8, lugH * 0.8, w),
                         chain(rotation_x((k * 2 * math.pi) / n), translation(-2 - lugLen * 0.4, headR + lugH * 0.35, 0))))
        return merge(bolt_body(headR, -length, 64), *lugs, extractor(20, headR))

    boltMesh = None
    carrier = None
    shroud = None
    barrelMesh = None
    lock = None
    rollers = None
    lever = None
    extra = Obj()                      # layout of the parts that follow the bolt
    handMeshes = Obj()                 # a handgun's own: slide, trigger, spring coil, cylinder, crane...
    handHammer = None
    if revolverGun:
        # Nothing slides: the cylinder turns. The cylinder stop (a revolver's "bolt") pops up into it from the frame.
        P = build_revolver_parts(Obj(d=d, style=style, act=act, boreR=boreR), handR)
        boltMesh = merge(box_at(6, 3, 3, cyl.Lc * 0.6, -cyl.rC - cyl.Ro - 0.2, 0))
        handMeshes.cylinder = P.cylinder
        if P.star is not None:
            handMeshes.star = P.star
        if hand.crane is not None:
            handMeshes.crane = hand.crane
            handMeshes.ejector = hand.ejector
        if hand.gate is not None:
            handMeshes.gate = hand.gate
            handMeshes.ejectorRod = hand.ejectorRod
        handHammer = P
    elif pistol:
        # The slide is the bolt group; its breech face and extractor are bright steel inside it.
        P = build_pistol_parts(Obj(d=d, style=style, barrel=barrel, deviceMesh=deviceMesh, breechR=breechR,
                                   muzzleR=muzzleR, act=act, kind=kind, rearX=rearX), handR)
        boltMesh = P.bolt
        handMeshes.slide = P.slide
        barrelMesh = P.barrelMesh
        lock = P.lock
        if lock is not None:
            extra.lockDrop = P.lockDrop
        if P.tilt is not None:
            extra.tilt = P.tilt
        if P.hammer is not None:
            handHammer = P
    elif kind == "bolt":
        handleLen = recR + 24
        handleAt = chain(translation(boltRear + 8, 0, 0), rotation_x(0.3), rotation_y(-math.pi / 2))
        lugY = boltR - 1 + (lugH + 1) / 2
        boltMesh = merge(
            bolt_body(boltR, boltRear),
            box_at(lugLen, lugH + 1, lugW, -2 - lugLen / 2, lugY, 0),
            box_at(lugLen, lugH + 1, lugW, -2 - lugLen / 2, -lugY, 0),
            extractor(30, boltR),
            (lathe(rod_profile(3.0, 0, handleLen), 32), handleAt),
            (lathe(sphere_profile(7.0, handleLen), 32), handleAt),
        )
        shroud = lathe(rod_profile(boltR * 0.92, boltRear - 14, boltRear - 0.3, 1.5))
    elif kind == "gas" or kind == "direct_impingement":
        headLen = lugLen + 10
        front = -headLen
        if kind == "direct_impingement" or ar:
            headLugs = 7
        elif ak:
            headLugs = 2
        else:
            headLugs = 6
        boltMesh = rotating_head(headLen, headLugs)
        parts = [
            lathe(tube_profile(headR + 0.3, boltR, boltRear, front, 0.8), 64),
            lathe(rod_profile(boltR, boltRear - 4, boltRear + 0.5, 1), 48),                        # carrier back
        ]
        if handKnob:
            parts.append(box_at(10, 6, 18, boltRear + 18, 2, boltR + 8))                # charging handle
        if kind == "gas":
            # Op rod from a lug on the carrier forward to the piston.
            rodR = max(1.5, pistonR * 0.42)
            parts.extend([
                box_at(16, yGas - boltR + 2, 2 * rodR + 3, front - 8, (yGas + boltR) / 2, 0),
                (lathe(rod_profile(rodR, front - 16, portX - cylLen + 8, 0.6), 24), translation(0, yGas, 0)),
                (lathe(rod_profile(pistonR, portX - cylLen + 4, portX - cylLen + 14, 0.6), 48), translation(0, yGas, 0)),
            ])
            if not ak:
                # Gas block and cylinder (an AK's are part of its gas tube, above).
                blockLen = max(14, 2 * pistonR + 8)
                steelParts.append(box_at(blockLen, yGas + pistonR + 3 - muzzleR * 0.4, 2 * (pistonR + 3), portX - blockLen / 2 + 3,
                                         (yGas + pistonR + 3 + muzzleR * 0.4) / 2, 0))
                steelParts.append((lathe(tube_profile(pistonR + 0.25, pistonR + 2.2, portX - cylLen, portX + 3), 48), translation(0, yGas, 0)))
        else:
            # Gas key on top of the carrier, which the gas tube runs into when it is home.
            keyFront = front - 6
            keyLen = 28
            parts.append(box_at(keyLen, yTube + 3 - boltR + 1, 6, keyFront - keyLen / 2, (yTube + 3 + boltR - 1) / 2, 0))
            steelParts.extend([rod_x(2.3, keyFront, portX - 2.3, yTube), rod_y(2.3, barrel_r(portX) - 1, yTube, portX - 2.3)])
            if not ar and not ak:
                steelParts.append(box_at(14, yTube + 4 - barrel_r(portX) * 0.4, 10, portX, (yTube + 4 + barrel_r(portX) * 0.4) / 2, 0))
        carrier = merge(*parts)
    elif kind == "blowback" or kind == "gas_delayed" or shortRecoil:
        boltMesh = merge(bolt_body(boltR, boltRear), extractor(25, boltR),
                         *(knob(boltRear + 8, boltR) if (handKnob and kind != "gas_delayed") else []))
        if shortRecoil:
            # The barrel and its extension (side plates reaching back past the bolt's front) are one part,
            # with the locking block that rises into the bolt from below.
            extRear = -(lugLen + 12)
            barrelMesh = merge(barrel, *([deviceMesh] if deviceMesh is not None else []),
                               box_at(rearX - extRear, boltR * 1.4, 1.5, (rearX + extRear) / 2, 0, boltR + 1.0),
                               box_at(rearX - extRear, boltR * 1.4, 1.5, (rearX + extRear) / 2, 0, -(boltR + 1.0)))
            lockH = max(2, boltR * 0.3)
            lock = merge(box_at(lugLen, lockH + 4, boltR * 1.1, -(lugLen / 2 + 6), -(boltR - lockH) - (lockH + 4) / 2, 0))
            extra.lockDrop = lockH + 0.8
        if kind == "gas_delayed":
            # The sleeve: round the barrel ahead of the receiver, closed in front of the port; rods tie it to the bolt.
            riS = breechR + 0.6
            roS = riS + 2.5
            gasLen = ((nz(act.gas_volume, 1e-6)) / (math.pi / 4 * nz(act.piston_diameter, 10e-3) ** 2)) * MM
            sleeveRear = frontOfReceiver + 2
            sleeveFront = max(portX + max(gasLen, nz(act.gas_stroke, 8e-3) * MM + 6), sleeveRear + 20)
            zRod = max(recR, roS) + 3
            carrier = merge(
                lathe(tube_profile(riS, roS, sleeveRear, sleeveFront - 3), 64),
                lathe(tube_profile(barrel_r(sleeveFront) + 0.3, roS, sleeveFront - 3, sleeveFront), 64),     # closes on the piston
                rod_x(2, boltRear + 3, sleeveRear + 8, 0, zRod), rod_x(2, boltRear + 3, sleeveRear + 8, 0, -zRod),
                box_at(6, 6, 2 * zRod + 4, boltRear + 3, 0, 0),                                               # yoke behind the bolt
                box_at(8, 5, zRod - roS + 1, sleeveRear + 4, 0, (roS + zRod) / 2),
                box_at(8, 5, zRod - roS + 1, sleeveRear + 4, 0, -(roS + zRod) / 2),
            )
            # The piston: a ring on the barrel just behind the port.
            steelParts.append(lathe(tube_profile(barrel_r(portX - 8) - 0.2, riS - 0.2, portX - 10, portX - 2), 64))
    elif chainGun:
        # A four-lug bolt head turning in a carrier; on the carrier's right, the arm out to the T-slot the
        # master link's roller rides up and down in (so only its travel along the bore moves the carrier).
        headLen = lugLen + 10
        cl = chainLayout.carrierLen if chainLayout is not None else 0.35 * oal
        boltMesh = rotating_head(headLen, 4)
        parts = [
            lathe(tube_profile(headR + 0.3, boltR, -cl, -headLen, 0.8), 64),
            lathe(rod_profile(boltR, -cl - 4, -cl + 0.5, 1), 48),
        ]
        if chainLayout is not None:
            xFront, yC, z, track = chainLayout.xFront, chainLayout.yC, chainLayout.z, chainLayout.track
            inner = math.sqrt(max(boltR ** 2 - yC ** 2, 1))
            parts.extend([
                box_at(16, 12, z - 5 - inner + 2, xFront, yC, (z - 5 + inner - 2) / 2),
                box_at(18, track.width + 16, 3, xFront, yC, z - 5),
            ])
        carrier = merge(*parts)
        boltRear = -cl
    elif wedge:
        # The breech block, its front face on the case head, with its firing mechanism behind it. It drops
        # to open; the crank on the ring's right side turns as it does.
        W = wedgeLayout if wedgeLayout is not None else Obj(
            blockT=max(1.8 * d.rimR, 20), blockW=2.9 * d.rimR, blockTop=1.15 * d.rimR,
            blockH=2.7 * d.rimR, ringHalf=2.2 * d.rimR)
        rimR = d.rimR
        boltMesh = merge(
            box_at(W.blockT, W.blockH, W.blockW, -W.blockT / 2, W.blockTop - W.blockH / 2, 0),
            rod_at(0.35 * rimR, -W.blockT - 0.45 * rimR, -W.blockT + 1, 0, 0, 32),                          # firing mechanism
            box_at(0.25 * W.blockT, 0.5 * rimR, W.blockW + 0.3 * rimR, -0.5 * W.blockT, W.blockTop - W.blockH + 0.3 * rimR, 0),  # guide ribs
        )
        arm = 1.5 * rimR
        extra.crank = Obj(px=-W.blockT / 2, py=W.blockTop - W.blockH / 2, z=W.ringHalf + 0.2 * rimR, turn=1.1)
        crankMesh = merge(
            box_at(0.4 * rimR, arm, 0.25 * rimR, 0, -arm / 2, 0),
            (lathe(rod_profile(0.22 * rimR, -0.2 * rimR, 0.2 * rimR), 24), chain(translation(0, -arm, 0), rotation_y(math.pi / 2))),
            (lathe(rod_profile(0.3 * rimR, -0.25 * rimR, 0.25 * rimR), 24), rotation_y(math.pi / 2)),
        )
        boltRear = -W.blockT
    else:
        # Delayed blowback: a short head, and the carrier behind it.
        headLen = max(14, boltR * 1.6)
        hR = max(boltR * 0.85, noseR + 0.6)
        head = [bolt_body(hR, -headLen, 64), extractor(headLen - 2, hR)]
        carrierParts = [
            lathe(rod_profile(boltR, boltRear, -headLen - 0.4, 1), 64),
            lathe(rod_profile(hR * 0.35, -headLen - 1, -headLen * 0.3, 0.4), 24),                # locking piece, into the head
        ]
        if handKnob:
            carrierParts.extend(knob(boltRear + 8, boltR))
        if kind == "roller_delayed":
            # Two rollers, axes upright, standing out of the head's sides into the receiver while locked.
            rr = max(1.4, hR * 0.28)
            rLen = hR * 1.1
            zr = hR + rr * 0.3

            def roller(z):
                return merge((lathe(rod_profile(rr, -rLen / 2, rLen / 2), 24), chain(translation(-headLen * 0.5, 0, z), rotation_z(math.pi / 2))))

            rollers = Obj(right=roller(zr), left=roller(-zr))
            extra.rollerIn = rr * 1.1
        else:
            # A lever pivoted in the top of the head; the carrier's tongue bears on its upper end.
            up = boltR * 0.7
            px = -headLen * 0.5
            py = hR * 0.3
            y0 = py - hR * 0.6
            y1 = hR + up
            lever = merge(box_at(3.5, y1 - y0, hR * 0.7, px, (y0 + y1) / 2, 0))
            carrierParts.append(box_at(px - 1.95 - (-headLen - 0.4), up * 0.8, hR * 0.7, (px - 1.95 - headLen - 0.4) / 2, hR + up * 0.55, 0))
            extra.lever = Obj(px=px, py=py, arm=y1 - py)
        boltMesh = merge(*head)
        carrier = merge(*carrierParts)
    # A belt's feed cam rides on the carrier (on a one-piece bolt, or a gas-delayed slide's bolt); a chain
    # gun's feeder is driven off its chain instead.
    if len(feed.cam) and not chainGun:
        if carrier is not None and kind != "gas_delayed":
            carrier = merge(carrier, *feed.cam)
        else:
            boltMesh = merge(boltMesh, *feed.cam)
    # Firing pin and cocking piece move together; tip 0.9 mm behind the face when cocked (a striker its travel).
    pinTravel = (nz(act.striker_travel, 6.4e-3) * MM) if (gun.trigger is not None and gun.trigger.type == "striker") else 1.3
    pinTip = -0.9 - (pinTravel - 1.3)   # a cocked striker sits back by its travel, less its protrusion
    striker = merge(
        lathe(rod_profile(pinR - 0.15, boltRear - 10, pinTip, 0.3), 24),
        lathe(rod_profile(boltR * 0.45, boltRear - 24, boltRear - 12, 1.0), 48),
    )
    # Hammer: pivoted below the bolt's path, its head resting on the tail of the firing pin. It
    # turns back (rotationZ(+angle) swings the head rearwards and down) as the carrier rides over
    # it; sized so the head sweeps about the carrier travel that cocks it, and lies below the
    # carrier when it is fully back.
    hammer = None
    if handHammer is not None and handHammer.hammer is not None:
        # A handgun's own: a spur hammer at a pistol frame's rear, or a revolver's big one behind its recoil shield.
        hammer = handHammer.hammer
        extra.hammer = handHammer.hammerAt
    elif act.hammer and kind not in ("bolt", "chain", "sliding_wedge") and not handgun:
        sear = (nz(act.hammer_angle, 60) * math.pi) / 180
        top = min(sear * 1.15, math.pi / 2)
        w = max(3, boltR * 0.45)
        t = max(4, boltR * 0.8)
        headH = max(5, boltR * 0.7)
        # An AK's shallow receiver keeps the pivot above its floor.
        deepest = -magTop - 1.5 - w * 0.45 + headH / 2 if ak else boltR * 4
        length = min(clamp((nz(act.hammer_cock_travel, 0.025) * MM) / math.sin(top), boltR * 1.8, boltR * 4), deepest)
        hammer = merge(
            box_at(w, length - headH / 2, t, 0, (length - headH / 2) / 2, 0),                         # arm
            box_at(w * 1.5, headH, t * 1.1, w * 0.25, length - headH / 2, 0),                       # head
            box_at(w * 1.2, w, t, -w * 0.6, length * 0.55, 0),                                      # sear notch
            (lathe(rod_profile(w * 0.45, -t * 0.9, t * 0.9), 24), rotation_y(-math.pi / 2)),      # pivot pin
        )
        extra.hammer = Obj(px=boltRear - 24 - w, py=-length + headH / 2, sear=sear)
    # A chain gun's drive: a link (drawn round the track), the master link with its roller pointing in
    # at the carrier's T-slot, and a sprocket (a disc with a spoke, so its turning shows).
    chainMeshes = Obj()
    if chainLayout is not None:
        r = chainLayout.track.radius
        chainMeshes.chainLink = box(CHAIN_PITCH * 0.9, 5, 4)
        chainMeshes.masterLink = merge(box(CHAIN_PITCH * 1.6, 8, 6), (lathe(rod_profile(3.2, -9, 1), 16), rotation_y(-math.pi / 2)))
        chainMeshes.sprocket = merge((lathe(rod_profile(max(r - 1.5, 2), -2.5, 2.5), 32), rotation_y(-math.pi / 2)),
                                     box_at(2 * max(r - 1.5, 2), 3, 6, 0, 0, 0))
    # A wedge's striker is its firing mechanism's pin, in the block; a revolver's is in its recoil shield.
    if wedge:
        strikerMesh = lathe(rod_profile(pinR, boltRear - 0.3 * d.rimR, -0.9, 0.3), 24)
    elif revolverGun:
        strikerMesh = hand.firingPin
    else:
        strikerMesh = striker
    # A handgun's trigger, recoil spring and slide finish; a revolver's cylinder and its loading.
    handLayout = None
    if hand is not None:
        tr = nz(gun.trigger, Obj())
        handMeshes.trigger = hand.trigger
        if hand.coil is not None:
            handMeshes.coil = hand.coil
        handLayout = Obj(
            revolver=revolverGun, rake=hand.rake, gripBottom=hand.gripBottom,
            trigger=Obj(hand.triggerAt, travel=nz(tr.travel, 3e-3) * MM, da=nz(tr.da_travel, 12e-3) * MM,
                        type=nz(tr.type, "single_action"), pullTime=nz(tr.pull_time, 0.12)),
            spring=hand.spring,
            slideMaterial="steel" if style == "1911" else "black",
            finish="bright" if style == "revolver" else "steel",
        )
        if revolverGun:
            handLayout.cyl = Obj(cyl, shield=handR.shield, top=handR.top, crane=hand.craneAt,
                                 gate=hand.gateAt, rod=hand.rod, gateAngle=GATE_ANGLE,
                                 loading=nz(gun.feed.loading if gun.feed is not None else None, "swing_out"))

    meshes = Obj(steel=merge(*steelParts), furniture=merge(*furnParts), bolt=boltMesh, striker=strikerMesh)
    if paintParts:
        meshes.paint = merge(*paintParts)
    if brightParts:
        meshes.bright = merge(*brightParts)
    for k, v in handMeshes.entries():
        meshes[k] = v
    if mountParts:
        meshes.mount = merge(*mountParts)
    if pedestalParts:
        meshes.pedestal = merge(*pedestalParts)
    if crankMesh is not None:
        meshes.crank = crankMesh
    if feed.meshes.rack is not None:
        meshes.rack = feed.meshes.rack
    if loader is not None:
        for k, v in loader.meshes.entries():
            meshes[k] = v
    for k, v in chainMeshes.entries():
        meshes[k] = v
    if woodParts:
        meshes.wood = merge(*woodParts)
    if shroud is not None:
        meshes.shroud = shroud
    if carrier is not None:
        meshes.carrier = carrier
    if barrelMesh is not None:
        meshes.barrel = barrelMesh
    if lock is not None:
        meshes.lock = lock
    if rollers is not None:
        meshes.rollerRight = rollers.right
        meshes.rollerLeft = rollers.left
    if lever is not None:
        meshes.lever = lever
    if hammer is not None:
        meshes.hammer = hammer
    if len(feed.magazine):
        meshes.magazine = merge(*feed.magazine)
    if feed.meshes.follower is not None:
        meshes.magFollower = feed.meshes.follower
    if feed.meshes.link is not None:
        meshes.link = feed.meshes.link
        meshes.feedSlide = feed.meshes.feedSlide
        meshes.feedLever = feed.meshes.feedLever
        meshes.cover = feed.meshes.cover
        meshes.ground = feed.meshes.ground
    for k, v in round_meshes(cart).entries():
        meshes[k] = v

    layout = Obj(
        extra,
        bore=2 * rb, boreR=boreR, muzzleX=muzzleX, rearX=rearX, breechR=breechR, muzzleR=muzzleR, recR=recR, boltR=boltR,
        buttX=buttX, pivot=[nz(pivotX, buttX), pivotYAt], cgX=cgX, style=style, mech=mech,
        hand=handLayout, mounted=mounted, mountStroke=mountStroke, chain=chainLayout, wedge=wedgeLayout,
        round=round_layout(cart),
        device=device, deviceLength=device.L if device is not None else 0,
        flashX=muzzleX + (device.L if device is not None else 0),
        boltRear=boltRear - 24, portFront=portFront, portRear=portRearL, bridgeRear=bridgeRear, oal=oal,
        stroke=stroke, pinTravel=pinTravel,
        seat=cart.seat, projectileLength=cart.projectileLength, coreMaterial=cart.coreMaterial,
        caseLength=d.length, head=d.head, caseInnerR=d.innerR, neckX=d.xn, rimR=d.rimR,
        feed=feed.layout, autoloader=loader.layout if loader is not None else None,
    )
    return Obj(cartridge=cart, meshes=meshes, layout=layout, warnings=warnings)
