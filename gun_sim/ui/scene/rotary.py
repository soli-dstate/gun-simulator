# Rotary guns in 3D, as gun_sim/rotary.py has them: a Gatling's cluster of barrels, each with a bolt on a
# cam, or a revolver cannon's drum of chambers behind one barrel. This module builds the shared parts
# (barrels or drum, the rotor's frame, the bolts) and animates them; each gun's look (housing, motor,
# grips, feed, mount...) is a style in rotary_styles/.
#
# Geometry: see rotary_kit.py for the frames and the station angles. The rotor's axis is geo.R below the
# bore line, so the station at the top is on the bore the projectile, flash and smoke already use.
#
# A style is a module exporting build(gun, geo) -> {
#   steel, furniture, paint, wood, bright: parts in the GUN's frame that recoil with it (dark steel, black,
#     olive paint, wood, bright steel);
#   rotorSteel, rotorBright, rotorPaint: extra parts that turn with the rotor, in the ROTOR frame (clamps...);
#   mount: parts that pitch with the gun but do not recoil (a cradle); pedestal: fixed parts (olive and black);
#   feedPath, returnPath: polylines [[x, y, z], ...] in the gun's frame, or null. feedPath runs from outside
#     the gun and ENDS at geo.feedPoint: rounds ride it into the gun as the rotor takes them. returnPath
#     starts at geo.ejectPoint: with it the cases ride out along it (a linkless gun returns them to its drum),
#     without it they are thrown clear;
#   layout: { recR, buttX, boltRear, pivot: [x, y], cgX, camera?: {x, y, width} }: recR the radius of the
#     gun's body about the bore line (camera framing), buttX the rearmost x of the whole gun, boltRear the
#     rotor's rear face, pivot where the gun pitches (a mount's trunnions), camera the breech view.
# }
# All lists are optional.
#
# The animation. The rotor turns by phi(t) from the action simulation (rotary.time/phi, from the first
# ignition: the spin-up comes first, at negative times). A station at angle theta = phi + 2 pi k / K has its
# bolt at -camTravel(theta) along the bore. Each fired shot j is one round's life in its station: fed at
# phi_fire - (2 pi - feed), fired at phi_fire, thrown out at phi_fire + eject; all follow from the shot times.
# Rounds queue up the feed path, advancing a pitch for every station that passes the feeder.

import math

from .cartridge import round_layout, round_meshes
from .jsobj import Obj, clamp, nz, smooth
from .lathe import lathe
from .mat4 import apply, chain, rotation_x, translation
from .meshops import item, merge
from .rotary_kit import (TAU, barrel_mesh, bolt_mesh, cam_angles, cam_travel, path_length, path_point,
                         rotary_geo, station_yz, tube_x)  # cam_angles is re-exported here, as rotary.js does
from .rotary_styles import STYLES
from .shapes import rod_profile, tube_profile

MM = 1e3
EASE = 0.15                  # s (display), as range_view.py's PIN_FALL: the rotor eases to where the shot starts it
CASE_CAP = 70                # thrown cases kept in the air
CHUTE_CAP = 44               # rounds drawn on the feed path
RETURN_CAP = 40              # cases drawn on the return path


def interp(xs, ys, x):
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
        mid = (lo + hi) >> 1
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    den = xs[hi] - xs[lo]
    if den == 0 or den != den:      # JS's `|| 1` also takes NaN
        den = 1
    return ys[lo] + ((ys[hi] - ys[lo]) * (x - xs[lo])) / den


# ---------- building ----------

def build_rotary(gun, cart, warnings=None):
    """The rotary gun's meshes and layout, in the shape build_rifle() returns (SI in, mm out)."""
    if warnings is None:
        warnings = []
    geo = rotary_geo(gun, cart)
    d, K, R = cart.dims, geo.K, geo.R
    style_build = STYLES[geo.style] if geo.style in STYLES else STYLES["rotary"]
    style = nz(style_build(gun, geo), Obj())

    def style_list(k):
        return nz(style[k], [])

    def at(k):   # station k in the rotor frame (y, z)
        return [R * math.cos((TAU * k) / K), -R * math.sin((TAU * k) / K)]

    # The rotor: barrels (or chambers) held by a plate, a shaft and a rear plate between which the bolts run.
    rotor_steel = []
    shaft_r = max(R - geo.boltR - 4, 6)
    rear_plate = [lathe(rod_profile(R + geo.boltR + 6, geo.rotorRear, geo.rotorRear + 10), 64)]
    statics = Obj(steel=[*style_list("steel")])
    if geo.revolver:
        # A drum: a tube round each chamber, tied by a ring and a shaft, and the one barrel fixed on the bore line.
        ro = geo.baseR + 6
        for k in range(K):
            y, z = at(k)
            rotor_steel.append(tube_x(geo.baseR + 0.3, ro, 0, d.length + 3, y, z, 32))
        rotor_steel.append(lathe(tube_profile(shaft_r * 0.6, R + 0.4 * ro, 0.35 * d.length, 0.35 * d.length + 12), 64))
        rotor_steel.extend([lathe(rod_profile(shaft_r, geo.rotorRear, 0.35 * d.length), 48), *rear_plate])
        statics.steel.append(barrel_mesh(geo, False))
    else:
        for k in range(K):
            y, z = at(k)
            rotor_steel.append((barrel_mesh(geo, True), translation(0, y, z)))
        rotor_steel.append(lathe(rod_profile(geo.envelopeR, geo.rearX, geo.rearX + geo.plateT), 64))      # the barrels' plate
        rotor_steel.extend([lathe(rod_profile(shaft_r, geo.rotorRear, geo.rearX), 48), *rear_plate])
    rotor_steel.extend(style_list("rotorSteel"))

    def group(parts):
        return merge(*parts) if len(parts) else None

    meshes = Obj()

    def put(name, parts):
        m = group(parts)
        if m is not None:
            meshes[name] = m

    put("steel", statics.steel)
    put("furniture", style_list("furniture"))
    put("paint", style_list("paint"))
    put("wood", style_list("wood"))
    put("bright", style_list("bright"))
    put("mount", style_list("mount"))
    put("pedestal", style_list("pedestal"))
    put("rotorSteel", rotor_steel)
    put("rotorBright", style_list("rotorBright"))
    put("rotorPaint", style_list("rotorPaint"))
    meshes.rotorBolt = bolt_mesh(geo)
    for name, mesh in round_meshes(cart).entries():     # Object.assign(meshes, roundMeshes(cart))
        meshes[name] = mesh

    sl = nz(style.layout, Obj())
    feed_path = style.feedPath if (style.feedPath is not None and len(style.feedPath) > 1) else None
    return_path = style.returnPath if (style.returnPath is not None and len(style.returnPath) > 1) else None
    mounted = nz(gun.shooter, Obj()).stance == "mount"
    gfeed = nz(gun.feed, Obj())
    feed_type = nz(gfeed.type, "belt")
    capacity = math.floor(nz(gfeed.capacity, 500 if feed_type == "linkless" else 100) + 0.5)
    recR = nz(sl.recR, geo.envelopeR + 30)
    buttX = nz(sl.buttX, geo.rotorRear - 60)
    camera = nz(sl.camera, Obj(x=(geo.rotorRear + d.length) / 2, y=geo.axisY,
                               width=7 * geo.R + 4 * geo.rimR + 200))
    rotary = Obj(
        geo, camera=camera, feedPath=feed_path, returnPath=return_path,
        feedLen=path_length(feed_path) if feed_path is not None else 0,
        returnLen=path_length(return_path) if return_path is not None else 0,
        hasStyle=geo.style in STYLES,
    )
    return Obj(
        cartridge=cart,
        meshes=meshes,
        layout=Obj(
            bore=gun.barrel.bore_diameter * MM, boreR=geo.boreR, muzzleX=geo.muzzleX, rearX=geo.rearX, breechR=geo.breechR,
            muzzleR=geo.muzzleR, recR=recR, boltR=geo.boltR, buttX=buttX,
            pivot=nz(sl.pivot, [geo.rotorRear / 2, geo.axisY - 60]),
            cgX=nz(sl.cgX, geo.rotorRear / 2), style=geo.style,
            mech=Obj(kind="rotary", ratio=1, unlock=0),
            mounted=mounted, mountStroke=nz(nz(gun.mount, Obj()).stroke, 0.03) * MM,
            chain=None, wedge=None, hand=None,
            round=round_layout(cart),
            device=None, deviceLength=0, flashX=geo.muzzleX,
            boltRear=nz(sl.boltRear, geo.rotorRear), portFront=0, portRear=geo.rotorRear, bridgeRear=geo.rotorRear,
            oal=geo.oal,
            stroke=geo.stroke, pinTravel=0,
            seat=cart.seat, projectileLength=cart.projectileLength, coreMaterial=cart.coreMaterial,
            caseLength=d.length, head=d.head, caseInnerR=d.innerR, neckX=d.xn, rimR=d.rimR,
            feed=Obj(type=feed_type, capacity=capacity, belt=False, rackStatic=False, geo=Obj(hand=False),
                     rounds=lambda *_args: [], rake=0,
                     label="chute" if feed_type == "linkless" else "belt"),
            autoloader=None, rotary=rotary,
        ),
        warnings=warnings,
    )


# ---------- the shot's table ----------

def start_rotary(r, result):
    """
    Called as a shot starts: the rotor's series and the life of every round, with phi shifted by a whole number of
    stations so the rotor carries on from where it rests. Sets r.shot.rot (null if the result has no rotor).
    """
    s = r.shot
    rot = result.action.rotary if result.action is not None else None
    G = r.layout.rotary
    s.rot = None
    if rot is None or rot.time is None or len(rot.time) == 0:
        return
    K = int(nz(rot.stations, G.K))     # a count, though it comes through JSON as a float
    pa = TAU / K
    ang = Obj(dwell=rot.dwell, extract=rot.extract, rear=rot.rear, lock=rot.lock, feed=rot.feed, eject=rot.eject)
    shift = pa * math.floor((r.rotRest - rot.phi[0]) / pa + 0.5)
    phi = [v + shift for v in rot.phi]
    times = nz(result.action.shot_times, [])
    rounds = []
    for t in times:
        raw = interp(rot.time, phi, t)
        station = ((math.floor(-raw / pa + 0.5) % K) + K) % K
        phi_fire = math.floor((raw + station * pa) / TAU + 0.5) * TAU - station * pa   # the station is exactly at the top
        rounds.append(Obj(t=t, station=station, phiFire=phi_fire,
                          phiFeed=phi_fire - (TAU - ang.feed), phiEject=phi_fire + ang.eject))
    by_station = [[] for _ in range(K)]
    for j, q in enumerate(rounds):
        by_station[q.station].append(j)
    ar = result.action.rounds
    mag0 = nz(ar[0] if (ar is not None and len(ar) > 0) else None, len(rounds))
    s.rot = Obj(
        K=K, pa=pa, ang=ang, time=rot.time, phi=phi, speed=rot.speed, cluster=nz(rot.cluster, []),
        rounds=rounds, byStation=by_station,
        start=phi[0], rest=r.rotRest, mag0=mag0, nextEject=0, ended=False,
    )


def rotary_phi(r):
    """The rotor's angle (rad) now: the shot's, easing in from where it rested; else at rest."""
    rot = r.shot.rot if r.shot is not None else None
    if rot is None:
        return r.rotRest
    phi = interp(rot.time, rot.phi, r.tSim)
    return (rot.rest + (phi - rot.rest) * smooth(r.T / EASE)) if r.T < EASE else phi


def round_at(rot, i, phi):
    """The round in station i with the rotor at phi: its index, or -1."""
    lst = rot.byStation[i]
    lo, hi, best = 0, len(lst) - 1, -1
    while lo <= hi:
        mid = (lo + hi) >> 1
        if rot.rounds[lst[mid]].phiFeed <= phi:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return lst[best] if (best >= 0 and phi < rot.rounds[lst[best]].phiEject) else -1


def cluster_recoil(r, rot):
    """How far the barrels (or the drum) have recoiled in the receiver, mm (the recoil drive's)."""
    return interp(rot.time, rot.cluster, r.tSim) * MM if (rot is not None and len(rot.cluster) > 0) else 0


def rotary_barrel(r, j, t):
    """[y, z] of the barrel that fired shot j, at simulation time t (it turns on as the bullet leaves)."""
    rot = r.shot.rot if r.shot is not None else None
    G = r.layout.rotary
    if rot is None or not (0 <= j < len(rot.rounds)):
        return [0, 0]
    return station_yz(G, interp(rot.time, rot.phi, t) + rot.rounds[j].station * rot.pa)


# ---------- stepping ----------

def step_rotary(r):
    """Each step of a shot: throw the cases whose station has reached the port, and keep the book."""
    s = r.shot
    rot = s.rot
    G = r.layout.rotary
    if rot is None:
        return
    phi = interp(rot.time, rot.phi, r.tSim)
    a = s.result.action
    if G.returnPath is None:
        while rot.nextEject < len(rot.rounds) and rot.rounds[rot.nextEject].phiEject <= phi:
            q = rot.rounds[rot.nextEject]
            rot.nextEject += 1
            # The station is at the port, the case drawn back eject mm. It leaves outwards with the rotor's own speed.
            th = rot.ang.eject
            y, z = station_yz(G, th)
            w = interp(rot.time, rot.speed, r.tSim)
            xc = cluster_recoil(r, rot)
            world = apply(r._gun_matrix(), [G.ejectPoint[0] - xc, y, z])
            out = [math.cos(th), -math.sin(th)]
            tan = [-math.sin(th), -math.cos(th)]
            speed = 2200 + 400 * ((q.station * 7) % 5) / 4           # mm/s, a little different for each
            r.ejected.append(Obj(
                kind="spent", pos=world,
                vel=[-300 + 90 * ((q.station * 3) % 5), speed * out[0] + w * G.R * tan[0], speed * out[1] + w * G.R * tan[1]],
                spin=0, spinRate=-30, tumble=0, tumbleRate=14, age=0,
            ))
        if len(r.ejected) > CASE_CAP:
            del r.ejected[:len(r.ejected) - CASE_CAP]
    else:
        while rot.nextEject < len(rot.rounds) and rot.rounds[rot.nextEject].phiEject <= phi:
            rot.nextEject += 1
    if not rot.ended and r.tSim >= rot.time[-1]:
        rot.ended = True
        r.mag = nz(a.rounds_left, r.mag)


# ---------- drawing ----------

def rotary_parts(r, gun_at, mount_at, M):
    """The gun's own meshes as draw items (the rotor turned to its angle). M: range_view.py's materials."""
    m = r.meshes
    G = r.layout.rotary
    rot = r.shot.rot if r.shot is not None else None
    phi = rotary_phi(r)
    r._rotPhi = phi
    r.rotRest = phi
    rotor_at = chain(gun_at, translation(-cluster_recoil(r, rot), G.axisY, 0), rotation_x(-phi))
    still = translation(0, 0, 0)
    items = []

    def add(name, model, material):
        if m[name] is not None:
            items.append(item(m[name], model, material))     # clip defaults to True, as the renderer does for undefined

    add("steel", gun_at, M.steel)
    add("furniture", gun_at, M.black)
    add("wood", gun_at, M.wood)
    add("paint", gun_at, M.paint)
    add("bright", gun_at, M.bolt)
    add("mount", mount_at, M.paint)
    add("pedestal", still, M.black)
    add("rotorSteel", rotor_at, M.steel)
    add("rotorBright", rotor_at, M.bolt)
    add("rotorPaint", rotor_at, M.paint)
    return items


def rotary_draw(r, items, add_round, gun_at, M):
    """
    The bolts, the rounds in the stations, the rounds queueing up the feed and the cases riding out.
    add_round(kind, model) is range_view.py's. Everything is O(stations + rounds on the paths) per frame.
    """
    G = r.layout.rotary
    m = r.meshes
    rot = r.shot.rot if r.shot is not None else None
    phi = r._rotPhi
    K = G.K
    pa = TAU / K
    ang = nz(rot.ang if rot is not None else None, G.ang)
    xc = cluster_recoil(r, rot)
    for i in range(K):
        th = phi + i * pa
        y, z = station_yz(G, th)
        x = -cam_travel(th, ang, G.stroke) - xc
        items.append(item(m.rotorBolt, chain(gun_at, translation(x, y, z), rotation_x(-th)), M.bolt, False))
        j = round_at(rot, i, phi) if rot is not None else -1
        if j >= 0:
            add_round("spent" if phi >= rot.rounds[j].phiFire else "live", chain(gun_at, translation(x, y, z)))
    # The rounds waiting on the feed path: round j reaches the feeder as the rotor reaches its phiFeed.
    if G.feedPath is not None:
        pitch = G.linkPitch
        feed_len = G.feedLen
        n = len(rot.rounds) if rot is not None else 0
        have = rot.mag0 if rot is not None else r.mag
        g = 0
        if rot is not None and n:
            g = clamp((phi - rot.rounds[0].phiFeed) / pa, 0, n - 1)
        j = math.ceil(g - 1e-9)
        shown = 0
        while j < have and shown < CHUTE_CAP:
            s = (j - g) * pitch
            if s > feed_len:
                break
            p = path_point(G.feedPath, feed_len - s)
            add_round("live", chain(gun_at, translation(p[0], p[1], p[2])))
            j += 1
            shown += 1
    # The cases riding the return path away from the port.
    if G.returnPath is not None and rot is not None and len(rot.rounds) > 0:
        lo, hi, top = 0, len(rot.rounds) - 1, -1
        while lo <= hi:
            mid = (lo + hi) >> 1
            if rot.rounds[mid].phiEject <= phi:
                top = mid
                lo = mid + 1
            else:
                hi = mid - 1
        j = top
        shown = 0
        while j >= 0 and shown < RETURN_CAP:
            s = ((phi - rot.rounds[j].phiEject) / pa) * G.linkPitch
            if s > G.returnLen:
                break
            p = path_point(G.returnPath, s)
            add_round("spent", chain(gun_at, translation(p[0], p[1], p[2])))
            j -= 1
            shown += 1


# ---------- readout ----------

def rate(r):
    """The rotor's rounds/min now."""
    rot = r.shot.rot if r.shot is not None else None
    return (interp(rot.time, rot.speed, r.tSim) * rot.K * 60) / TAU if rot is not None else 0


def rotary_phase(r, phase):
    """The HUD's phase line, replacing range_view.py's where the rotor decides it."""
    rot = r.shot.rot if r.shot is not None else None
    a = r.shot.result.action if r.shot is not None else None
    if rot is None or r.T < EASE:
        return phase
    t = r.tSim
    last = nz(a.shot_times[-1] if a.shot_times else None, 0)
    if t < 0:
        return f"Spinning up: {math.floor(rate(r) + 0.5):,} rounds/min"
    if r.exitT is None or t - r.exitT < 0.003:
        return phase
    if t <= last:
        return f"Firing: {math.floor(rate(r) + 0.5):,} rounds/min"
    if t <= a.rotary.end:
        return "Belt empty: the rotor clears the gun" if a.status == "empty" else "Last round fired: the rotor clears the gun"
    return "Smoke" if (a.status == "fired" or a.status == "empty") else f"Smoke · {a.status}"


def rotary_rows(r):
    """Extra HUD rows: the rotor's speed."""
    if r.shot is None or r.shot.rot is None:
        return []
    return [["rotor", f"{math.floor(rate(r) + 0.5):,} rounds/min"]]


def rotary_camera(L):
    """Camera: the breech view of a rotary gun."""
    return L.rotary.camera
