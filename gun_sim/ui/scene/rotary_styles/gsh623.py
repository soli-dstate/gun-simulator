# The GSh-6-23: six short barrels in a squat, stout housing, driven by the gas of its own barrels. Each barrel
# has a gas cylinder beside it, riding with it in the rotor frame, from its gas port back to the rotor plate. A
# pyrotechnic starter holder sits on top of the front collar; the belt comes in from the left, to the feeder at the
# bottom. The mount is a cradle on trunnions, on a field pedestal.

import math

from ..jsobj import Obj
from ..lathe import lathe
from ..mat4 import translation
from ..meshops import box_at, merge, pin_z, rod_y
from ..rotary_kit import axis_rod, axis_shell, chute_frame, path_length, station_matrix, tube_x
from ..shapes import rod_profile

TWO_PI = 2 * math.pi


def belt_links(path, pitch, cross=10):
    """A row of small links along each leg of a belt path (axis-aligned legs), spaced `pitch` apart. Parts."""
    parts = []
    for i in range(1, len(path)):
        a, b = path[i - 1], path[i]
        length = math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        n = max(1, math.floor(length / pitch))
        axis = next((j for j in range(3) if abs(b[j] - a[j]) > 1e-6), None)
        if axis is None:
            continue
        size = [cross, cross, cross]
        size[axis] = 0.7 * pitch
        for j in range(n):
            f = (j + 0.5) / n
            p = [a[q] + (b[q] - a[q]) * f for q in range(3)]
            parts.append(box_at(size[0], size[1], size[2], p[0], p[1], p[2]))
    return parts


def build(gun, geo):
    R, K = geo.R, geo.K
    x0 = geo.rotorRear - 8                 # rear of the housing
    x1 = geo.rearX + geo.plateT + 8        # front of the housing (the barrel plate's front)
    collarX = -40                          # where the front bearing collar begins
    ri = geo.rollerR + 3                   # inside radius: clears the rollers
    ro = ri + 15                           # main housing outside radius
    roC = ri + 30                          # front bearing collar outside radius
    windows = [Obj(theta=geo.ang.feed, half=0.5), Obj(theta=geo.ang.eject, half=0.45)]

    # ---- housing (painted) ----
    paint = [
        *axis_shell(geo, ri, ro, x0, collarX, windows),
        *axis_shell(geo, ri, roC, collarX, x1, windows),
        axis_rod(geo, ro + 4, x0 - 30, x0),           # rear cover
    ]

    # ---- starter cartridge holder on top of the front collar: a fat cylinder of squib chambers ----
    yS = geo.axisY + roC + 22
    steel = [
        (lathe(rod_profile(24, -20, 30), 48), translation(0, yS, 0)),
    ]
    for k in range(6):
        a = (k * TWO_PI) / 6
        steel.append((lathe(rod_profile(3.5, -20, 36, 1), 12), translation(0, yS + 24 * math.cos(a), 24 * math.sin(a))))
    # The short feed-in box on the gun's left side, joining the holder to the collar.
    steel.append(box_at(44, 34, 30, 0, geo.axisY + roC + 16, -34))

    # ---- gas cylinders: one per barrel, in the barrel's local frame (axis = x, +y outward, +z tangential) ----
    gasX = geo.seat + 550                  # the gas port, 0.55 m from the seat
    zt = geo.breechR + 8                   # the cylinder's offset from the barrel axis
    rg = geo.barrelR(gasX)
    piston_local = merge(
        tube_x(0, 7, geo.rearX + geo.plateT, gasX, 0, zt, 16),          # the cylinder, back to the rotor plate
        box_at(28, 20, zt - rg + 6, gasX, 0, (rg + zt) / 2),           # the gas block where it meets the barrel
    )
    rotorSteel = []
    for k in range(K):
        rotorSteel.append((piston_local, station_matrix(geo, k)))

    # ---- barrel clamps: solid discs about the rotor's axis, enclosing the barrels (rotor frame) ----
    for a, b in ((440, 470), (930, 960)):
        Ro = R + geo.barrelR((a + b) / 2) + 5
        rotorSteel.append(lathe(rod_profile(Ro, a, b), 64))

    # ---- belt feed: from the left at the bottom, to the feeder ----
    fx, fy, fz = geo.feedPoint
    feed_path = [[fx, -230, -250], [fx, -230, fz], [fx, fy, fz]]
    furniture = [*chute_frame(geo, feed_path), *belt_links(feed_path, geo.linkPitch)]

    # ---- mount: a cradle with side plates and trunnions (pitches with the gun) ----
    pivotX = (x0 + x1) / 2
    pivotY = geo.axisY
    zP = roC + 14
    cx = (x0 + x1) / 2
    cLen = x1 - x0
    mount = [
        box_at(cLen, 2 * (roC + 10), 14, cx, pivotY, zP),
        box_at(cLen, 2 * (roC + 10), 14, cx, pivotY, -zP),
        pin_z(12, zP + 22, pivotX, pivotY),
    ]

    # ---- pedestal: two posts and a base, the ground ~700 mm below the rotor axis ----
    floor = geo.axisY - 700
    bearZ = roC + 34
    pedestal = [
        rod_y(18, floor + 8, pivotY, pivotX, -bearZ),
        rod_y(18, floor + 8, pivotY, pivotX, bearZ),
        box_at(50, 40, 20, pivotX, pivotY, -bearZ),
        box_at(50, 40, 20, pivotX, pivotY, bearZ),
        box_at(340, 16, 2 * bearZ + 40, pivotX, floor + 8, 0),
    ]

    return Obj(
        steel=steel,
        paint=paint,
        furniture=furniture,
        rotorSteel=rotorSteel,
        mount=mount,
        pedestal=pedestal,
        feedPath=feed_path,
        returnPath=None,
        layout=Obj(
            recR=R + roC + 12,
            buttX=x0 - 30,
            boltRear=x0,
            pivot=[pivotX, pivotY],
            cgX=pivotX,
            camera=Obj(x=-120, y=-60, width=640),
        ),
    )
