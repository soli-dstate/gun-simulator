# The M61A1 Vulcan: six 20 mm barrels on a rotor in an olive housing, a hydraulic drive motor and gearbox
# beside the breech on the right, a linkless feed chute from the rear into the bottom feeder, a return chute for
# the empty cases, a cradle clamp on trunnions, and an aircraft-style pedestal frame below.

import math

from ..jsobj import Obj
from ..lathe import lathe
from ..mat4 import chain, rotation_y, translation
from ..meshops import box_at, rod_y
from ..rotary_kit import axis_rod, axis_tube, axis_shell, chute_frame, segment, tube_path
from ..shapes import rod_profile, sphere_profile


# A lathe part built along x (from 0 to its length) turned to run along +z and placed at (x, y, z0).
def z_part(profile, x, y, z0, seg=48):
    return (lathe(profile, seg), chain(translation(x, y, z0), rotation_y(-math.pi / 2)))


# Round carriers along a chute: a spine tube, a ball joint at each vertex, and the channel plates.
def chute_parts(geo, path):
    return [
        *chute_frame(geo, path),
        *tube_path(9, path),
        *[(lathe(sphere_profile(9), 16), translation(*p)) for p in path],
    ]


def build(gun, geo):
    R = geo.R
    ax = geo.axisY
    ri = geo.rollerR + 3                 # inner radius clears the rollers
    xRear = geo.rotorRear - 8            # rear face of the housing
    xStep = -150                         # the rear section (wider) ends here
    xFront = 50                          # front of the housing, past the barrel plate
    roMain = ri + 8
    roRear = roMain + 6
    windows = [Obj(theta=geo.ang.feed, half=0.5), Obj(theta=geo.ang.eject, half=0.5)]
    xp = -100                            # trunnion x (the pivot)
    zPost = roRear + 62                  # pedestal posts, outside the trunnion ends
    floor = ax - 800

    # The feed: from the rear and the left, above, down and under the housing, then up radially into the feeder.
    fx, fy, fz = geo.feedPoint
    dy, dz = geo.feedDir
    feed_path = [
        [-430, 40, -250],
        [-430, -200, -250],
        [-430, -200, 10],
        [fx, -200, 10],
        [fx, fy + dy * 90, fz + dz * 90],
        [fx, fy, fz],
    ]
    # The return: out radially through the ejection window, back (-x) and down.
    ex, ey, ez = geo.ejectPoint
    ody, odz = geo.ejectDir
    outY = ey + ody * 60
    outZ = ez + odz * 60
    return_path = [[ex, ey, ez], [ex, outY, outZ], [-260, outY, outZ], [-260, -300, outZ]]

    # Housing: a rear section, the main body and a closed front bearing collar, with the feed and eject windows.
    paint = [
        *axis_shell(geo, ri, roRear, xRear, xStep, windows),
        *axis_shell(geo, ri, roMain, xStep, xFront, windows),
        axis_tube(geo, ri, roMain + 10, 30, xFront),
    ]

    # Steel: the rear mounting flange, the hydraulic motor, its gearbox and the two hose stubs.
    mx = -165
    steel = [
        axis_rod(geo, roRear + 10, xRear - 10, xRear),
        z_part(rod_profile(40, 0, 70, 8), mx, ax, 120),
        z_part(rod_profile(46, 0, 12, 3), mx, ax, 150),
        box_at(70, 60, 28, mx, ax, 108),
    ]
    furniture = [
        segment(6, [mx - 25, ax + 30, 190], [mx - 25, ax + 30, 230]),
        segment(6, [mx + 25, ax - 30, 190], [mx + 25, ax - 30, 230]),
        *chute_parts(geo, feed_path),
        *chute_parts(geo, return_path),
    ]

    # Rotor clamps, in the rotor frame: a mid-length clamp at half the barrel length and a heavy muzzle ring.
    xMid = geo.rearX + 0.5 * (geo.muzzleX - geo.rearX)
    rotorSteel = [
        lathe(rod_profile(R + geo.barrelR(xMid) + 6, xMid - 20, xMid + 20), 64),
        lathe(rod_profile(R + geo.barrelR(geo.muzzleX - 90) + 14, geo.muzzleX - 92, geo.muzzleX - 2), 64),
    ]

    # Mount: a cradle clamp round the top of the housing, trunnion ears at the sides and the trunnion pins.
    cradle = axis_tube(geo, roRear + 12, roRear + 22, -170, -40, -math.pi / 3, math.pi / 3, 64)
    mount = [
        cradle,
        box_at(60, 70, 26, xp, ax, roRear + 16),
        box_at(60, 70, 26, xp, ax, -(roRear + 16)),
        segment(9, [xp, ax, roRear - 10], [xp, ax, zPost]),
        segment(9, [xp, ax, -(roRear - 10)], [xp, ax, -zPost]),
    ]

    # Pedestal: a base and two vertical posts down to 800 mm below the rotor axis.
    pedestal = [
        rod_y(14, floor, ax, xp, zPost),
        rod_y(14, floor, ax, xp, -zPost),
        box_at(320, 16, 2 * zPost + 60, xp, floor + 8, 0),
    ]

    return Obj(
        steel=steel,
        furniture=furniture,
        paint=paint,
        rotorSteel=rotorSteel,
        mount=mount,
        pedestal=pedestal,
        feedPath=feed_path,
        returnPath=return_path,
        layout=Obj(
            recR=R + roRear + 20,
            buttX=xRear - 10,
            boltRear=geo.rotorRear,
            pivot=[xp, ax],
            cgX=xp,
            camera=Obj(x=(geo.rotorRear + xFront) / 2, y=ax, width=xFront - geo.rotorRear + 260),
        ),
    )
