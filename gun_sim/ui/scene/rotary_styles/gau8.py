# The GAU-8/A Avenger: seven 2.3 m barrels in a cluster, clamped at the muzzle and middle, in a round housing
# with two hydraulic motors on its lower sides, a cradle clamp fore and aft, and behind it the big ammunition
# drum (860 mm across, 1.8 m long) on the rotor's axis. The rounds come up a linkless conveyor from the
# drum's lower front; the cases go back to the drum along a return chute. Barrels, bolts and the rotor are
# rotary.py's; the drum, housing and conveyor are dressed here.

import math

from ..jsobj import Obj
from ..lathe import lathe
from ..meshops import box_at, pin_z, rod_x, rod_y
from ..rotary_kit import (axis_rod, axis_shell, axis_tube, chute_frame, chute_path, path_length, path_point)
from ..shapes import rod_profile


def build(gun, geo):
    axisY = geo.axisY

    # ---- housing: a round receiver round the rotor, clear of the rollers, with the feed and eject windows ----
    hri = geo.rollerR + 9
    hro = hri + 40
    hx0 = geo.rotorRear - 8
    hx1 = geo.rearX + geo.plateT + 8
    steel = [
        *axis_shell(geo, hri, hro, hx0, hx1, [Obj(theta=geo.ang.feed, half=0.5), Obj(theta=geo.ang.eject, half=0.45)]),
    ]

    # ---- hydraulic drive motors on the housing's sides, lower: right (+z) at 240 deg, left (-z) at 150 deg ----
    rho = hro + 50
    motorR = 60

    def on_ring(deg):
        t = (deg * math.pi) / 180
        return [axisY + rho * math.cos(t), -rho * math.sin(t)]

    paint = []
    for deg in (240, 150):
        my, mz = on_ring(deg)
        paint.append(rod_x(motorR, -400, -130, my, mz, 32))                 # the motor: a cylinder along x
        steel.append(box_at(100, 130, 130, -80, my, mz))                    # its gear box at the front
        steel.append(box_at(60, 2 * motorR * 0.8, 2 * motorR * 0.8, -395, my, mz))   # a flange at the rear

    # ---- the ammunition drum behind the gun: a shell on the rotor's axis, end walls, ribs, a hatch ----
    drumR = 430
    drumX0 = geo.rotorRear - 1800
    drumX1 = geo.rotorRear
    paint.extend((
        axis_tube(geo, drumR - 4, drumR, drumX0, drumX1, 0, 2 * math.pi, 64),   # the shell, a few mm thick
        axis_rod(geo, drumR - 2, drumX0, drumX0 + 8, 64),                        # rear end cap
        axis_tube(geo, hro, drumR, drumX1 - 6, drumX1, 0, 2 * math.pi, 64),     # front wall, round the housing
    ))
    for x in (-2100, -1700, -1300, -900, -600):
        paint.append(axis_tube(geo, drumR - 2, drumR + 7, x, x + 30, 0, 2 * math.pi, 64))   # raised rings
    paint.append(box_at(320, 80, 260, -1150, axisY + drumR - 20, 0))           # the hatch box on top

    # ---- the conveyor: the rounds come up from the drum's lower front, under the housing, and into the feeder ----
    fx, fy, fz = geo.feedPoint
    lowY = axisY - 535
    feed_path = [
        [-600, axisY - drumR, fz],    # on the drum's lower surface, in front of the drum
        [-600, lowY, fz],             # down and clear of the drum
        [fx, lowY, fz],               # forward under the housing
        [fx, fy, fz],                 # up through the feeder window: the end is geo.feedPoint
    ]

    # ---- the return: the cases come out of the ejection port, out and back to the drum's surface ----
    ex, ey, ez = geo.ejectPoint
    zDrum = -math.sqrt(drumR * drumR - (ey - axisY) ** 2)
    return_path = [
        [ex, ey, ez],                 # the ejection port: geo.ejectPoint
        [ex, ey, -460],               # out along -z, past the housing, clear of the drum
        [-600, ey, -460],             # back along -x
        [-600, ey, zDrum],            # onto the drum's surface
    ]

    # Chute walls and end plates for both conveyor legs, and the carriers along the feed.
    furniture = [
        *chute_frame(geo, feed_path), *chute_path(16, 40, feed_path),
        *chute_frame(geo, return_path), *chute_path(16, 40, return_path),
    ]
    L = path_length(feed_path)
    s = geo.linkPitch / 2
    while s < L:
        x, y, z = path_point(feed_path, s)
        steel.append(box_at(40, 40, 40, x, y, z))
        s += geo.linkPitch

    # ---- mount: a front and a rear cradle ring round the housing, the front on trunnions ----
    xF = -5
    pivotY = axisY - (hro + 28) - 30
    mount = [
        axis_tube(geo, hro - 2, hro + 28, -30, 20, 0, 2 * math.pi, 64),        # front cradle
        axis_tube(geo, hro - 2, hro + 28, -440, -412, 0, 2 * math.pi, 64),     # rear cradle
        pin_z(14, 260, xF, pivotY),                                             # the trunnion pin
    ]
    lugTop = -170
    for s in (1, -1):
        mount.append(box_at(40, lugTop - pivotY, 40, xF, (pivotY + lugTop) / 2, s * 225))   # lugs from the cradle to the pin

    # ---- test stand: two posts on a base 1.2 m below the rotor axis, with two rails under the gun ----
    floor = axisY - 1200
    pedestal = [
        box_at(900, 40, 700, -160, floor + 20, 0),
        rod_y(22, floor + 40, pivotY, xF, -260),
        rod_y(22, floor + 40, pivotY, xF, 260),
        rod_x(18, -440, 120, -430, -260),
        rod_x(18, -440, 120, -430, 260),
    ]

    # ---- rotor parts: solid clamps round the barrels at the middle, the rear and the muzzle ----
    def clamp_at(x0, x1, Ro):
        return lathe(rod_profile(Ro, x0, x1), 64)

    rotorSteel = [
        clamp_at(120, 175, geo.R + geo.barrelR(150) + 14),
        clamp_at(880, 950, geo.R + geo.barrelR(915) + 14),
        clamp_at(2170, 2280, geo.R + geo.barrelR(2230) + 45),                  # the big muzzle clamp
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
            recR=drumR + 15,
            buttX=drumX0,
            boltRear=hx0,
            pivot=[xF, pivotY],
            cgX=-700,
            camera=Obj(x=-250, y=-250, width=1150),
        ),
    )
