# The Slostin (1946): eight barrels round a stationary breech, each barrel with its own gas cylinder
# beside it, a perforated shroud round the rear third of the cluster, a receiver at the back with spade
# grips and a trigger, a charging handle on the right, a belt from the left and a low tripod. The barrels,
# bolts and rotor are rotary.py's; the gas cylinders, the shroud and the clamp are rotor parts.

from ..jsobj import Obj
from ..lathe import lathe
from ..mat4 import translation
from ..meshops import box_at, grip_at, merge, rod_x, rod_y
from ..rotary_kit import axis_rod, axis_shell, chute_frame, chute_path, path_length, path_point, segment, station_matrix, tube_x
from ..shapes import rod_profile, tube_profile


def build(gun, geo):
    # ---- stationary housing round the rotor's rear, with the feed and ejection windows ----
    ri = geo.rollerR + 3
    ro = ri + 5
    x0 = geo.rotorRear - 8
    x1 = geo.rearX + geo.plateT + 8
    fx, fy, fz = geo.feedPoint

    # The belt: from the left (out at z = -240), along to the feeder's window, then up into it.
    feed_path = [[fx, -150, -240], [fx, -150, fz], [fx, fy, fz]]
    belt_len = path_length(feed_path)

    steel = [
        *axis_shell(geo, ri, ro, x0, x1, [Obj(theta=geo.ang.feed, half=0.5), Obj(theta=geo.ang.eject, half=0.45)]),
        # The charging handle on the right side of the receiver: a rod with a knob at its rear end.
        rod_x(3.5, -185, -120, geo.axisY, 66, 16),
        box_at(16, 16, 16, -190, geo.axisY, 66),
    ]

    # ---- rotor parts: a gas cylinder beside each barrel, the perforated shroud, a clamp near the muzzle ----
    # Built for the top station (barrel on the x axis, +y outward), then placed on every station.
    gas = merge(
        tube_x(2.6, 3.6, 26, 150, 17, 0, 16),          # the cylinder
        tube_x(0, 4.5, 146, 150, 17, 0, 16),           # its rear cap
        tube_x(0, 1.2, 4, 26, 17, 0, 12),              # the piston rod, running back toward the rotor
        box_at(8, 9, 8, 26, 14, 0),                    # the gas block joining the cylinder to the barrel
    )
    rotorSteel = []
    for k in range(geo.K):
        rotorSteel.append((gas, station_matrix(geo, k)))
    # The muzzle clamp: a solid disc round the cluster just behind the muzzle.
    rotorSteel.append(lathe(rod_profile(geo.R + geo.barrelR(562) + 3, 555, 570), 64))

    # The shroud over the rear third of the barrels, inside which the cylinders sit; bands stand out of it.
    Ri = geo.R + 22
    Ro = Ri + 4
    rotorPaint = [lathe(tube_profile(Ri, Ro, 24, 204), 64)]
    for x in (30, 70, 110, 150, 190):
        rotorPaint.append(lathe(tube_profile(Ri - 1, Ro + 2, x, x + 5), 64))

    # ---- the receiver at the back: a rear cap, spade grips and a trigger between them ----
    paint = [
        axis_rod(geo, 56, -190, x0 + 2),                # the rear receiver
        box_at(70, 60, 60, fx, -180, -265),             # the ammunition box on the left, hanging off the belt's far end
    ]
    furniture = [
        box_at(26, 12, 96, -190, -58, 0),               # the spade grips' top bar
        (grip_at(-185, -62, 48, 22, 0.2, 14), translation(0, 0, 40)),
        (grip_at(-185, -62, 48, 22, 0.2, 14), translation(0, 0, -40)),
        grip_at(-172, -66, 24, 8, 0.3, 6),              # the trigger
        *chute_frame(geo, feed_path),
        *chute_path(3, 2 * geo.rimR + 6, feed_path),
    ]
    # The belt's link boxes along the feed, above the carrier.
    s = 20
    while s < belt_len:
        p = path_point(feed_path, s)
        furniture.append(box_at(10, 6, 9, p[0], p[1] + 12, p[2]))
        s += 40

    # ---- a low infantry tripod: a head under the housing's cradle, three legs to the ground ----
    pivot = [-40, -110]
    head = [-40, -140, 0]
    floor = geo.axisY - 450
    feet = [[-200, floor, -190], [-200, floor, 190], [140, floor, 0]]
    pedestal = [
        box_at(36, 14, 36, head[0], head[1] + 2, head[2]),          # the head
        rod_y(7, -132, -112, -40, 0),                                # the pintle the cradle turns on
        *[segment(7, head, g) for g in feet],                        # the legs
        *[box_at(60, 12, 60, g[0], floor + 6, g[2]) for g in feet],  # the foot pads
    ]
    mount = [box_at(60, 22, 44, pivot[0], -102, 0)]                  # the cradle under the housing

    return Obj(
        steel=steel,
        paint=paint,
        furniture=furniture,
        rotorSteel=rotorSteel,
        rotorPaint=rotorPaint,
        mount=mount,
        pedestal=pedestal,
        feedPath=feed_path,
        returnPath=None,
        layout=Obj(
            recR=ro + 22, buttX=-206, boltRear=x0, pivot=pivot, cgX=-40,
            camera=Obj(x=-60, y=-50, width=440),
        ),
    )
