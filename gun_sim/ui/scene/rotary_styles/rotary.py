# The plain rotary style: a round housing round the rotor with windows at the feeder and the ejection port,
# a carrier channel feeding the rounds in from below on the left, and a simple pedestal. Barrels, bolts and
# the rotor are rotary.py's.

from ..jsobj import Obj
from ..meshops import box_at, rod_y
from ..rotary_kit import axis_rod, axis_shell, chute_frame


def build(gun, geo):
    ri = geo.rollerR + 3
    ro = ri + 4
    x0 = geo.rotorRear - 8
    x1 = geo.rearX + geo.plateT + 8
    steel = [
        *axis_shell(geo, ri, ro, x0, x1, [Obj(theta=geo.ang.feed, half=0.5), Obj(theta=geo.ang.eject, half=0.45)]),
        axis_rod(geo, ro, x0 - 8, x0),
    ]
    # The feed: out of the feeder window along its radius, then off to the left.
    fx, fy, fz = geo.feedPoint
    dy, dz = geo.feedDir
    mid = [fx, fy + dy * 90, fz + dz * 90]
    feed_path = [[fx, mid[1] - 20, mid[2] - 260], [fx, mid[1], mid[2]], [fx, fy, fz]]
    pivot = [x0 + 0.4 * (x1 - x0), geo.axisY - ro - 30]
    floor = geo.axisY - 700
    return Obj(
        steel=steel,
        paint=[],
        furniture=chute_frame(geo, feed_path),
        feedPath=feed_path,
        mount=[box_at(0.5 * (x1 - x0), 24, 2 * ro + 40, pivot[0], pivot[1], 0)],
        pedestal=[rod_y(18, floor + 8, pivot[1], pivot[0]), box_at(240, 8, 240, pivot[0], floor + 4, 0)],
        layout=Obj(recR=ro + 20, buttX=x0 - 16, boltRear=x0, pivot=pivot, cgX=pivot[0],
                   camera=Obj(x=(x0 + geo.d.length) / 2, y=geo.axisY, width=max(8 * ro, x1 - x0 + 200))),
    )
