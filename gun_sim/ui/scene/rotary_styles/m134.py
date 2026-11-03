# The M134 Minigun: six slim barrels on a rotor, two rotor clamps round the barrels, a stepped housing with
# feed and ejection windows, an electric motor lying along the right side, a delinking feeder under the
# housing with a flexible belt chute from the left, spade grips at the back, a ring sight on top, and a
# door-gun pintle mount. Barrels, bolts, rotor frame and animation are rotary.py's.

from ..jsobj import Obj
from ..lathe import lathe
from ..mat4 import translation
from ..meshops import box_at, pin_z, rod_x, rod_y
from ..rotary_kit import TAU, axis_rod, axis_shell, axis_tube, chute_frame, chute_path, path_length, path_point, tube_x
from ..shapes import rod_profile, torus_profile


def build(gun, geo):
    xRear = geo.rotorRear - 8        # rear face of the housing (about -145)
    xWin = 5                         # the windowed rear section ends just ahead of the bolts' run
    xFront = 110                     # the front section, where the barrels exit, ends here
    xBearing = 118                   # the front bearing ring

    # ---- housing: a larger rear section (round the bolts, with the feed and ejection windows) and a smaller
    # front section where the barrels run out. The front inside radius clears R + barrelR(x) (about 41 mm at x = 5). ----
    rearRi = geo.rollerR + 3
    rearRo = rearRi + 8
    frontRi = 43
    frontRo = 49
    steel = [
        *axis_shell(geo, rearRi, rearRo, xRear, xWin, [Obj(theta=geo.ang.feed, half=0.5), Obj(theta=geo.ang.eject, half=0.45)]),
        axis_tube(geo, frontRi, frontRo, xWin, xFront, 0, TAU, 64),
        axis_rod(geo, 60, xRear - 8, xRear),                  # rear cap
    ]
    bright = [
        axis_tube(geo, 42.5, 53, xFront, xBearing, 0, TAU, 64),   # front bearing ring
    ]

    # ---- rotor clamps (in the rotor frame): solid discs round the cluster at 85 % and 45 % of the way to the muzzle ----
    def clamp_r(x):
        return geo.R + geo.barrelR(x) + 4

    xF = 0.85 * geo.muzzleX
    xM = 0.45 * geo.muzzleX
    rotorSteel = [
        lathe(rod_profile(clamp_r(xF), xF - 13, xF + 13), 64),
        lathe(rod_profile(clamp_r(xM), xM - 13, xM + 13), 64),
    ]

    # ---- electric motor: a fat rod lying parallel to the bore on the right (+z), with a gear cover at its front
    # end and a small gear box joining it to the housing ----
    mz = 96
    my = geo.axisY
    paint = [
        tube_x(0, 38, -140, 60, my, mz, 48),                  # motor body
        tube_x(0, 52, 36, 62, my, mz, 48),                    # gear cover (larger, short, at the front)
        box_at(24, 18, 22, -152, my, mz),                     # terminal box at the rear end
        box_at(50, 56, 50, -35, my, 65),                      # gear box joining motor and housing
    ]

    # ---- feed: a delinking feeder box under the feed window, and a flexible belt chute from the left ----
    fx, fy, fz = geo.feedPoint
    dy, dz = geo.feedDir
    mid = [fx, fy + dy * 70, fz + dz * 70]
    feed_path = [
        [fx, -190, -330],        # outside, on the left and low
        [fx, -190, mid[2]],      # along z, under the housing
        [fx, mid[1], mid[2]],    # up along y
        [fx, fy, fz],            # the last leg radially into the feed window (ends at geo.feedPoint)
    ]
    feed_len = path_length(feed_path)
    links = []
    s = 0
    while s <= feed_len:
        x, y, z = path_point(feed_path, s)
        links.append(box_at(8, 8, 8, x, y, z))                # belt links in the chute
        s += 3 * geo.linkPitch
    furniture = [
        box_at(70, 50, 60, -82, -100, 14),                    # delinking feeder box
        box_at(4, 22, 4, 100, 26, 0),                         # ring sight post on the housing front
        *chute_path(18, 22, feed_path),
        *chute_frame(geo, feed_path),
        # spade grips at the back: a bridge from the rear cap with a trigger pad under it
        box_at(38, 8, 8, -171, -40, 0),
        box_at(12, 22, 10, -174, -54, 0),
    ]
    steel.extend(links)
    for s in (1, -1):
        # the arm from the rear cap out to each side, then a vertical grip
        steel.append(rod_x(9, -190, -150, -30, s * 66, 24))
        steel.append(rod_y(11, -75, -5, -190, s * 66, 24))
    bright.append(torus_ring())

    # ---- door-gun pintle: a cradle with two cheeks under the housing (the feed passes between them), a pin
    # through them, and a post down to a round base plate about 600 mm below the rotor axis ----
    pivotX = -40
    pivotY = -125
    mount = []
    for s in (1, -1):
        mount.append(box_at(140, 76, 10, pivotX, -88, s * 50))
    mount.append(pin_z(8, 60, pivotX, pivotY))
    pedestal = [
        rod_y(14, -630, pivotY, pivotX, 0, 32),               # pintle post
        rod_y(110, -642, -630, pivotX, 0, 48),                # round base plate
    ]

    return Obj(
        steel=steel,
        paint=paint,
        furniture=furniture,
        bright=bright,
        rotorSteel=rotorSteel,
        mount=mount,
        pedestal=pedestal,
        feedPath=feed_path,
        returnPath=None,
        layout=Obj(
            recR=140,                                          # the motor is the widest part, out to z = 138
            buttX=-201,                                        # the back of the spade grips
            boltRear=xRear,
            pivot=[pivotX, pivotY],
            cgX=pivotX,
            camera=Obj(x=-70, y=geo.axisY, width=360),
        ),
    )


# The ring sight: a thin ring in a plane across the bore, on the housing front (its centre is above the bore).
def torus_ring():
    return (lathe(torus_profile(12, 1.6, 24), 32), translation(100, 36, 0))
