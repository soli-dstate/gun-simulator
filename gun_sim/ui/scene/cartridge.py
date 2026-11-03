"""Procedural cartridge: profiles for the case, primer and projectile, built from the gun config.

Everything here is in millimetres, with x measured along the axis from the case head.

A combustible case is split at its stub: the metal stub base, and the felt body that burns with the charge. An
APFSDS round is a long rod with fins at its tail and a three-petal sabot round it; the projectile's origin is the
sabot's rear face (where the gas pushes), so the fins reach back behind it into the propellant.
"""

from __future__ import annotations

import math

import numpy as np

from .jsobj import Obj, clamp, nz
from .lathe import Mesh, empty_mesh, lathe, profile_volume, radius_at, radius_volume
from .mat4 import rotation_x
from .shapes import prism

MM = 1e3
DEG = math.pi / 180
# projectiles.CORE_MATERIALS, in index order.
CORE_NAMES = ["lead", "steel", "copper", "tungsten", "hardened_steel", "tungsten_carbide", "titanium",
              "depleted_uranium", "aluminium", "brass", "sintered_copper"]
EXPLOSIVES = {"tnt", "comp_b", "comp_a4", "petn", "octol", "lx14", "pe4", "a_ix_1", "a_ix_2", "tetryl",
              "amatol", "explosive_d"}
SHELL_BORE = 15      # mm: from this bore up a fuze body and a base fuze are drawn (projectiles.SHELL_BORE)
BOOM_RADIUS = 0.17   # a finned round's tail boom, in bores (projectiles.BOOM_RADIUS)
FINS = 6
PETALS = 3
PETAL_GAP = 0.04     # rad between the sabot's petals


def _or_one(v):
    """JS `v || 1`: a zero or a NaN becomes 1 (Python's `or` would keep a NaN)."""
    return 1 if (not v or v != v) else v


def js_hypot(*xs):
    """JS Math.hypot, computed the way V8 does it: each argument scaled by the largest, then Kahan-summed. CPython's
    math.hypot rounds differently in about a third of cases, and the difference reaches the profile points."""
    absv = []
    nan = False
    mx = 0.0
    for x in xs:
        if x != x:
            nan = True
            absv.append(0.0)
        else:
            a = abs(x)
            absv.append(a)
            if a > mx:
                mx = a
    if mx == math.inf:
        return math.inf
    if nan:
        return math.nan
    if mx == 0:
        return 0.0
    s = 0.0
    comp = 0.0
    for a in absv:
        n = a / mx
        summand = n * n - comp
        prelim = s + summand
        comp = (prelim - s) - summand
        s = prelim
    return math.sqrt(s) * mx


def js_div(a, b):
    """JS a / b: a zero divisor gives an infinity or a NaN, where Python would raise."""
    if b == 0:
        if a != a or a == 0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def case_profile(c, bore):
    """Bottleneck case. Returns {parts, cavity, dims, warnings}; cavity is the inner wall as [r, x] sorted by x."""
    warnings = []
    R = bore / 2 + 0.01                                  # neck bore: projectile radius + 10 µm so the surfaces don't z-fight
    L = c.length
    rimR = c.rim_diameter / 2
    rimT = clamp(c.rim_thickness, 0.05, L / 4)
    baseR = max(c.base_diameter / 2, R + 0.2)
    shR = c.shoulder_diameter / 2
    if shR > baseR:
        warnings.append("shoulder is wider than the base; clamped")
        shR = baseR
    nw = max(c.neck_wall, 0.05)
    bw = max(c.body_wall, 0.05)
    neckR = R + nw
    if shR < neckR:
        warnings.append("shoulder is narrower than the neck; clamped")
        shR = neckR
    head = clamp(c.head_thickness, rimT, L / 2)
    pr = clamp(c.primer_diameter / 2, 0.3, baseR - 1)
    pd = clamp(c.primer_depth, 0.2, head - 0.3)
    flashR = min(0.13 * bore, pr / 2)
    chamfer = min(0.4, rimT * 0.3, rimR * 0.1)

    parts = [
        [[flashR, pd], [pr, pd]],                       # primer pocket floor
        [[pr, pd], [pr, 0]],                            # pocket wall
        [[pr, 0], [rimR - chamfer, 0]],                 # head face
        [[rimR - chamfer, 0], [rimR, chamfer]],         # edge chamfer
        [[rimR, chamfer], [rimR, rimT]],                # rim
    ]
    bodyStart = rimT
    grooveR = c.groove_diameter / 2
    if grooveR < min(rimR, baseR) - 0.05:
        gw = max(c.groove_width, 0.1)
        bodyStart = rimT + gw + (baseR - grooveR)       # 45° ramp back up to the body
        parts.extend((
            [[rimR, rimT], [grooveR, rimT]],
            [[grooveR, rimT], [grooveR, rimT + gw]],
            [[grooveR, rimT + gw], [baseR, bodyStart]],
        ))
    elif abs(rimR - baseR) > 1e-3:
        parts.append([[rimR, rimT], [baseR, rimT]])     # rimmed: a step from rim to body

    # Shoulder: a cone from shoulder_position, angle measured from the axis-normal plane.
    angle = clamp(c.shoulder_angle, 5, 85) * DEG
    shoulderLen = (shR - neckR) / math.tan(angle)
    xs = c.shoulder_position
    if xs + shoulderLen > L - 0.5:
        warnings.append("neck is shorter than 0.5 mm; shoulder moved back")
        xs = L - 0.5 - shoulderLen
    if xs < max(bodyStart, head) + 1:
        warnings.append("shoulder is too close to the head")
        xs = max(bodyStart, head) + 1
    xn = xs + shoulderLen

    # Inside: the wall thickens towards the head, then a fillet into the solid web.
    innerShR = shR - bw
    innerBaseR = max(baseR - 1.8 * bw, flashR + 1)
    xsIn = xs + bw * 0.6
    xnIn = min(xn + nw * 0.6, L - 0.2)
    fillet = min(1.2, (innerBaseR - flashR) / 2, (xsIn - head) / 3)
    filletPts = []
    for k in range(9):                                  # k = 0..8
        phi = (-k / 8) * (math.pi / 2)
        filletPts.append([innerBaseR - fillet + fillet * math.cos(phi), head + fillet + fillet * math.sin(phi)])

    parts.extend((
        [[baseR, bodyStart], [shR, xs]],                # body taper
        [[shR, xs], [neckR, xn]],                       # shoulder
        [[neckR, xn], [neckR, L]],                      # neck
        [[neckR, L], [R, L]],                           # mouth
        [[R, L], [R, xnIn]],                            # neck bore
        [[R, xnIn], [innerShR, xsIn]],                  # inside of the shoulder
        [[innerShR, xsIn], [innerBaseR, head + fillet]],# inside of the body
        filletPts,
        [[innerBaseR - fillet, head], [flashR, head]],  # top of the web
        [[flashR, head], [flashR, pd]],                 # flash hole
    ))

    cavity = [[innerBaseR - fillet, head], *filletPts[::-1][1:], [innerShR, xsIn], [R, xnIn], [R, L]]
    cavity.sort(key=lambda pt: pt[1])
    dims = Obj(rimR=rimR, rimT=rimT, baseR=baseR, bodyStart=bodyStart, shR=shR, xs=xs, xn=xn, neckR=neckR,
               length=L, head=head, innerR=innerShR)
    return Obj(parts=parts, cavity=cavity, pocket=Obj(r=pr, depth=pd), dims=dims, warnings=warnings)


def primer_profile(pocket):
    """Primer cup sitting in the pocket, slightly below the head face."""
    pr = pocket.r - 0.01
    x0 = 0.08
    top = pocket.depth - 0.02
    ch = min(0.15, pr * 0.1)
    return [
        [[0, x0], [pr - ch, x0]],
        [[pr - ch, x0], [pr, x0 + ch]],
        [[pr, x0 + ch], [pr, top]],
        [[pr, top], [0, top]],
    ]


# Points of the nose from (R, x0) to (rm, x0 + ogive). ratio = ogive radius / tangent-ogive radius:
# 1 is a tangent ogive (it meets the body smoothly); above 1 it is a secant ogive, a flatter arc
# that meets the body at an angle.
def _nose_points(R, rm, x0, ogive, ratio, n=32):
    dR = R - rm
    c = js_hypot(ogive, dR)
    rhoT = js_div(c * c, 2 * dR)                           # tangent ogive: circle centred at (R - rhoT, x0)
    pts = []
    if ratio <= 1.0001:
        for k in range(n + 1):
            x = x0 + ogive * (1 - (1 - k / n) ** 1.5)   # denser near the tip
            pts.append([R - rhoT + math.sqrt(max(rhoT * rhoT - (x - x0) * (x - x0), 0)), x])
        pts[n][0] = rm
        return pts
    # Secant: a circle of radius rho through both ends, its centre on the axis side of the chord.
    rho = rhoT * ratio
    h = math.sqrt(max(rho * rho - (c * c) / 4, 0))
    cr = (R + rm) / 2 - (h * ogive) / c
    cx = x0 + ogive / 2 - (h * dR) / c
    a0 = math.atan2(x0 - cx, R - cr)
    a1 = math.atan2(x0 + ogive - cx, rm - cr)
    for k in range(n + 1):
        a = a0 + (a1 - a0) * (1 - (1 - k / n) ** 1.5)
        pts.append([cr + rho * math.cos(a), cx + rho * math.sin(a)])
    pts[0] = [R, x0]
    pts[n] = [rm, x0 + ogive]
    return pts


def _clip_parts(parts, x_max):
    """Points of a profile's parts with x <= x_max (the last segment is cut where it crosses)."""
    out = []
    for part in parts:
        kept = []
        for i in range(len(part)):
            r, x = part[i]
            if x <= x_max:
                kept.append([r, x])
                continue
            if i > 0 and part[i - 1][1] < x_max:
                r0, x0 = part[i - 1]
                kept.append([r0 + ((r - r0) * (x_max - x0)) / (x - x0), x_max])
            break
        if len(kept) >= 2:
            out.append(kept)
        if len(kept) < len(part):
            break
    return out


def _tail_parts(parts, x_min):
    """Points of a profile's parts with x >= x_min (the first segment is cut where it crosses)."""
    out = []
    for part in parts:
        kept = []
        for i in range(len(part)):
            r, x = part[i]
            if x >= x_min:
                if not kept and i > 0:
                    r0, x0 = part[i - 1]
                    kept.append([r0 + ((r - r0) * (x_min - x0)) / (x - x0), x_min])
                kept.append([r, x])
        if len(kept) >= 2:
            out.append(kept)
    return out


def _split_parts(parts, xc):
    """A closed profile cut across at x = xc into the solid below it and the solid above it, each
    closed by a flat face across the wall there (r from the outside of the cut to its inside)."""
    below, above, cuts = [], [], []
    for part in parts:
        run = [part[0]]
        side = part[0][1] <= xc
        for i in range(1, len(part)):
            r0, x0 = part[i - 1]
            r1, x1 = part[i]
            now = x1 <= xc
            if now != side:
                p = [r0 + ((r1 - r0) * (xc - x0)) / (x1 - x0), xc]
                run.append(p)
                cuts.append(p[0])
                (below if side else above).append(run)
                run = [p]
                side = now
            run.append(part[i])
        if len(run) >= 2:
            (below if side else above).append(run)
    # The first crossing is the outside going up, the last the inside coming down.
    rOut = max(cuts) if cuts else -math.inf             # Math.max() of nothing is -Infinity
    rIn = min(cuts) if cuts else math.inf               # Math.min() of nothing is Infinity
    below.append([[rOut, xc], [rIn, xc]])
    above.append([[rIn, xc], [rOut, xc]])
    return Obj(below=below, above=above)


def _inset_polyline(pts, d):
    """Polyline [r, x] pushed inward (towards the axis) by d, mitred at the corners."""
    normals = []
    for i in range(len(pts) - 1):
        dr = pts[i + 1][0] - pts[i][0]
        dx = pts[i + 1][1] - pts[i][1]
        ln = _or_one(js_hypot(dr, dx))
        normals.append([dx / ln, -dr / ln])             # outward [n_r, n_x]
    out = []
    for i, (r, x) in enumerate(pts):
        a = normals[max(0, i - 1)]
        b = normals[min(len(normals) - 1, i)]
        mr = a[0] + b[0]
        mx = a[1] + b[1]
        ln = _or_one(js_hypot(mr, mx))
        mr /= ln
        mx /= ln
        k = d / max(mr * a[0] + mx * a[1], 0.35)
        out.append([max(r - mr * k, 0), x - mx * k])
    mono = []                                           # keep x increasing where a concave corner folds back
    for pt in out:
        if not mono or pt[1] > mono[-1][1] + 1e-6:
            mono.append(pt)
    return mono


def projectile_profile(p, bore, gun_bore=None, core_name=None):
    """Projectile with its variants. Base at x = 0.
      outer shape: boat tail, bearing surface (optional cannelure), tangent or secant ogive, meplat,
                   optional hollow point
      jacketed:    `parts` is the whole envelope in the jacket's metal (or just its part up to the
                   jacket mouth for a soft point) and `core` a smaller solid inside it, so a cutaway
                   shows a jacket ring around the core. The core is inset by the jacket thickness.
    Returns {parts, core (or null), outline, body, warnings}.
    """
    # JS defaults: gunBore = bore, coreName = "lead" (an undefined argument takes the default).
    if gun_bore is None:
        gun_bore = bore
    if core_name is None:
        core_name = "lead"
    warnings = []
    R = bore / 2
    length = max(p.length, 1)
    bt = clamp(p.boat_tail_length, 0, length * 0.4)
    baseR = max(R - bt * math.tan(clamp(p.boat_tail_angle, 0, 30) * DEG), 0.3 * R)
    if bt > 0 and baseR == 0.3 * R:
        warnings.append("boat tail is very steep; base clamped")
    ogive = clamp(p.ogive_length, 0, length - bt)
    if ogive < p.ogive_length:
        warnings.append("ogive + boat tail are longer than the projectile")
    rm = clamp(p.meplat_diameter / 2, 0, R * 0.95)
    x0 = length - ogive                              # ogive starts here

    # Construction and hollow point (all 0 = absent).
    t = clamp(p.jacket_thickness, 0.05, R * 0.5) if p.jacket_thickness > 0 else 0
    hpR = clamp((p.hollow_point_diameter or 0) / 2, 0, R * 0.9)
    hd = clamp(p.hollow_point_depth or 0, 0, length * 0.7) if hpR > 0 else 0
    if hd <= 0:
        hpR = 0
    # Soft point: the jacket stops `soft` short of the tip; it has to stop short of the cavity bottom too.
    soft = clamp(p.exposed_core_length or 0, 0, length - max(t, bt) - 0.3) if t > 0 else 0
    if soft > 0 and hd > 0:
        soft = min(max(soft, hd + 0.05), length - max(t, bt) - 0.3)
        hd = min(hd, soft - 0.05)
        if hd <= 0:
            hpR = 0
    if hpR > 0:
        need = hpR + ((2 * t + 0.05) if t > 0 else max(0.1, 0.1 * R))   # meplat has to leave a rim around the cavity
        if rm < need:
            rm = min(need, R * 0.95)
            warnings.append("meplat widened to fit the hollow point")
        if t > 0:
            hpR = max(min(hpR, rm - 2 * t - 0.05), 0)
        if hpR < 0.05:
            hpR = hd = 0
    xb = length - hd                                 # bottom of the cavity

    # Outside, from the base edge to the tip, as parts with hard edges between them.
    outer = []
    if bt > 0:
        outer.append([[baseR, 0], [R, bt]])
    cd = clamp(p.cannelure_depth or 0, 0, R * 0.3)
    cw = p.cannelure_width or 0
    xc = clamp(p.cannelure_position or 0, 0, length)
    if cd > 0 and cw > 0:
        # Crimp groove: flat bottom, 45° flanks. It has to sit on the bearing surface.
        lo = bt + cw / 2 + 0.05
        hi = x0 - cw / 2 - 0.05
        if hi < lo:
            warnings.append("no room for the cannelure on the bearing surface")
        else:
            if xc < lo or xc > hi:
                warnings.append("cannelure moved onto the bearing surface")
            xc = clamp(xc, lo, hi)
            f = min(cd, cw / 4)
            a = xc - cw / 2
            b = xc + cw / 2
            outer.extend((
                [[R, bt], [R, a]], [[R, a], [R - cd, a + f]], [[R - cd, a + f], [R - cd, b - f]],
                [[R - cd, b - f], [R, b]], [[R, b], [R, x0]],
            ))
    if len(outer) == (1 if bt > 0 else 0):
        outer.append([[R, bt], [R, x0]])
    outer.append(_nose_points(R, rm, x0, ogive, p.ogive_radius_ratio or 1) if ogive > 0.01
                 else [[R, x0], [rm, length]])

    # Front end: flat meplat, or an annulus round a cavity (walls at radius r, bottom at depth x).
    def front(r, x):
        if hpR > 0:
            return [[[rm, length], [r, length]], [[r, length], [r, x]], [[r, x], [0, x]]]
        return [[[rm, length], [0, length]]] if rm > 0 else []

    baseDisc = [[0, 0], [baseR, 0]]
    body = [baseDisc, *outer, *front(hpR, xb)]
    flat_parts = [baseDisc, *outer, *([[[rm, length], [0, length]]] if rm > 0 else [])]
    flat = [pt for part in flat_parts for pt in part]
    outline = [pt for i, pt in enumerate(flat) if i == 0 or pt[1] >= flat[i - 1][1]]
    ctx = Obj(p=p, R=R, len=length, t=t, ogive=ogive, baseDisc=baseDisc, outer=outer, flat=flat, outline=outline,
              bore=gun_bore, coreName=core_name)
    if t == 0:
        return _with_fills(Obj(parts=body, core=None, outline=outline, body=body, warnings=warnings), ctx)

    # Jacketed. The envelope is the outside of the projectile; the core sits inside it.
    eps = 0.01                                       # keeps the core's surfaces off the envelope's
    xf = length - soft                               # jacket mouth
    if soft > 0:
        cut = _clip_parts(outer, xf - eps)
        last = cut[-1]
        end = last[-1]
        shell = [baseDisc, *cut, [end, [0, end[1]]]]
    else:
        shell = [baseDisc, *outer, *front(hpR + eps, xb)]

    # Inner surface of the jacket, from the base plate forward.
    outer_flat = [pt for part in outer for pt in part]
    outer_pts = [pt for i, pt in enumerate(outer_flat)
                 if i == 0 or pt[0] != outer_flat[i - 1][0] or pt[1] != outer_flat[i - 1][1]]
    ring = _inset_polyline([[baseR, 0], *outer_pts], t + eps)

    def rAt(x):
        return radius_at(ring, x)

    xBase = t + eps
    inner = [[rAt(xBase), xBase], *[pt for pt in ring if pt[1] > xBase]]
    core = [[[0, xBase], [rAt(xBase), xBase]]]

    def upTo(x):
        pts = [pt for pt in inner if pt[1] < x]
        return [*pts, [rAt(x), x]]

    if soft > 0:
        # Bare core from the jacket mouth: step out to the outside, follow it to the tip.
        rOut = _tail_parts(outer, xf)[0][0][0]
        core.extend((upTo(xf), [[rAt(xf), xf], [rOut, xf]], *_tail_parts(outer, xf), *front(hpR, xb + eps)))
    elif hpR > 0:
        xe = length - eps * 2
        core.extend((upTo(xe), [[rAt(xe), xe], [hpR, xe]], [[hpR, xe], [hpR, xb + eps]], [[hpR, xb + eps], [0, xb + eps]]))
    else:
        xe = length - t - eps                        # jacket closes over the nose
        core.extend((upTo(xe), [[rAt(xe), xe], [0, xe]]))
    return _with_fills(Obj(parts=shell, core=core, outline=outline, body=body, warnings=warnings),
                       Obj(ctx, ring=ring, rAt=rAt, xBase=xBase))


# ---------- fills: the parts inside the projectile (projectiles.layout, drawn) ----------

def _line_at(line, x, dflt):
    return line[0] + line[1] * x if line is not None else dflt


def _fill_layout(c):
    """The pieces inside the projectile, as projectiles.layout lays them out (mm): see there."""
    p, L, t, R = c.p, c.len, c.t, c.R
    d = 2 * R
    big = c.bore >= SHELL_BORE
    pieces, explicit, regions = [], [], []
    xLo = t
    top = L - t if t > 0 else L
    if t > 0 and (p.exposed_core_length or 0) > 0:
        top = L
    if (p.hollow_point_diameter or 0) > 0 and (p.hollow_point_depth or 0) > 0:
        top = min(top, L - p.hollow_point_depth)
    explosive = p.filler in EXPLOSIVES
    capB = p.cap == "ballistic" or p.cap == "both"
    cut = L
    ogive = c.ogive if c.ogive > 0.05 * d else 0.5 * d
    if capB:
        xw = L - 0.55 * ogive
        pieces.append(Obj(material="windshield", role="windshield", x0=xw, x1=L, outside=True))
        cut = xw
    if p.fuze in ("impact", "delay", "time") and (explosive or p.liner_material or p.filler == "white_phosphorus") and big and not capB:
        fl = min(0.8 * d, 0.7 * ogive, 0.3 * L)
        pieces.append(Obj(material="fuze", role="fuze", x0=cut - fl, x1=cut, outside=True))
        cut -= fl
    if p.tip_filler == "polymer":
        tl = p.tip_filler_length or min(0.35 * d, 0.4 * ogive)
        pieces.append(Obj(material="polymer", role="tip", x0=cut - tl, x1=cut, outside=True))
        cut -= tl
    if p.cap == "penetrating" or p.cap == "both":
        pieces.append(Obj(material="cap", role="cap", x0=cut - 0.5 * d, x1=cut, outside=True))
        cut -= 0.5 * d
    top = max(min(top, cut), xLo + 1e-3)

    def wall(x):
        return c.rIn(x) if t > 0 else c.rOut(x)

    lo = xLo
    hi = top
    if p.fuze == "base" and big and (explosive or p.filler == "white_phosphorus"):
        bl = min(0.35 * d, 0.25 * (hi - lo))
        regions.append(["fuze", "fuze", lo, lo + bl])
        lo += bl
    tracer = None
    if p.tracer:
        trl = min(p.tracer_length or 1.5 * d, 0.6 * (top - xLo))
        rt = 0.55 * max(wall(xLo + 1e-3), 1e-3)
        tracer = Obj(r=rt, x1=xLo + trl)
        explicit.append(Obj(material=f"tracer:{p.tracer}", role="tracer", x0=xLo, x1=xLo + trl, lo=None, hi=[rt, 0]))
    if p.liner_material:
        span = hi - lo
        xl = min(lo + (p.filler_length or 0.5 * span), hi - 0.05 * d)
        xl = max(xl, lo + 0.1 * span)
        rl = 0.97 * wall(xl)
        half = clamp(nz(p.liner_angle, 30), 10, 70) * DEG
        h = min(rl / math.tan(half), 0.85 * (xl - lo))
        slope = rl / max(h, 1e-9)
        xa = xl - h
        th = (p.liner_thickness or 0.025 * 2 * rl) / max(math.cos(math.atan(slope)), 0.2)
        cone = [-slope * xa, slope]
        explicit.append(Obj(material="air", role="air", x0=xa, x1=xl, lo=None, hi=cone))
        explicit.append(Obj(material=f"liner:{p.liner_material}", role="liner", x0=xa, x1=xl, lo=cone, hi=[cone[0] + th, slope]))
        explicit.append(Obj(material="air", role="air", x0=xl, x1=hi, lo=None, hi=None))
        regions.append([p.filler or "comp_b", "fill", lo, xl])
    else:
        cur = hi
        if p.tip_filler and p.tip_filler != "polymer":
            tl = min(p.tip_filler_length or 0.6 * d, cur - lo)
            regions.append([p.tip_filler, "tip", cur - tl, cur])
            cur -= tl
        if p.filler:
            if (p.filler_position or 0) > 0:
                x0 = min(lo + p.filler_position, cur)
                x1 = min(x0 + (p.filler_length or cur - x0), cur)
            elif (p.filler_length or 0) > 0:
                x1 = cur
                x0 = max(cur - p.filler_length, lo)
                cur = x0
            else:
                x0 = lo
                x1 = cur
            regions.append([p.filler, "fill", x0, x1])
            if not p.filler_length and not p.filler_position:
                cur = lo
        if p.insert_material:
            roomy = cur - lo > 0.2 * d
            room = cur - lo if roomy else hi - lo
            il = min(p.insert_length or 0.6 * room, hi - lo)
            if (p.insert_position or 0) > 0:
                x0 = min(lo + p.insert_position, hi - il)
            else:
                x0 = max((cur if roomy else hi) - il, lo)
            x1 = x0 + il
            w = wall(x0)
            ri = min((p.insert_diameter / 2) if p.insert_diameter else 0.72 * w, 0.95 * w)
            nose = min(2.4 * ri, 0.45 * il)
            slope = js_div(-0.95 * ri, nose)
            explicit.append(Obj(material=p.insert_material, role="insert", x0=x0, x1=x1 - nose, lo=None, hi=[ri, 0]))
            explicit.append(Obj(material=p.insert_material, role="insert", x0=x1 - nose, x1=x1, lo=None,
                                hi=[ri - slope * (x1 - nose), slope]))
    pieces.extend(_partition(explicit, regions, xLo, top, c.coreName))
    return Obj(pieces=pieces, cut=cut, hollow=bool(p.liner_material), tracer=tracer)


def _partition(explicit, regions, xLo, xHi, core):
    """projectiles._partition: the explicit pieces, and the rest of the cavity in its region's fill or the core."""
    xs = {xLo, xHi}
    for e in explicit:
        xs.add(e.x0)
        xs.add(e.x1)
    for _material, _role, a, b in regions:
        xs.add(a)
        xs.add(b)
    sorted_xs = sorted(x for x in xs if x >= xLo - 1e-9 and x <= xHi + 1e-9)
    out = list(explicit)
    for i in range(len(sorted_xs) - 1):
        xa, xb = sorted_xs[i], sorted_xs[i + 1]
        if xb - xa < 1e-6:
            continue
        xm = (xa + xb) / 2
        reg = next((rg for rg in regions if rg[2] - 1e-9 <= xm and xm <= rg[3] + 1e-9), None)
        material, role = (reg[0], reg[1]) if reg is not None else (core, "core")
        active = sorted((e for e in explicit if e.x0 - 1e-9 <= xm and xm <= e.x1 + 1e-9),
                        key=lambda e: _line_at(e.lo, xm, 0))
        lo = None
        wall = False
        for e in active:
            if _line_at(e.lo, xm, 0) > _line_at(lo, xm, 0) + 1e-6:
                out.append(Obj(material=material, role=role, x0=xa, x1=xb, lo=lo, hi=e.lo))
            if e.hi is None:
                wall = True
                break
            if lo is None or _line_at(e.hi, xm, 0) > _line_at(lo, xm, 0):
                lo = e.hi
        if not wall:
            out.append(Obj(material=material, role=role, x0=xa, x1=xb, lo=lo, hi=None))
    return out


def _clip_half(poly, f):
    """Sutherland-Hodgman: the part of a closed [r, x] polygon where f([r, x]) >= 0 (f linear)."""
    out = []
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        fa = f(a)
        fb = f(b)
        if fa >= 0:
            out.append(a)
        if (fa >= 0) != (fb >= 0):
            s = fa / (fa - fb)
            out.append([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s])
    return out


def _polygon_parts(poly):
    """A closed polygon as lathe parts: split at its corners so they shade with hard edges."""
    pts = [q for i, q in enumerate(poly) if i == 0 or js_hypot(q[0] - poly[i - 1][0], q[1] - poly[i - 1][1]) > 1e-6]
    if len(pts) > 1 and js_hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-6:
        pts.pop()
    n = len(pts)
    if n < 3:
        return []

    def corner(i):
        a = pts[(i - 1 + n) % n]
        b = pts[i]
        c = pts[(i + 1) % n]
        u = [b[0] - a[0], b[1] - a[1]]
        v = [c[0] - b[0], c[1] - b[1]]
        return (u[0] * v[0] + u[1] * v[1]) / _or_one(js_hypot(*u) * js_hypot(*v)) < math.cos(25 * DEG)

    s = next((i for i in range(n) if corner(i)), -1)
    if s < 0:
        s = 0
    parts = []
    cur = [pts[s]]
    for k in range(1, n + 1):
        i = (s + k) % n
        cur.append(pts[i])
        if corner(i) or k == n:
            parts.append(cur)
            cur = [pts[i]]
    return parts


def _cut_parts(parts, cut):
    """Profile parts up to x = cut, closed by a flat face across to the axis there."""
    kept = _clip_parts(parts, cut)
    last = kept[-1]
    end = last[-1]
    if end[0] > 1e-6:
        kept.append([end, [0, end[1]]])
    return kept


def _with_fills(res, c):
    """The projectile's fills drawn into its profile: `fills` is [{material, role, parts}] for each piece, and the
    envelope is cut short under any piece that sits on its outside (a fuze, a polymer tip, caps). A shaped charge's
    body is drawn as a real shell, hollow in front of its liner."""
    p = c.p
    has = (p.insert_material or p.filler or p.tip_filler or p.tracer or p.liner_material
           or (p.cap and p.cap != "none") or (p.fuze and p.fuze != "none"))
    if not has:
        return Obj(res, fills=[], tracer=None)

    def rOut(x):
        return radius_at(res.outline, x)

    rIn = (lambda x: c.rAt(x)) if c.ring is not None else rOut
    lay = _fill_layout(Obj(c, rOut=rOut, rIn=rIn, bore=nz(c.bore, 2 * c.R), coreName=nz(c.coreName, "lead")))
    meaningful = any(pc.role != "core" for pc in lay.pieces)
    if not meaningful:
        return Obj(res, fills=[], tracer=None)
    L = c.len
    eps = 0.02
    parts = res.parts
    if lay.hollow and c.ring is not None:
        # The body as a real shell: the outside up to the cut, then the inside of the jacket back down.
        down = [pt for pt in c.ring if pt[1] < lay.cut and pt[1] > c.xBase][::-1]
        parts = [c.baseDisc, *_clip_parts(c.outer, lay.cut), [[rOut(lay.cut), lay.cut], [rIn(lay.cut), lay.cut]],
                 [[rIn(lay.cut), lay.cut], *down, [rIn(c.xBase), c.xBase]], [[rIn(c.xBase), c.xBase], [0, c.xBase]]]
    elif lay.cut < L - 1e-6:
        parts = _cut_parts(parts, lay.cut)
    # The polygons the pieces are cut from: the cavity inside the jacket (or just inside a solid), the outside.
    if res.core is not None:
        cavity = [pt for part in res.core for pt in part]
    else:
        cavity = [[0, eps], *[[max(r - eps, 0), clamp(x, eps, L - eps)] for r, x in res.outline[1:]], [0, L - eps]]
    outside = [[r + 0.01 if r > 0 else 0, x] for r, x in c.flat]
    windshield = None
    ws = next((pc for pc in lay.pieces if pc.role == "windshield"), None)
    if ws is not None:
        tw = max(0.04 * 2 * c.R, 0.1)
        top = [[rOut(ws.x0) + 0.01, ws.x0], *[[r + 0.01, x] for r, x in res.outline if x > ws.x0]]
        inner = [pt for pt in _inset_polyline(top, tw) if pt[1] >= ws.x0 and pt[1] <= L - tw]
        windshield = [*top, [0, L], [0, L - tw], *inner[::-1], [max(rOut(ws.x0) - tw, 0), ws.x0]]
    fills = []
    for pc in lay.pieces:
        if pc.role == "air" or (pc.role == "core" and res.core is None):
            continue
        if pc.role == "tracer":
            poly = [[0, -eps], [pc.hi[0], -eps], [pc.hi[0], pc.x1], [0, pc.x1]]   # open at the base, where the gas lights it
        else:
            if pc.outside:
                poly = windshield if pc.role == "windshield" else outside
            else:
                poly = cavity
            poly = _clip_half(poly, lambda pt: pt[1] - pc.x0)
            poly = _clip_half(poly, lambda pt: pc.x1 - pt[1])
            if pc.lo is not None:
                poly = _clip_half(poly, lambda pt: pt[0] - _line_at(pc.lo, pt[1], 0))
            if pc.hi is not None:
                poly = _clip_half(poly, lambda pt: _line_at(pc.hi, pt[1], 0) - pt[0])
        pp = _polygon_parts(poly)
        if pp:
            fills.append(Obj(material=pc.material, role=pc.role, parts=pp))
    return Obj(res, parts=parts, core=None, fills=fills, tracer=lay.tracer)


def _shift_parts(parts, dx):
    """Parts shifted by dx along the axis."""
    return [[[r, x + dx] for r, x in part] for part in parts]


def _sabot_profile(R, rr, length):
    """An APFSDS sabot round a rod of radius rr, filling a bore of radius R, rear face at x = 0: a double
    ramp, thick at the bore-riding band in the middle and tapering to both ends."""
    a = 0.35 * length
    b = 0.55 * length
    front = rr + 0.3 * (R - rr)
    return [
        [[rr, 0], [0.55 * R, 0]],                       # rear face
        [[0.55 * R, 0], [R, a]],                        # rear ramp
        [[R, a], [R, b]],                               # the bore-riding band and obturator
        [[R, b], [0.85 * R, b + 0.04 * length]],        # step down to the front scoop
        [[0.85 * R, b + 0.04 * length], [front, length]],  # front ramp
        [[front, length], [rr, length]],                # front face
        [[rr, length], [rr, 0]],                        # the bore round the rod
    ]


def _to_mm(obj, keep):
    """A record with every number scaled to mm, except the keys listed in `keep`. Numbers become floats, as every
    JS number is: a Python int 0 would lose the sign that a negated JS 0 keeps, and that sign reaches the meshes."""
    out = Obj()
    for k, v in obj.entries():
        if _is_number(v):
            v = float(v) if k in keep else float(v) * MM
        out[k] = v
    return out


def build_cartridge(gun):
    """Everything the viewer needs for one gun (SI config in, mm out)."""
    bore = gun.barrel.bore_diameter * MM
    c = _to_mm(gun.case, ["shoulder_angle"])
    p = _to_mm(gun.projectile, ["boat_tail_angle", "mass", "shot_start_pressure", "bore_resistance", "ogive_radius_ratio",
                                "core_material", "penetrator_mass", "engraving_pressure", "ballistic_coefficient", "liner_angle",
                                "fuze_delay", "fuze_time", "arming_distance"])
    apfsds = p.type == "apfsds"
    subCalibre = apfsds or p.type == "apds"
    finned = p.type == "finned"

    kase = case_profile(c, bore)
    warnings = list(kase.warnings)
    # A sabot round's rod is drawn with its own nose, with its tail sabot_offset behind the sabot's rear face; a finned
    # round's body sits on its tail boom, which reaches back boom_length behind where the gas pushes.
    rodD = min(nz(p.penetrator_diameter, (0.2 if apfsds else 0.45) * bore), 0.9 * bore) if subCalibre else bore
    boom = min(p.boom_length or 0.0, 0.8 * p.length) if finned else 0.0
    offset = nz(p.sabot_offset, 0.0) if subCalibre else boom
    if isinstance(p.core_material, str):
        name = p.core_material.lower()
        core_index = CORE_NAMES.index(name) if name in CORE_NAMES else -1     # indexOf: -1 when not found
    else:
        core_index = math.floor((p.core_material or 0) + 0.5)                 # JS Math.round
    coreMaterial = max(0, core_index)
    if subCalibre:
        shape = Obj(p, boat_tail_length=0, jacket_thickness=0, hollow_point_diameter=0, cannelure_depth=0)
    elif finned:
        shape = Obj(p, length=p.length - boom)
    else:
        shape = p
    # Past the end of the table CORE_NAMES[i] is undefined in JS, and projectile_profile takes its default.
    core_name = CORE_NAMES[coreMaterial] if coreMaterial < len(CORE_NAMES) else None
    proj = projectile_profile(shape, rodD, gun_bore=bore, core_name=core_name)
    warnings.extend(proj.warnings)
    seat = c.overall_length - p.length + offset         # x of where the gas pushes: the base, a sabot's rear, a finned body's rear
    if seat < c.head_thickness:
        warnings.append("projectile base is below the top of the web (overall length too short)")
    if seat > c.length:
        warnings.append("projectile is not in the case (overall length too long)")

    # Volumes in mm³. Behind a sabot (or a finned body) is the case up to it, less the rod's tail (or the boom).
    capacity = radius_volume(kase.cavity, kase.cavity[0][1], c.length)
    tailR = rodD / 2 if subCalibre else BOOM_RADIUS * bore
    if subCalibre or finned:
        intrusion = (capacity - radius_volume(kase.cavity, kase.cavity[0][1], min(seat, c.length))
                     + math.pi * (tailR * tailR) * offset
                     + (radius_volume(proj.outline, 0, max(0, c.length - seat)) if finned else 0))
    else:
        intrusion = radius_volume(proj.outline, 0, max(0, c.length - seat))
    projVolume = profile_volume(proj.body)
    # A combustible case: the metal stub base and the felt body above it.
    stub = None
    if c.combustible:
        stub = clamp(nz(c.stub_length, c.head_thickness + 0.2 * c.base_diameter), kase.dims.head + 0.1, c.length - 1)
    split = _split_parts(kase.parts, stub) if stub is not None else None
    shiftBy = -offset if subCalibre else 0.0
    parts = Obj(case=split.below if split is not None else kase.parts, primer=primer_profile(kase.pocket),
                projectile=_shift_parts(proj.parts, shiftBy))
    if proj.core is not None:
        parts.core = _shift_parts(proj.core, shiftBy)
    if split is not None:
        parts.caseBody = split.above
    for k, f in enumerate(proj.fills):
        parts[f"fill{k}"] = _shift_parts(f.parts, shiftBy)
    sabot = None
    fins = None
    if subCalibre:
        R = bore / 2 - 0.05
        rr = rodD / 2 + 0.05
        length = min(nz(p.sabot_length, 1.2 * bore if apfsds else 0.85 * p.length), p.length - offset)
        sabot = Obj(profile=_sabot_profile(R, rr, length), petals=PETALS, length=length)
    if apfsds:
        span = min(nz(p.fin_span, 3.5 * rodD), 0.95 * bore) / 2
        fl = nz(p.fin_length, 6 * rodD)
        fins = Obj(x0=-offset, length=fl, root=rodD / 2 * 0.9, tip=span, thickness=max(0.6, 0.06 * rodD), count=FINS)
    elif finned:
        rb = BOOM_RADIUS * bore
        span = min(nz(p.fin_span, 0.95 * bore), 0.98 * bore) / 2
        fl = min(nz(p.fin_length, 0.6 * bore), boom)
        fins = Obj(x0=-boom, length=fl, root=rb * 0.9, tip=span, thickness=max(0.6, 0.03 * bore), count=FINS,
                   boom=Obj(x0=-boom, x1=0, r=rb))
    # What each part is drawn in: the jacket's metal over a core, or a solid projectile's own metal.
    jacketed = nz(shape.jacket_thickness, 0) > 0
    return Obj(
        parts=parts,
        coreMaterial=coreMaterial,
        solidMetal=None if jacketed else coreMaterial,
        jacketMaterial=(p.jacket_material or "gilding_metal") if jacketed else None,
        fills=[Obj(mesh=f"fill{k}", material=f.material, role=f.role) for k, f in enumerate(proj.fills)],
        tracer=Obj(colour=p.tracer, r=proj.tracer.r, x=shiftBy) if (proj.tracer is not None and p.tracer) else None,
        sabotMaterial=p.sabot_material or "aluminium",
        caseMetal="steel" if gun.case.material == "steel" else "brass",
        combustible=stub is not None,
        sabot=sabot,
        fins=fins,
        apfsds=apfsds,
        subCalibre=subCalibre,
        finned=finned,
        dims=kase.dims,
        projectileLength=p.length,
        rodRadius=rodD / 2,
        seat=seat,
        length=max(c.overall_length, c.length),
        radius=max(c.rim_diameter, c.base_diameter) / 2,
        stats=Obj(
            capacity=capacity / 1e3,                                  # cm³
            powderSpace=max(capacity - intrusion, 0) / 1e3,           # cm³
            projVolume=projVolume / 1e3,                              # cm³
            # A sabot round's rod: its own mass over its volume.
            density=js_div((nz(gun.projectile.penetrator_mass, 0.6 * gun.projectile.mass) if subCalibre
                            else gun.projectile.mass) * 1e3, projVolume / 1e3),   # g/cm³
        ),
        warnings=warnings,
    )


def _merge_meshes(meshes):
    """Join bare meshes into one, each one's indices moved past the vertices of the ones before it."""
    if not meshes:
        return empty_mesh()
    positions = np.concatenate([m.positions for m in meshes])
    normals = np.concatenate([m.normals for m in meshes])
    indices = []
    vertex_offset = 0
    for m in meshes:
        indices.append(m.indices.astype(np.int64) + vertex_offset)
        vertex_offset += m.positions.size // 3          # whole vertices (three numbers each)
    return Mesh(positions, normals, np.concatenate(indices))


def _turned(mesh, a):
    """Mesh data rotated about the x axis by a."""
    # The JS rotationX gives a Float32Array, so its entries are float32 values; round them the same way.
    m = np.asarray(rotation_x(a), dtype=np.float32).astype(np.float64).tolist()
    p = mesh.positions.astype(np.float64).tolist()
    n = mesh.normals.astype(np.float64).tolist()
    positions = [0.0] * len(p)
    normals = [0.0] * len(n)
    for i in range(0, len(p), 3):
        for k in range(3):
            positions[i + k] = m[k] * p[i] + m[4 + k] * p[i + 1] + m[8 + k] * p[i + 2]
            normals[i + k] = m[k] * n[i] + m[4 + k] * n[i + 1] + m[8 + k] * n[i + 2]
    return Mesh(positions, normals, mesh.indices)


def round_meshes(cart):
    """The round's meshes: case (the metal case, or a combustible case's stub), caseBody (the felt body),
    primer, projectile, core, fill0.. (what is inside it), fins (with a finned round's boom), sabot0.. (the
    sabot's petals, one each so they can fly apart) and tracerGlow (a tracer's flame behind the base).
    The projectile's parts are at the projectile's origin (its base, or a sabot's rear face).
    """
    out = Obj()
    for name, parts in cart.parts.entries():
        out[name] = lathe(parts)
    if cart.fins is not None:
        f = cart.fins
        fin = prism([[f.x0, f.root], [f.x0 + f.length, f.root], [f.x0 + 0.45 * f.length, f.tip], [f.x0, f.tip]], f.thickness)
        meshes = [_turned(fin, (k * 2 * math.pi) / f.count) for k in range(f.count)]
        if f.boom is not None:
            x0, x1, r = f.boom.x0, f.boom.x1, f.boom.r
            meshes.append(lathe([[[0, x0], [r, x0]], [[r, x0], [r, x1]], [[r, x1], [0, x1]]], 32))
        out.fins = _merge_meshes(meshes)
    if cart.tracer is not None:
        # The flame: a teardrop trailing back from the base, as wide as the tracer's cavity at the base.
        r = cart.tracer.r * 1.3
        L = max(14 * cart.tracer.r, 6)
        x = min(cart.fins.x0, cart.tracer.x) if cart.fins is not None else cart.tracer.x     # behind the fins, if any
        out.tracerGlow = lathe([[[0, x - L], [0.35 * r, x - 0.75 * L], [0.8 * r, x - 0.35 * L], [r, x - 0.08 * L],
                                 [0.6 * r, x + 0.02], [0, x + 0.04]]], 24)
    if cart.sabot is not None:
        n = cart.sabot.petals
        for k in range(n):
            a0 = (k * 2 * math.pi) / n + PETAL_GAP / 2
            out[f"sabot{k}"] = lathe(cart.sabot.profile, 32, a0, a0 + (2 * math.pi) / n - PETAL_GAP)
    return out


def round_layout(cart):
    """What the firing range needs to draw the round (the layout's `round`)."""
    return Obj(
        apfsds=cart.apfsds,
        subCalibre=cart.subCalibre,
        petals=nz(cart.sabot.petals if cart.sabot is not None else None, 0),
        solidMetal=cart.solidMetal,
        jacketMaterial=cart.jacketMaterial,
        fills=cart.fills,
        tracer=cart.tracer,
        sabotMaterial=cart.sabotMaterial,
        caseMetal=cart.caseMetal,
        combustible=cart.combustible,
        rodRadius=cart.rodRadius,
        sabotLength=nz(cart.sabot.length if cart.sabot is not None else None, 0),
    )


def petal_direction(k, n=PETALS):
    """The direction (unit [y, z]) a sabot petal flies off in: out from the middle of its sector."""
    a = ((k + 0.5) * 2 * math.pi) / n
    return [math.cos(a), math.sin(a)]
