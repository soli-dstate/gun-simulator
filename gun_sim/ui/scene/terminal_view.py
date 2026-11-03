"""The Target panel in 3D: the shot meeting a steel plate or a block of ballistic
gelatin, replayed in slow motion, with the projectile crumpling as the
physics (terminal.py) says it does.

Plate: a hanging gong, turned (lathe) about its normal so a crater, a hole, a
bulge or a spall dish on its back are all part of its profile. Splash flies
off the face, spall and debris off the back, each at its speed from the
physics on the same slow-motion scale as the shot, then falls to the ground.

Gelatin: the block is ray-marched (GelVolume): amber, a little cloudy. Along
the track a texture holds, by depth, the temporary cavity's widest radius,
the permanent channel's radius, when the bullet got there and how long the
cavity takes to swell. The cavity swells behind the bullet, collapses and
pulses (|sin|, damped), and where it stretched the gel it leaves the radial
fissures a real block shows. The bullet opens, yaws and breaks up along the
track as the gel series says. World units are millimetres; x is the line of flight.

This module draws nothing and touches no GPU. tick(dt) advances the replay.
draw_scene(aspect) and inset_scene(aspect, now_seconds) describe what the
renderer draws this frame: meshes with their models and materials, the camera,
the section plane, a point light and, for gelatin, the track texture and the
gel shader's uniforms (see GEL_VS, GEL_FS and gel_uniforms).
"""

from __future__ import annotations

import json
import math

import numpy as np

from .cartridge import build_cartridge, round_meshes
from .deform import chunks, crumple, extent, hash as hash_, partway
from .jsobj import Obj, clamp, nz, smooth, wrap
from .lathe import lathe
from .mat4 import chain, look_at, perspective, rotation_x, rotation_y, rotation_z, translation
from .materials import CORE_MATERIALS, Material, m as make_material, projectile_material
from .meshops import item
from .shapes import box, rod_profile

MM = 1e3
GEL_SIZE = 152          # mm: a 6 x 6 in block
GEL_BLOCK = 406         # mm: 16 in long (blocks are laid end to end for a longer track)
TRACK_SAMPLES = 512
PLAY_GEL = 4.5          # s the gel's replay takes
APPROACH, CONTACT, AFTER = 0.7, 0.35, 2.4   # s: the plate's replay


def _mat(rgb, metallic, roughness, sec=None):
    """A material from sRGB colours; the cut face defaults to 0.8 of the colour."""
    return make_material(rgb, metallic, roughness, [c * 0.8 for c in rgb] if sec is None else sec)


GILDING = _mat([0.8, 0.47, 0.3], 1, 0.28, [0.55, 0.3, 0.18])
PLATE_STEEL = _mat([0.29, 0.3, 0.32], 0.85, 0.5, [0.58, 0.59, 0.63])
PLATE_ALU = _mat([0.7, 0.71, 0.73], 0.9, 0.4, [0.75, 0.76, 0.78])
STAND = _mat([0.13, 0.13, 0.14], 0.3, 0.7)
GROUND = _mat([0.2, 0.19, 0.17], 0, 0.95)
CHAIN = _mat([0.45, 0.46, 0.48], 1, 0.4)
# Light sources: their section colour and emissive colour are given as they are, not converted from sRGB.
FLASH = Material([0, 0, 0], 0, 1, [1, 0.6, 0.2], [9, 4, 1.2])
JET = Material([0, 0, 0], 0, 1, [1, 0.8, 0.5], [7, 5.5, 3.5])


def _round(x):
    """JS Math.round: halves go up (Python's round() goes to the even one)."""
    return math.floor(x + 0.5)


def _cbrt(x):
    """JS Math.cbrt."""
    return x ** (1 / 3) if x >= 0 else float(np.cbrt(x))


def _div(a, b):
    """JS division: dividing by zero gives Infinity, -Infinity or NaN rather than an error."""
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _dig(o, *names):
    """JS a?.b?.c: None as soon as one step is missing."""
    for name in names:
        if o is None:
            return None
        o = getattr(o, name)
    return o


def _assign(o, **fields):
    """JS Object.assign(o, {...})."""
    o.__dict__.update(fields)


def norm(v):
    length = math.hypot(*v) or 1
    return [c / length for c in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def frame(d, p=(0.0, 0.0, 0.0)):
    """A matrix taking x to the unit vector d (and y, z to two perpendiculars), at p."""
    up = [0, 1, 0] if abs(d[1]) < 0.9 else [1, 0, 0]
    z = norm(cross(d, up))
    y = cross(z, d)
    return np.array([d[0], d[1], d[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, p[0], p[1], p[2], 1],
                    dtype=np.float64)


def interp(xs, ys, x):
    """Interpolate the column `ys` of a series at `x` in the sorted column `xs`."""
    if not xs:
        return 0
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / (xs[hi] - xs[lo] or 1)
    return ys[lo] + (ys[hi] - ys[lo]) * t


def _scale_m(s):
    """A uniform scale by s, as a matrix."""
    return np.array([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1], dtype=np.float64)


def _ball_parts():
    """A ball of radius 1 as a lathe profile (17 points from one pole to the other)."""
    pts = []
    for k in range(17):
        a = -math.pi / 2 + k / 16 * math.pi
        pts.append([math.cos(a), math.sin(a)])
    return [pts]


# ---------------------------------------------------------------------------
# The gelatin block, ray-marched
#
# The renderer draws the gel with these two shaders: a full-screen triangle, blended twice (pass 0 multiplies what is
# behind by what the gel lets through, pass 1 adds the gel's own light). The track is GelVolume's texture: TRACK_SAMPLES
# texels wide, one high, RGBA16F, LINEAR filtering, CLAMP_TO_EDGE. The uniforms are gel_uniforms() plus the eye,
# the view-projection's inverse, the drawing buffer's size and the pass.
# ---------------------------------------------------------------------------
GEL_VS = """#version 300 es
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() { gl_Position = vec4(P[gl_VertexID], 0.0, 1.0); }"""

GEL_FS = """#version 300 es
precision highp float;
uniform mat4 u_invViewProj;
uniform vec3 u_eye;
uniform vec2 u_resolution;
uniform sampler2D u_depth;
uniform sampler2D u_track;   // by depth: temporary cavity's widest radius, channel radius (mm), ms it got there, ms to swell
uniform vec3 u_boxMin, u_boxMax;
uniform float u_len;         // mm of track the texture covers
uniform float u_time;        // ms since the bullet met the face
uniform int u_pass;          // 0: what the gel lets through (multiplied), 1: the light it gives (added)
out vec4 outColor;

const vec3 SIGMA = vec3(0.0016, 0.0032, 0.0072);   // amber gel's absorption per mm
const vec3 AMBER = vec3(0.95, 0.6, 0.24);

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}

// Fissures: n thin sheets fanning out from the track, wandering with depth; each reaches its own way out.
float fissures(vec3 p, float r, float reach, float n, float seed, float width) {
  float th = atan(p.z, p.y);
  float a = th / 6.28318 * n + (noise(vec2(p.x * 0.025, seed)) - 0.5) * 2.0 + (noise(vec2(p.x * 0.09, seed + 5.0)) - 0.5) * 0.6;
  float k = floor(a + 0.5);
  float d = abs(a - k) * 6.28318 / n * r;
  float own = reach * (0.3 + 0.7 * hash(vec2(k + seed, floor(p.x / 7.0))));
  return exp(-d * d / (width * width)) * (1.0 - smoothstep(own * 0.6, own, r));
}

void main() {
  vec2 uv = gl_FragCoord.xy / u_resolution;
  float depth = texture(u_depth, uv).r;
  vec4 h = u_invViewProj * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
  vec3 hit = h.xyz / h.w;
  vec3 rd = normalize(hit - u_eye);
  float tScene = length(hit - u_eye);
  vec3 inv = 1.0 / rd;
  vec3 ta = (u_boxMin - u_eye) * inv, tb = (u_boxMax - u_eye) * inv;
  vec3 tlo = min(ta, tb), thi = max(ta, tb);
  float tn = max(max(tlo.x, tlo.y), tlo.z), tf = min(min(thi.x, thi.y), thi.z);
  tn = max(tn, 0.0);
  float tEnd = min(tf, tScene);
  if (tEnd <= tn) discard;
  // (Float literals throughout: D3D's HLSL can't tell vec3(float, int, int) constructors apart.)
  vec3 n = tlo.x >= tlo.y && tlo.x >= tlo.z ? vec3(-sign(rd.x), 0.0, 0.0)
         : tlo.y >= tlo.z ? vec3(0.0, -sign(rd.y), 0.0) : vec3(0.0, 0.0, -sign(rd.z));

  const int STEPS = 200;
  float dt = (tEnd - tn) / float(STEPS);
  float jitter = hash(gl_FragCoord.xy);
  vec3 T = vec3(1.0), L = vec3(0.0);
  for (int i = 0; i < STEPS; i++) {
    vec3 p = u_eye + rd * (tn + (float(i) + jitter) * dt);
    float r = length(p.yz);
    vec4 tr = texture(u_track, vec2(clamp(p.x / u_len, 0.0, 1.0), 0.5));
    float cm = tr.r, ch = tr.g, age = u_time - tr.b, tau = max(tr.a, 0.05);
    float dens = 1.0, cloud = 0.0;
    vec3 emit = AMBER * 0.0005;   // the room's light scattered in the gel
    if (age > 0.0 && cm > 0.0) {
      float s = age / tau;
      // A real cavity is lumpy: its wall bulges unevenly round the track and along it.
      float th = atan(p.z, p.y);
      float lump = 1.0 + 0.32 * (noise(vec2(th * 1.6 + p.x * 0.01, p.x * 0.035)) - 0.5) + 0.12 * (noise(vec2(th * 4.0, p.x * 0.12 + 9.0)) - 0.5);
      float rc = cm * lump * abs(sin(1.5708 * s)) * exp(-0.7 * max(s - 1.0, 0.0)) * step(s, 8.0);
      if (r < rc) {
        dens = 0.0;   // the cavity: air
        emit = vec3(0.0);
      } else {
        float wall = exp(-pow((r - rc) / max(0.8, 0.05 * rc), 2.0)) * step(0.5, rc);
        emit += vec3(1.0, 0.93, 0.82) * wall * 0.05;
        float grown = smoothstep(0.0, 1.0, s);
        // The permanent channel: crushed, cloudy gel.
        float chan = 1.0 - smoothstep(ch * 0.7, ch * 1.4, r);
        emit += vec3(0.9, 0.78, 0.68) * chan * 0.06 * grown;
        cloud += chan * 0.05 * grown;
        // The stretch cracks, longer where the cavity was wider.
        float w = max(0.35, dt * 0.35);
        float f = fissures(p, r, cm * 0.85 * grown, 9.0, 1.3, w) + 0.6 * fissures(p, r, cm * 0.5 * grown, 17.0, 7.7, w);
        f *= step(ch * 0.5, r);
        emit += vec3(0.92, 0.9, 0.85) * f * 0.3;
        cloud += f * 0.06;
      }
    }
    L += T * emit * dt;
    T *= exp(-(SIGMA * dens + vec3(cloud)) * dt);
  }
  // A little of the room reflects off the face it is seen through.
  float F = 0.02 + 0.5 * pow(1.0 - abs(dot(n, rd)), 5.0);
  vec3 refl = reflect(rd, n);
  vec3 env = mix(vec3(0.04), vec3(0.75, 0.77, 0.82), smoothstep(-0.2, 0.8, refl.y));
  // Gel is glossy: the room's two lights glint off its faces (the same lights the meshes have).
  env += vec3(2.6, 2.5, 2.4) * pow(max(dot(refl, normalize(vec3(0.4, 0.8, 0.6))), 0.0), 120.0)
       + vec3(0.7, 0.75, 0.9) * pow(max(dot(refl, normalize(vec3(-0.7, 0.3, -0.5))), 0.0), 120.0);
  if (u_pass == 0) {
    outColor = vec4(pow(T * (1.0 - F), vec3(1.0 / 2.2)), 1.0);
  } else {
    vec3 c = L * (1.0 - F) + env * F;
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
    outColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), 0.0);
  }
}"""


def gel_uniforms(s, t, cut):
    """The uniforms the gel shader takes for scene s at view time t, with the values the JS sets.

    cut: the section cut is on (the box then stops at the cut plane). Left to the renderer: u_eye and u_invViewProj
    (from the camera), u_resolution (the drawing buffer), and u_pass (0, then 1, with the blend for each pass).
    """
    g = s.gel_state(t)
    box_max = [s.Lb, GEL_SIZE / 2, 0 if cut else GEL_SIZE / 2]
    return {"u_depth": 0, "u_track": 1,
            "u_boxMin": [0, -GEL_SIZE / 2, -GEL_SIZE / 2], "u_boxMax": box_max,
            "u_len": s.Lb, "u_time": g.time}


# ---------------------------------------------------------------------------
# The projectile, and how it crumples
# ---------------------------------------------------------------------------
def projectile_model(gun):
    """The projectile's meshes (mm, base at x = 0 along +x) and materials."""
    cart = build_cartridge(gun)
    m = round_meshes(cart)
    outer = m.projectile
    ext = extent(outer)
    insert = next((f for f in cart.fills if f.role == "insert"), None)
    core_mesh = m[insert.mesh] if insert is not None else m.core
    # CORE_MATERIALS[cart.coreMaterial] ?? CORE_MATERIALS[0]
    idx = cart.coreMaterial
    core_material = CORE_MATERIALS[idx] if idx is not None and 0 <= idx < len(CORE_MATERIALS) else CORE_MATERIALS[0]
    return Obj(
        outer=outer, ext=ext, coreMesh=core_mesh, coreExt=extent(core_mesh) if core_mesh is not None else ext,
        material=projectile_material(cart, GILDING),
        coreMaterial=core_material,
        d=2 * ext.R, L=ext.x1 - ext.x0,
        ogive=nz(gun.projectile.ogive_length, 0) * MM,
    )


def crumple_for(state, rem, pm, ext=None):
    """Crumple parameters for what the physics says is left of it (None: it stays as it is)."""
    if ext is None:
        ext = pm.ext
    x0, x1, R = ext.x0, ext.x1, ext.R
    d = 2 * R
    L = x1 - x0
    common = Obj(x0=x0, x1=x1, R=R, seed=2.3)
    if state == "mushroom":
        e = rem.expansion
        xs = max(x0 + 0.25 * L, x1 - max(pm.ogive or 0.5 * L, 0.6 * d) - 0.25 * d)
        petals = nz(rem.petals, 0)
        return Obj(common, xs=xs, e=e, h=max(0.15 * d, (x1 - xs) * 0.8 / e ** 1.5), petals=petals,
                   amp=0.4 if petals else (0.18 if rem.flattened else 0.1), curl=0.6 if petals else 0.25, jag=0.04)
    if state == "broken":
        xs = x0 + L * clamp(rem.length_share, 0.2, 0.95)
        return Obj(common, xs=xs, e=1.08, h=0.12 * d, amp=0.15, jag=0.7)
    if state == "splash":
        e = rem.expansion
        return Obj(common, xs=x0, e=e, base=e * 0.8, h=max(0.05 * d, L * rem.length_share), amp=0.3, jag=0.15)
    if state == "ricochet":
        return Obj(common, xs=x1 - 0.5 * d, e=rem.expansion, h=0.3 * d, amp=0.1, bend=0.12)
    if state == "eroded":
        keep = L * clamp(rem.length_share, 0.04, 1)
        xs = max(x0, x0 + keep - 0.6 * d)
        return Obj(common, xs=xs, e=1.35, h=min(0.6 * d, keep), amp=0.2, jag=0.35, curl=0.3)
    if state == "jacket":
        # The jacket stripped off a core, crushed on the face.
        return Obj(common, xs=x0, e=1.8, base=1.6, h=0.18 * L, amp=0.45, jag=0.4)
    return None


def cap_front(params, k, plain=None):
    """Where the front of a crumpled projectile is, k of the way (in _crumpled's steps), or `plain` if it isn't."""
    if params is None:
        return plain
    return params.xs + partway(params, _round(clamp(k, 0, 1) * 24) / 24).h


# ---------------------------------------------------------------------------
# The plate
# ---------------------------------------------------------------------------
def plate_parts(P, k):
    """The plate's profile for lathe (x across its thickness, the struck face at x = 0), damaged `k` of the way."""
    Rp, T = P.Rp, P.T
    ch = min(1.5, T * 0.15)

    def bowl(r0, x0, depth, q, back):
        # From r0 at the surface (x0) to the axis at x0 +- depth: x = x0 + depth (1 - (r / r0)^q).
        pts = []
        for i in range(13):
            r = r0 * (1 - i / 12)
            pts.append([r, x0 + (-1 if back else 1) * depth * (1 - _div(r, r0) ** q)])
        return pts

    parts = []
    holed = P.hole and k >= 0.6
    rim = [[[Rp - ch, 0], [Rp, ch]], [[Rp, ch], [Rp, T - ch]], [[Rp, T - ch], [Rp - ch, T]]]
    if holed:
        r_in, r_out, lip = P.rIn, P.rOut, P.lip
        parts.append([[r_in, 0], [Rp - ch, 0]])
        parts.extend(rim)
        parts.append([[Rp - ch, T], [r_out * 1.6, T]])
        parts.append([[r_out * 1.6, T], [r_out, T + lip]])
        parts.append([[r_out, T + lip], [r_in * 1.05, T * 0.5], [r_in, 0]])
        return parts
    dc = min(P.dc * (min(1, k / 0.6) if P.hole else k), T * 0.92)
    cr = P.cr * (0.4 + 0.6 * min(1, k * 1.5))
    if dc > 0.02:
        lip_h = P.lipH * k
        parts.append(bowl(cr, 0, dc, P.q, False)[::-1])
        parts.append([[cr, 0], [cr * 1.15, -lip_h], [cr * 1.4, 0]])
        parts.append([[cr * 1.4, 0], [Rp - ch, 0]])
    else:
        parts.append([[0, 0], [Rp - ch, 0]])
    parts.extend(rim)
    bulge = P.bulge * k
    ds = min(P.ds * smooth((k - 0.75) / 0.25), max(T - dc - 0.3, 0))
    if ds > 0.05:
        rs = P.rs
        parts.append([[Rp - ch, T], [rs, T]])
        parts.append(bowl(rs, T, ds, 2, True))
    elif bulge > 0.02:
        rb = P.rb
        dome = []
        for i in range(13):
            r = rb * (1 - i / 12)
            dome.append([r, T + bulge * (1 - _div(r, rb) ** 2) ** 2])
        parts.append([[Rp - ch, T], [rb, T]])
        parts.append(dome)
    else:
        parts.append([[Rp - ch, T], [0, T]])
    return parts


# ---------------------------------------------------------------------------
# The view
# ---------------------------------------------------------------------------
DEFAULT_VIEW = {"gel": {"yaw": -0.55, "pitch": 0.3}, "plate": {"yaw": -0.95, "pitch": 0.22}}


class TerminalView:
    """The target scene for one shot. sound: an object with gel(dict) and plate(dict) methods (the JS ImpactSound's), or None."""

    def __init__(self, sound=None):
        self.sound = sound
        self.meshes = []           # Mesh objects of the current scene, retired on rebuild
        self.insetMeshes = []
        self.cache = {}            # crumpled projectile meshes by key
        self.retired = []          # Mesh objects whose GPU copies the renderer frees
        self.cut = False
        self.t = 0
        self.playing = False
        self.zoom = 1
        self.scene = None
        self.result = None
        self.gun = None
        self.pm = None
        self.key = None
        self.sounded = False
        self.insetItems = None
        self.insetCaption = None
        # The JS leaves yaw and pitch unset until the first show(), which sets them.
        self.yaw = DEFAULT_VIEW["plate"]["yaw"]
        self.pitch = DEFAULT_VIEW["plate"]["pitch"]

    def set_cut(self, on):
        self.cut = on
        # Look at the cut face.
        if on and self.scene is not None:
            self.yaw = -0.25 if self.scene.kind == "plate" else -0.15

    def show(self, r, gun, replay=True):
        """Show a target result. A new result rebuilds the scene and replays it; the same one only redraws."""
        # The same hit asked for again (a redraw, or the app fetching it anew) doesn't replay it.
        key = json.dumps([r.get("kind"), r.get("target"), r.get("velocity"), r.get("thickness"), r.get("angle"),
                          r.get("depth"), r.get("verdict"), gun], default=str)
        if key == self.key:
            return
        self.key = key
        self.result = wrap(r)
        self.gun = wrap(gun)
        self._free()
        try:
            self.pm = projectile_model(self.gun)
        except Exception:
            self.pm = None
        kind = "gel" if r.get("kind") == "gel" else "plate"
        if self.scene is None or self.scene.kind != kind:
            self._set_default_view(kind)
            if self.cut:
                self.yaw = -0.25 if kind == "plate" else -0.15
        self.scene = self._build_gel(self.result) if kind == "gel" else self._build_plate(self.result)
        self._build_inset()
        if replay:
            self.replay()
        else:
            self.t = self.scene.duration

    def replay(self):
        if self.scene is None:
            return
        self.t = 0
        self.sounded = False
        self.playing = True

    def reset_view(self):
        """The double-click: back to the default turn and zoom for this scene."""
        if self.scene is not None:
            self._set_default_view(self.scene.kind)

    def _set_default_view(self, kind):
        self.yaw = DEFAULT_VIEW[kind]["yaw"]
        self.pitch = DEFAULT_VIEW[kind]["pitch"]
        self.zoom = 1

    def orbit(self, dx, dy):
        """A drag of dx, dy pixels turns the view."""
        self.yaw -= dx * 0.008
        self.pitch = clamp(self.pitch + dy * 0.008, -1.4, 1.4)

    def zoom_by(self, delta):
        """A wheel step of `delta` (the JS deltaY): zoom by exp(0.001 delta), kept between 0.04 and 4."""
        # exp of a very large step would overflow; past 700 the zoom is clamped to 4 anyway.
        self.zoom = clamp(self.zoom * math.exp(min(delta * 0.001, 700.0)), 0.04, 4)

    def tick(self, dt):
        """Advance the replay by dt display seconds (a step is at most 0.05 s of replay, as in the JS).
        Returns True if another frame is wanted."""
        if self.scene is None:
            return False
        want = False
        if self.playing:
            self.t += min(0.05, dt)
            if self.t >= self.scene.duration:
                self.t = self.scene.duration
                self.playing = False
            want = True
        return want

    def _free(self):
        self.retired.extend(self.meshes)
        self.retired.extend(self.cache.values())
        self.meshes = []
        self.cache.clear()

    def _mesh(self, data):
        """A mesh of the current scene: tracked (it is retired when the scene is rebuilt), and returned."""
        self.meshes.append(data)
        return data

    def _crumpled(self, key, mesh, params, k=1):
        """The projectile's outer mesh crumpled `k` of the way to `params` (cached in steps)."""
        if params is None:
            cache_id = f"{key}:plain"
            if cache_id not in self.cache:
                self.cache[cache_id] = mesh
            return self.cache[cache_id]
        step = _round(clamp(k, 0, 1) * 24)
        cache_id = f"{key}:{step}"
        if cache_id not in self.cache:
            self.cache[cache_id] = crumple(mesh, partway(params, step / 24))
        return self.cache[cache_id]

    def _camera(self, aspect, target, radius):
        fov = 32 * math.pi / 180
        fov_x = 2 * math.atan(math.tan(fov / 2) * aspect)
        dist = radius / math.sin(min(fov, fov_x) / 2) * self.zoom
        eye = [
            target[0] + dist * math.cos(self.pitch) * math.sin(self.yaw),
            target[1] + dist * math.sin(self.pitch),
            target[2] + dist * math.cos(self.pitch) * math.cos(self.yaw),
        ]
        return Obj(eye=eye, view=look_at(eye, target, [0, 1, 0]),
                   proj=perspective(fov, aspect, max(0.5, dist * 0.02), dist * 6 + radius * 4))

    def draw_scene(self, aspect):
        """What the renderer draws this frame: the camera, the items (mesh, model, material, clip), the section plane,
        the point light, and for gelatin the gel record {track, trackSize, uniforms}. None if there is no scene."""
        s = self.scene
        if s is None:
            return None
        items = s.items(self.t)
        camera = self._camera(aspect, s.target, s.radius)
        clip_plane = [0, 0, 1, 0] if self.cut else None
        gel = None
        if s.kind == "gel":
            gel = Obj(track=s.track, trackSize=s.trackSize, uniforms=gel_uniforms(s, self.t, self.cut))
        point_light = wrap(s.light(self.t)) if s.light is not None else None
        return Obj(camera=camera, items=items, clipPlane=clip_plane, pointLight=point_light, gel=gel)

    # -------------------------------------------------------------------------
    # Gel
    # -------------------------------------------------------------------------
    def _build_gel(self, r):
        pm, ser, rec = self.pm, r.series, r.recovered
        depth = nz(r.depth, 0) * MM
        n_blocks = max(1, math.ceil((depth + 60) / GEL_BLOCK))
        Lb = min(1500, n_blocks * GEL_BLOCK)
        v0 = r.velocity
        scene = Obj(kind="gel", Lb=Lb, target=[Lb / 2, 0, 0], radius=max(Lb, GEL_SIZE * 2) * 0.4)
        statics = [item(self._mesh(box(Lb + 240, 24, GEL_SIZE + 140)), translation(Lb / 2, -GEL_SIZE / 2 - 12.5, 0), STAND)]
        # Blocks are laid end to end: a thin dark seam shows where they meet.
        L = pm.L if pm is not None else 30
        approach = max(120, 6 * L)
        t_in = -approach / max(v0, 1)   # ms before it meets the face (mm / (m/s) = ms)

        if ser is None or len(ser.depth) < 2:
            # It never gets into the block (an airburst) or goes off on its face.
            burst = r.verdict == "detonated"
            track = np.zeros(TRACK_SAMPLES * 4, dtype=np.float32)
            for i in range(TRACK_SAMPLES):
                track[i * 4 + 2] = 1e4
            scene.track = track
            scene.trackSize = (TRACK_SAMPLES, 1)
            sphere = self._mesh(lathe(_ball_parts(), 24))
            scene.duration = 1.6
            scene.gel_state = lambda t: Obj(time=-1)

            def items_at(t):
                items = list(statics)
                tt = -approach + approach * clamp(t / 0.8, 0, 1)
                if pm is not None and t < 0.8:
                    items.append(item(self._crumpled("p", pm.outer, None), translation(tt - pm.ext.x1, 0, 0), pm.material))
                if burst and t >= 0.8 and t < 1.2:
                    s = 60 * math.sin(math.pi * (t - 0.8) / 0.4) + 1
                    items.append(item(sphere, chain(translation(-s * 0.3, 0, 0), _scale_m(s)), FLASH, clip=False))
                if burst and t >= 0.8 and not self.sounded and self.playing:
                    self.sounded = True
                    if self.sound is not None:
                        self.sound.gel({"energy": r.energy, "cavity": 0.2})
                return items

            scene.items = items_at
            scene.light = lambda t: ({"position": [-40, 0, 0], "color": [40, 20, 6], "range": 200}
                                     if burst and t >= 0.8 and t < 1.3 else None)
            return scene

        xs = [v * MM for v in ser.depth]
        ts = [v * MM for v in ser.time]       # mm, ms
        yaw = ser.yaw
        open_ = ser.expansion
        cav = [v * MM / 2 for v in ser.cavity]
        chan = [v * MM / 2 for v in ser.width]
        swell = [v * MM for v in nz(ser.swell, [c / 2 * 0.0186 for c in ser.cavity])]   # ms
        # The track texture.
        track = np.zeros(TRACK_SAMPLES * 4, dtype=np.float32)
        tau_max = 0
        for i in range(TRACK_SAMPLES):
            x = (i + 0.5) / TRACK_SAMPLES * Lb
            inside = x <= depth
            cm = interp(xs, cav, x) if inside else 0
            tau = clamp(interp(xs, swell, x), 0.05, 5)
            tau_max = max(tau_max, tau if inside else 0)
            chan_r = interp(xs, chan, x) if inside else 0
            when = (_div(x, v0) if x < xs[0] else interp(xs, ts, x)) if inside else 1e4
            track[i * 4:i * 4 + 4] = [cm, chan_r, when, tau]
        scene.track = track
        scene.trackSize = (TRACK_SAMPLES, 1)
        t_track = ts[-1]
        t_end = t_track + 8.5 * tau_max   # every cavity has collapsed (the shader drops it after 8 swell times)
        total = t_end - t_in

        def sim_at(t):
            return t_in + total * clamp(t / PLAY_GEL, 0, 1)

        # How it crumples: opening along the track, or breaking up where it fragments.
        params = None
        k_at = lambda tm: 1
        e_end = rec.expansion
        if pm is not None:
            if rec.fragmented:
                params = crumple_for("broken", rec, pm)
                tf = interp(xs, ts, nz(r.fragment_depth, 0) * MM)
                k_at = lambda tm: 1 if tm >= tf else 0
            elif e_end is not None and e_end > 1.05:
                params = crumple_for("mushroom", rec, pm)
                k_at = lambda tm: 0 if tm <= 0 else (interp(ts, open_, tm) - 1) / (e_end - 1)
        # Fragments: thrown out from where it broke up into the cavity's stretch.
        frags = []
        if rec.fragmented and nz(rec.fragments, 0) > 0:
            xf = nz(r.fragment_depth, 0) * MM
            tf = interp(xs, ts, xf)
            reach = interp(xs, cav, xf + 20)
            each = rec.fragment_mass / rec.fragments
            for i in range(rec.fragments):
                a = hash_(i * 3.1) * 6.283
                rho = (0.15 + 0.85 * hash_(i * 5.7) ** 2) * reach * 0.9
                size = _cbrt(each * (0.3 + 1.4 * hash_(i * 9.1)) / 11340 * 1e9) * 0.8
                frags.append(Obj(
                    mesh=self._mesh(chunks([Obj(p=[0, 0, 0], s=max(0.4, size), seed=i + 1)])),
                    from_=[xf, 0, 0], to=[xf + 5 + 70 * hash_(i * 2.3), rho * math.cos(a), rho * math.sin(a)],
                    t0=tf, dur=0.25 + 0.3 * hash_(i * 4.4)))
        frag_mat = nz(pm.coreMaterial if pm is not None else None, CORE_MATERIALS[0])
        scene.duration = PLAY_GEL
        scene.gel_state = lambda t: Obj(time=sim_at(t))

        def items_at(t):
            tm = sim_at(t)
            items = list(statics)
            if tm >= 0 and not self.sounded and self.playing:
                self.sounded = True
                if self.sound is not None:
                    self.sound.gel({"energy": r.energy, "cavity": r.temporary_cavity})
            if pm is not None:
                x = tm * v0 if tm < 0 else interp(ts, xs, tm)   # the front of it
                phi = (0 if tm < 0 else interp(ts, yaw, tm)) * math.pi / 180
                k = clamp(k_at(tm), 0, 1) if params is not None else 0
                mesh = self._crumpled("gel", pm.outer, params, k)
                # Turn it about its middle; keep its leading point at x.
                e = pm.ext
                mid = (e.x0 + e.x1) / 2
                half = (e.x1 - e.x0) / 2 * (1 - 0.4 * k if params is not None else 1)
                lead = half * abs(math.cos(phi)) + e.R * abs(math.sin(phi))
                items.append(item(mesh, chain(translation(x - lead, 0, 0), rotation_z(phi), translation(-mid, 0, 0)),
                                  pm.material))
            for f in frags:
                if tm < f.t0:
                    continue
                s = 1 - (1 - clamp((tm - f.t0) / f.dur, 0, 1)) ** 3
                p = [v + (f.to[i] - v) * s for i, v in enumerate(f.from_)]
                items.append(item(f.mesh, translation(*p), frag_mat))
            return items

        scene.items = items_at
        return scene

    # -------------------------------------------------------------------------
    # Plate
    # -------------------------------------------------------------------------
    def _build_plate(self, r):
        pm = self.pm
        rem = nz(r.remnant, Obj(state="intact"))
        sp, spl = r.spall, r.splash
        T = r.thickness * MM
        theta = r.angle * math.pi / 180
        bore = nz(self.gun.barrel.bore_diameter, 0.01) * MM
        d = pm.d if pm is not None else bore
        L = pm.L if pm is not None else 3 * bore
        Rp = clamp(max(100, 14 * T, 8 * bore), 100, 900)
        n = [math.cos(theta), -math.sin(theta), 0]       # the plate's normal, into it
        plate_model = rotation_z(-theta)
        depth = min(r.depth * MM, T * 3)
        los = r.line_of_sight * MM
        core_d = nz(_dig(r.core, "diameter"), d / MM) * MM
        regime, perforated = r.regime, r.perforated
        # The damage, in the plate's own frame.
        P = Obj(Rp=Rp, T=T, hole=perforated or r.verdict == "breached", dc=depth * math.cos(theta), cr=core_d * 0.6, q=6,
                lipH=0, bulge=0, rb=core_d * 2, ds=0, rs=0, rIn=core_d * 0.55, rOut=core_d * 0.75,
                lip=min(T * 0.3, core_d * 0.4))
        if regime == "splash":
            _assign(P, cr=max(core_d * 0.9, depth * 3), q=2, lipH=depth * 0.25)
        if regime == "eroding":
            _assign(P, cr=core_d * 1.1, rIn=core_d * 0.95, rOut=core_d * 1.3, q=4, lipH=core_d * 0.15)
        if regime == "jet":
            _assign(P, cr=max(core_d * 0.3, 2), rIn=max(bore * 0.1, 2), rOut=max(bore * 0.08, 1.5), q=8)
        if regime == "blast":
            _assign(P, cr=bore * 0.8, rIn=bore * 0.7, rOut=bore * 0.9, q=2, lipH=bore * 0.05)
        if rem.state == "ricochet":
            _assign(P, dc=max(depth, 0.3), cr=d * 0.8, q=2, lipH=0.2)
        if sp is not None and sp.bulge:
            _assign(P, bulge=sp.bulge * min(T * 0.35, core_d), rb=core_d + T)
        if sp is not None and sp.cause in ("shock", "bulge", "scab"):
            _assign(P, ds=nz(sp.thickness, 0) * MM, rs=min(Rp * 0.8, sp.diameter * MM / 2))

        plate_mat = PLATE_ALU if r.target == "aluminium" else PLATE_STEEL
        plate_cache = {}

        def plate_mesh(k):
            step = _round(clamp(k, 0, 1) * 16)
            if step not in plate_cache:
                plate_cache[step] = self._mesh(lathe(plate_parts(P, step / 16), 96))
            return plate_cache[step]

        # The face is painted, as targets are: a thin disc just in front of it, holed where the plate is.
        ground_y = -Rp * 1.55
        statics = [item(self._mesh(box(Rp * 8, 10, Rp * 6)), translation(Rp * 0.5, ground_y - 5, 0), GROUND)]

        # Hung from a crossbar by two chains.
        def top(z):
            y, x = Rp * 0.88, 0
            return [x * math.cos(theta) + y * math.sin(theta), -x * math.sin(theta) + y * math.cos(theta), z]

        bar_y, bar_x = Rp * 1.45, T / 2

        def rod(a, b, rad, material=CHAIN):
            dv = [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
            length = math.hypot(*dv)
            return item(self._mesh(lathe(rod_profile(rad, 0, length), 12)), frame(norm(dv), a), material)

        for z in (-Rp * 0.45, Rp * 0.45):
            statics.append(rod(top(z), [bar_x, bar_y, z], max(1.2, Rp * 0.012)))
        statics.append(rod([bar_x, bar_y, -Rp * 1.2], [bar_x, bar_y, Rp * 1.2], max(4, Rp * 0.04), STAND))
        for z in (-Rp * 1.2, Rp * 1.2):
            statics.append(rod([bar_x, ground_y, z], [bar_x, bar_y, z], max(4, Rp * 0.04), STAND))

        # Visual scale: the projectile closes the last `approach` mm in APPROACH s; everything else flies on the same scale.
        approach = max(6 * L, 0.7 * Rp)
        scale = approach / APPROACH / max(r.velocity, 1)   # mm per (m/s) per s of replay
        g = 2 * (Rp * 1.6) / 1.4 ** 2                       # falls from the middle to the ground in ~1.4 s

        def fly(p0, dir_, speed, t, size=1):
            # Slowed by the air (decay over `stop` mm), falling, until it lands.
            stop = Rp * 2.4 * min(1, speed * scale / (approach / APPROACH))
            tau = stop / max(speed * scale, 1e-6)
            s = stop * (1 - math.exp(_div(-t, tau)))
            p = [p0[0] + dir_[0] * s, p0[1] + dir_[1] * s - 0.5 * g * t * t, p0[2] + dir_[2] * s]
            p[1] = max(p[1], ground_y + size * 0.5)
            return p

        def rnd(i, k):
            return hash_(i * 12.9898 + k * 78.233)

        def cone_dir(axis, half, i):
            # A direction within `half` (deg) of axis, spread evenly by area.
            c = 1 - (1 - math.cos(half * math.pi / 180)) * rnd(i, 1)
            s = math.sqrt(1 - c * c)
            a = 6.283 * rnd(i, 2)
            f = frame(axis)
            return [f[k] * c + f[4 + k] * s * math.cos(a) + f[8 + k] * s * math.sin(a) for k in range(3)]

        # Splash off the face: out across the face and back a little towards the shooter.
        splash = []
        if spl is not None and nz(spl.count, 0) > 0:
            N = min(40, spl.count)
            each = spl.mass / spl.count
            f = frame(n)
            for i in range(N):
                a = 6.283 * rnd(i, 3)
                b = (spl.off_face * (0.3 + 0.9 * rnd(i, 4))) * math.pi / 180
                radial = [f[4 + k] * math.cos(a) + f[8 + k] * math.sin(a) for k in range(3)]
                dir_ = norm([v * math.cos(b) - n[k] * math.sin(b) for k, v in enumerate(radial)])
                size = max(0.35, _cbrt(each * (0.3 + 1.4 * rnd(i, 5)) / 11340 * 1e9))
                splash.append(Obj(mesh=self._mesh(chunks([Obj(p=[0, 0, 0], s=size, seed=i + 7)])), dir=dir_,
                                  speed=spl.velocity * (0.5 + 0.7 * rnd(i, 6)), size=size))
        # Off the back: debris (once through), a spalled scab or dish, and its pieces.
        debris = []
        disc = None
        if sp is not None and sp.cause:
            N = min(40, nz(sp.count, 8))
            each = nz(sp.mass, 0) / max(nz(sp.count, 8), 1)
            back = [n[0] * T, n[1] * T, n[2] * T]
            for i in range(N):
                dir_ = cone_dir([1, 0, 0], nz(sp.cone, 25), i + 50)
                size = clamp(_cbrt(each * (0.3 + 1.4 * rnd(i, 8)) / 7850 * 1e9), 0.4, Rp * 0.12)
                debris.append(Obj(mesh=self._mesh(chunks([Obj(p=[0, 0, 0], s=size, seed=i + 70)])), dir=dir_, from_=back,
                                  speed=sp.velocity * (0.4 + 0.8 * rnd(i, 9)), size=size))
            if sp.cause in ("shock", "bulge", "scab") and P.ds > 0:
                rs, ds = P.rs, P.ds
                disc = Obj(mesh=self._mesh(lathe([[[0, 0], [rs, 0]], [[rs, 0], [rs * 0.8, ds]], [[rs * 0.8, ds], [0, ds * 1.6]]], 48)),
                           speed=sp.velocity, from_=[n[0] * (T - ds), n[1] * (T - ds), 0])
        # The projectile: in, crumpling, and what is left of it going on.
        state = rem.state
        crumple_state = {"splash": "splash", "ricochet": "ricochet", "eroded": "eroded"}.get(state)
        params = crumple_for(crumple_state, rem, pm) if (pm is not None and crumple_state) else None
        jacket_params = crumple_for("jacket", rem, pm) if (pm is not None and rem.stripped) else None
        pieces = []
        if state == "shattered" and pm is not None:
            N = nz(rem.pieces, 10)
            each = _div(nz(_dig(r.core, "mass"), 0.005), N)
            for i in range(N):
                size = max(0.5, _cbrt(each / 7850 * 1e9) * (0.6 + 0.8 * rnd(i, 11)))
                pieces.append(Obj(mesh=self._mesh(chunks([Obj(p=[0, 0, 0], s=size, seed=i + 120)])),
                                  dir=cone_dir([1 if perforated else -1, 0, 0], 20 if perforated else 70, i + 90),
                                  speed=(r.residual_velocity if perforated else 0.2 * r.velocity) * (0.6 + 0.6 * rnd(i, 12)),
                                  size=size))
        sphere = self._mesh(lathe(_ball_parts(), 24))
        # Where it leaves the face, if it glances off.
        ricochet_dir = None
        if state == "ricochet":
            d_in = [1, 0, 0]
            dn = d_in[0] * n[0] + d_in[1] * n[1] + d_in[2] * n[2]
            tang = norm([v - dn * n[k] for k, v in enumerate(d_in)])
            b = nz(rem.departure, 10) * math.pi / 180
            ricochet_dir = norm([v * math.cos(b) - n[k] * math.sin(b) for k, v in enumerate(tang)])
        duration = APPROACH + CONTACT + AFTER
        target = [T / 2, 0, 0]
        scene = Obj(kind="plate", target=target, radius=Rp * 1.25, duration=duration)
        core_mesh = nz(pm.coreMesh, pm.outer) if pm is not None else None
        core_ext = nz(pm.coreExt, pm.ext) if pm is not None else None
        exits = perforated and state not in ("burst", "dust")
        mm_depth = min(depth, los)

        def items_at(t):
            items = list(statics)
            tc = t - APPROACH                         # s since contact
            k = clamp(tc / CONTACT, 0, 1)
            ke = smooth(k)
            if tc >= 0 and not self.sounded and self.playing:
                self.sounded = True
                if self.sound is not None:
                    self.sound.plate({
                        "thickness": r.thickness, "diameter": 2 * Rp / MM,
                        "modulus": nz(_dig(r.plate, "modulus"), 205e9), "density": nz(_dig(r.plate, "density"), 7850),
                        "loss": nz(_dig(r.plate, "loss"), 6e-4), "energy": r.energy,
                        "contact": L / MM / max(r.velocity, 1), "holed": perforated,
                        "tear": 1 if perforated else (0.5 if _dig(sp, "cause") else 0),
                        "debris": nz(_dig(sp, "count"), 0), "splash": nz(_dig(spl, "count"), 0),
                        "seed": _round(r.velocity),
                    })
            items.append(item(plate_mesh(0 if tc < 0 else ke), plate_model, plate_mat))
            if pm is not None:
                e = pm.ext
                if tc < 0:
                    front = -approach * (-tc / APPROACH)
                    items.append(item(self._crumpled("p", pm.outer, None), translation(front - e.x1, 0, 0), pm.material))
                elif state in ("splash", "ricochet"):
                    # Squashed against the face (which it pushes into: the crater), then a ricochet leaves.
                    mesh = self._crumpled("hit", pm.outer, params, ke)
                    front = cap_front(params, ke, e.x1)
                    model = translation(mm_depth * ke - front, 0, 0)
                    if ricochet_dir is not None and tc > CONTACT:
                        p = fly([0, 0, 0], ricochet_dir, r.velocity * 0.6, tc - CONTACT, d)
                        model = chain(translation(*p), frame(ricochet_dir), translation(-(e.x0 + e.x1) / 2, 0, 0))
                    items.append(item(mesh, model, pm.material))
                elif state in ("eroded", "intact", "shattered"):
                    # It goes in, getting shorter if it erodes; through and on if it perforates.
                    body = self._crumpled("hit", pm.outer, params, ke) if state == "eroded" else None
                    use_core = bool(rem.stripped) and core_mesh is not None
                    ex = core_ext if use_core else e
                    tip = mm_depth * ke
                    if exits and tc > CONTACT:
                        tip = los + (nz(r.residual_velocity, 0) * scale) * (tc - CONTACT) + 2
                    tip_now = cap_front(params, ke, ex.x1) if state == "eroded" else ex.x1
                    if not (state == "shattered" and k >= 0.5):
                        if body is not None:
                            mesh = body
                        elif use_core:
                            mesh = self._crumpled("core", core_mesh, None)
                        else:
                            mesh = self._crumpled("p", pm.outer, None)
                        items.append(item(mesh, translation(tip - tip_now, 0, 0),
                                          pm.coreMaterial if use_core else pm.material))
                    if jacket_params is not None:
                        jm = self._crumpled("jacket", pm.outer, jacket_params, ke)
                        front = cap_front(jacket_params, ke)
                        items.append(item(jm, translation(-front - 0.2, 0, 0), pm.material))
            if tc >= 0:
                # A flash: the round going off on the face, or the jet.
                if state == "burst" and tc < 0.35:
                    s = max(1, bore * 3 * math.sin(math.pi * tc / 0.35))
                    items.append(item(sphere, chain(translation(-s * 0.4, 0, 0), _scale_m(s)), FLASH, clip=False))
                if regime == "jet" and tc < CONTACT:
                    length = max(1, nz(_dig(r.payload, "jet", "depth"), los / MM) * MM * ke)
                    jet_m = np.array([length / 2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, 1], dtype=np.float64)
                    items.append(item(sphere, chain(translation(length / 2, 0, 0), jet_m), JET, clip=False))
                ta = max(0, tc - 0.02)
                for sp_ in splash:
                    items.append(item(sp_.mesh, translation(*fly([-1 * n[0], -1 * n[1], 0], sp_.dir, sp_.speed, ta, sp_.size)),
                                      CORE_MATERIALS[0]))
                tb = max(0, tc - CONTACT * 0.7)
                if tc > CONTACT * 0.7:
                    for p in debris:
                        items.append(item(p.mesh, translation(*fly(p.from_, p.dir, p.speed, tb, p.size)), plate_mat))
                    for p in pieces:
                        items.append(item(p.mesh, translation(*fly([mm_depth, 0, 0], p.dir, p.speed, tb, p.size)),
                                          pm.coreMaterial))
                    if disc is not None:
                        p = fly(disc.from_, n, disc.speed, tb, P.ds * 2)
                        items.append(item(disc.mesh, chain(translation(*p), plate_model, rotation_x(tb * 2)), plate_mat))
            return items

        def light_at(t):
            tc = t - APPROACH
            if tc < 0 or tc > 0.4:
                return None
            if state == "burst":
                return {"position": [-bore * 2, 0, 0], "color": [c * (1 - tc / 0.4) for c in [60, 30, 8]], "range": bore * 20}
            # Sparks off steel struck hard.
            if r.velocity > 600 and r.target != "aluminium" and tc < 0.12:
                return {"position": [-5, 0, 0], "color": [8, 5, 2], "range": max(30, d * 6)}
            return None

        scene.items = items_at
        scene.light = light_at
        return scene

    # -------------------------------------------------------------------------
    # The recovered projectile beside a new one
    # -------------------------------------------------------------------------
    def _build_inset(self):
        self.retired.extend(self.insetMeshes)
        self.insetMeshes = []
        self.insetItems = None
        self.insetCaption = None
        pm, r = self.pm, self.result
        if pm is None:
            return
        mesh = None
        material, label = pm.material, "recovered"
        if r.kind == "gel":
            rec = r.recovered
            if rec is None:
                return
            if rec.fragmented:
                p = crumple_for("broken", rec, pm)
            elif rec.expansion is not None and rec.expansion > 1.05:
                p = crumple_for("mushroom", rec, pm)
            else:
                p = None
            mesh = crumple(pm.outer, p) if p is not None else pm.outer
        else:
            rem = r.remnant
            if rem is None or rem.state in ("burst", "dust", "shattered"):
                return
            st = {"splash": "splash", "ricochet": "ricochet", "eroded": "eroded"}.get(rem.state)
            if rem.stripped and pm.coreMesh is not None:
                mesh, material, label = pm.coreMesh, pm.coreMaterial, "the core, stripped"
            else:
                p = crumple_for(st, rem, pm) if st else None
                mesh = crumple(pm.outer, p) if p is not None else pm.outer
        self.insetMeshes.extend((pm.outer, mesh))
        be = extent(mesh)
        self.insetItems = Obj(a=pm.outer, b=mesh, ext=pm.ext, be=be, material=material, label=label,
                              R=max(pm.ext.R, be.R))
        self.insetCaption = f"as fired · {label}"

    def inset_scene(self, aspect, now_seconds):
        """The small view beside the new projectile, as draw_scene() returns it, or None when there is none.
        now_seconds: the clock in seconds; the stood-up pair turns with it."""
        it = self.insetItems
        if it is None:
            return None
        R = it.R
        L = max(it.ext.x1 - it.ext.x0, it.be.x1 - it.be.x0)
        gap = max(R * 2.6, L * 0.25)
        fov = 30 * math.pi / 180
        tn = math.tan(fov / 2)
        # Stood up, they are L tall and 2 (gap + R) wide.
        dist = max(L * 0.62 / tn, (gap + R * 1.5) / (tn * aspect))
        spin = now_seconds * 0.6
        eye = [dist * 0.25, dist * 0.35, dist]
        camera = Obj(eye=eye, view=look_at(eye, [0, 0, 0], [0, 1, 0]),
                     proj=perspective(fov, aspect, dist * 0.05, dist * 4))

        # Stood up on their bases, side by side, turning slowly.
        def stand(ext):
            return chain(rotation_y(spin), rotation_z(math.pi / 2), translation(-(ext.x0 + ext.x1) / 2, 0, 0))

        items = [
            item(it.a, chain(translation(-gap, 0, 0), stand(it.ext)), self.pm.material),
            item(it.b, chain(translation(gap, 0, 0), stand(it.be)), it.material),
        ]
        return Obj(camera=camera, items=items, clipPlane=None, pointLight=None, gel=None)
