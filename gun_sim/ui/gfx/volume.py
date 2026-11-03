"""Volumetric effects, ray-marched in one full-screen pass over the scene (see the fragment shader in shaders.py):

- The muzzle plume (gun_sim/plume.py): the gas that left the muzzle, solved in 2D. Its temperature and propellant-gas
  density come as frames of an axisymmetric field, held in a 3D texture (x, r, frame) and spun about the bore axis.
- Smoke puffs: gas seeping out of the exit afterwards, and out of the opened breech. Shaped by 3D noise.
- Hot propellant gas in the bore behind the projectile, glowing as hot as the fluid model says it is.
- The Mach cones of a supersonic projectile in flight.

The marched effects are split into two groups (around the muzzle, and around the breech), each with a bounding sphere,
so every ray only marches the stretch that can hold something. The scene's depth stops rays at solid surfaces.

The march can run below full resolution (scale < 1): the result is then drawn over the picture, smoothed by the
upscale. That is the cheapest quality knob there is, since the cost goes with the pixels.
"""

from __future__ import annotations

import base64
import math

import moderngl
import numpy as np

from ..scene.mat4 import identity, invert
from .shaders import BORE_POINTS, LUT, MAX_FIELD, MAX_SHOCK, MAX_SMOKE, VOLUME_FS, VOLUME_VS

UNIFORMS = ("u_invViewProj", "u_eye", "u_resolution", "u_depth", "u_bound", "u_clipPlane", "u_time",
            "u_field", "u_lut", "u_fieldGrid", "u_fieldCells", "u_fieldCount", "u_fieldInv", "u_fieldA", "u_fieldB",
            "u_smokeCount", "u_smokeOrigin", "u_smokeDir", "u_smokeShape", "u_smokeMisc",
            "u_gas", "u_gasCase", "u_boreT", "u_gunInv", "u_shockCount", "u_shockA", "u_shockB",
            "u_lightPos", "u_lightColor", "u_lightRange")

BLIT_VS = """#version 330
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 v_uv;
void main() { v_uv = P[gl_VertexID] * 0.5 + 0.5; gl_Position = vec4(P[gl_VertexID], 0.0, 1.0); }
"""

BLIT_FS = """#version 330
in vec2 v_uv;
uniform sampler2D u_image;
out vec4 outColor;
void main() { outColor = texture(u_image, v_uv); }
"""


def enclose(spheres) -> list:
    """Bounding sphere of a set of spheres [cx, cy, cz, r] (r = 0 entries ignored)."""
    live = [s for s in spheres if s[3] > 0]
    if not live:
        return [0.0, 0.0, 0.0, 0.0]
    lo = [min(s[k] - s[3] for s in live) for k in range(3)]
    hi = [max(s[k] + s[3] for s in live) for k in range(3)]
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    r = max(math.hypot(s[0] - c[0], s[1] - c[1], s[2] - c[2]) + s[3] for s in live)
    return [*c, r]


def cell_map(edges, lo: float, hi: float) -> np.ndarray:
    """Fractional cell coordinate at LUT evenly spaced points of [lo, hi], for face positions edges."""
    edges = np.asarray(edges, dtype=np.float64)
    v = lo + (hi - lo) * np.arange(LUT) / (LUT - 1)
    k = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
    return (k + np.clip((v - edges[k]) / (edges[k + 1] - edges[k]), 0.0, 1.0)).astype(np.float32)


def _floats(values, total: int) -> bytes:
    """values as 32-bit floats, padded with zeros to total of them."""
    out = np.zeros(total, dtype="f4")
    n = min(len(values), total)
    if n:
        out[:n] = values[:n]
    return out.tobytes()


class VolumeEffects:
    def __init__(self, ctx: moderngl.Context, scale: float = 1.0):
        self.ctx = ctx
        self.scale = scale
        self.program = ctx.program(vertex_shader=VOLUME_VS, fragment_shader=VOLUME_FS)
        self.u = {name: self.program.get(name, None) for name in UNIFORMS}
        self.vao = ctx.vertex_array(self.program, [])
        self.blit_program = ctx.program(vertex_shader=BLIT_VS, fragment_shader=BLIT_FS)
        self.blit = ctx.vertex_array(self.blit_program, [])
        self.field = None       # the plume whose frames are in the textures
        self.field_tex = ctx.texture3d((1, 1, 1), 2, bytes(2))
        self.lut_tex = ctx.texture((LUT, 2), 1, bytes(4 * 2 * LUT), dtype="f4")
        self.lut_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.small = None       # (framebuffer, texture, size) of a march below full resolution
        self.state = None
        self.fields = []
        self.bounds = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        self.shocks = []

    def _write(self, name: str, data: bytes) -> None:
        """Set a uniform from raw floats; one the shader compiler dropped is skipped, an array it shortened cut to size."""
        u = self.u[name]
        if u is not None:
            u.write(data[:u.array_length * u.dimension * 4])

    def _set(self, name: str, value) -> None:
        u = self.u[name]
        if u is not None:
            u.value = value

    def _load_field(self, plume) -> None:
        """Load a plume (the plume API's result) into the textures, once."""
        if self.field is plume:
            return
        self.field = plume
        cells = plume.frames
        if isinstance(cells, str):
            cells = base64.b64decode(cells)
        ctx = self.ctx
        self.field_tex.release()
        self.field_tex = ctx.texture3d((plume.nx, plume.nr, plume.layers), 2, bytes(cells), alignment=1)
        self.field_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.field_tex.repeat_x = self.field_tex.repeat_y = self.field_tex.repeat_z = False
        xe, re = plume.x_edges, plume.r_edges
        lut = np.concatenate([cell_map(xe, xe[0], xe[-1]), cell_map(re, 0.0, re[-1])])
        self.lut_tex.write(lut.tobytes())

    def set(self, state) -> bool:
        """Take the effects state of one frame. Returns True if there is anything to draw.

        All optional:
          plume: the plume API's result, and fields: [{inverse, frame, scale, density, temperature, origin, seed, bound}]
            (inverse: world -> the field's frame; bound: [x, y, z, r] world sphere holding it)
          smoke: [{origin, dir, reach, radius, extinction, rise, age, group, seed, trail}]
          gas: {x0, x1, temps, boreR, caseR, neckX}      (in the rifle's frame; temps along x0..x1, K)
          gunModel: the rifle's model matrix (recoil and pitch)
          shocks: [{tip, tanMach, length, calibre, reach, strength}] Mach cones of projectiles flying along +x
          light: {position, color, range} of the flash, which lights the smoke; time: s since the latest exit
        """
        self.state = state
        groups = [[], []]
        fields = list(state.fields or [])[:MAX_FIELD] if state.plume is not None else []
        for f in fields:
            groups[0].append(f.bound)
        for s in list(state.smoke or [])[:MAX_SMOKE]:
            c = [s.origin[k] + s.dir[k] * s.reach / 2 + (s.rise if k == 1 else 0) for k in range(3)]
            groups[int(s.group)].append([*c, s.reach / 2 + s.radius * 2.2])
        self.fields = fields
        self.bounds = [enclose(g) for g in groups]
        self.shocks = list(state.shocks or [])[:MAX_SHOCK]
        return any(b[3] > 0 for b in self.bounds) or state.gas is not None or len(self.shocks) > 0

    def _small_target(self, size):
        if self.small is None or self.small[2] != size:
            if self.small is not None:
                self.small[0].release()
                self.small[1].release()
            tex = self.ctx.texture(size, 4)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            self.small = (self.ctx.framebuffer([tex]), tex, size)
        return self.small

    def draw(self, target, view_proj, eye, clip_plane) -> None:
        """Draw over the target's resolved picture, which is the bound framebuffer."""
        s = self.state
        ctx = self.ctx
        full = target.size
        scale = self.scale
        small = None
        if scale < 1.0:
            small = self._small_target((max(1, int(full[0] * scale)), max(1, int(full[1] * scale))))
            small[0].use()
            small[0].clear(0.0, 0.0, 0.0, 0.0)
            ctx.enable_only(moderngl.NOTHING)
            size = small[2]
        else:
            ctx.enable_only(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            size = full

        if s.plume is not None:
            self._load_field(s.plume)
        target.depth.use(location=0)
        self._set("u_depth", 0)
        self.field_tex.use(location=1)
        self._set("u_field", 1)
        self.lut_tex.use(location=2)
        self._set("u_lut", 2)
        self._write("u_invViewProj", np.asarray(invert(view_proj), dtype="f4").tobytes())
        self._set("u_eye", tuple(float(v) for v in eye))
        self._set("u_resolution", (float(size[0]), float(size[1])))
        self._write("u_bound", _floats([v for b in self.bounds for v in b], 8))
        self._write("u_clipPlane", _floats(list(clip_plane) if clip_plane is not None else [], 4))
        self._set("u_time", float(s.time or 0.0))

        fields, P = self.fields, s.plume
        self._set("u_fieldCount", len(fields))
        if P is not None:
            self._write("u_fieldGrid", _floats([P.x_edges[0], P.x_edges[-1], P.r_edges[-1], 0.0], 4))
            self._set("u_fieldCells", (float(P.nx), float(P.nr)))
        self._write("u_fieldInv", _floats([v for f in fields for v in f.inverse], 16 * MAX_FIELD))
        self._write("u_fieldA", _floats([v for f in fields for v in (f.frame, f.scale, f.density, f.temperature)], 4 * MAX_FIELD))
        self._write("u_fieldB", _floats([v for f in fields for v in (f.origin, f.seed, 1 if f.smoke is None else f.smoke, 0)], 4 * MAX_FIELD))

        smoke = list(s.smoke or [])[:MAX_SMOKE]
        self._set("u_smokeCount", len(smoke))
        self._write("u_smokeOrigin", _floats([v for p in smoke for v in p.origin], 3 * MAX_SMOKE))
        self._write("u_smokeDir", _floats([v for p in smoke for v in p.dir], 3 * MAX_SMOKE))
        self._write("u_smokeShape", _floats([v for p in smoke for v in (p.reach, p.radius, p.extinction, p.rise)], 4 * MAX_SMOKE))
        self._write("u_smokeMisc", _floats([v for p in smoke for v in (p.age, p.group, p.seed, p.trail)], 4 * MAX_SMOKE))

        g = s.gas
        self._set("u_gas", (float(g.x0), float(g.x1), 1.0, float(g.boreR)) if g is not None else (0.0, 0.0, 0.0, 1.0))
        self._set("u_gasCase", (float(g.caseR), float(g.neckX)) if g is not None else (1.0, 0.0))
        self._write("u_boreT", _floats(list(g.temps), BORE_POINTS) if g is not None else np.full(BORE_POINTS, 300.0, "f4").tobytes())
        self._write("u_gunInv", np.asarray(invert(s.gunModel) if s.gunModel is not None else identity(), dtype="f4").tobytes())

        shocks = self.shocks
        self._set("u_shockCount", len(shocks))
        self._write("u_shockA", _floats([v for c in shocks for v in (*c.tip, c.tanMach)], 4 * MAX_SHOCK))
        self._write("u_shockB", _floats([v for c in shocks for v in (c.length, c.calibre, c.reach, c.strength)], 4 * MAX_SHOCK))

        light = s.light
        self._set("u_lightPos", tuple(float(v) for v in light.position) if light is not None else (0.0, 0.0, 0.0))
        self._set("u_lightColor", tuple(float(v) for v in light.color) if light is not None else (0.0, 0.0, 0.0))
        self._set("u_lightRange", float(light.range) if light is not None else 1.0)

        self.vao.render(moderngl.TRIANGLES, vertices=3)

        if small is not None:
            target.picture.use()
            ctx.enable_only(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            small[1].use(location=0)
            self.blit_program["u_image"].value = 0
            self.blit.render(moderngl.TRIANGLES, vertices=3)
        ctx.enable_only(moderngl.NOTHING)
