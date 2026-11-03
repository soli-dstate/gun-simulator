"""The ballistic gel block: a volume ray-marched over the picture, tinting what's behind it and adding its own light."""

from __future__ import annotations

import re

import moderngl
import numpy as np

from ..scene.terminal_view import GEL_FS, GEL_VS


def _desktop(src: str) -> str:
    src = src.replace("#version 300 es", "#version 330")
    return re.sub(r"^precision \w+ \w+;\n", "", src, flags=re.M)


class GelVolume:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=_desktop(GEL_VS), fragment_shader=_desktop(GEL_FS))
        self.vao = ctx.vertex_array(self.program, [])
        self.track = None
        self._track_data = None

    def _set(self, name: str, value) -> None:
        u = self.program.get(name, None)
        if u is not None:
            u.value = value

    def set_track(self, data, size: tuple) -> None:
        """By depth: temporary cavity's widest radius, channel radius (mm), ms it got there, ms it lasts."""
        if data is self._track_data:
            return
        self._track_data = data
        if self.track is None or self.track.size != tuple(size):
            if self.track is not None:
                self.track.release()
            self.track = self.ctx.texture(tuple(size), 4, dtype="f2")
            self.track.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.track.repeat_x = self.track.repeat_y = False
        self.track.write(np.asarray(data, dtype=np.float16).tobytes())

    def draw(self, target, view_proj, eye, gel) -> None:
        """Over the target's resolved picture, which is the bound framebuffer."""
        self.set_track(gel.track, gel.trackSize)
        ctx = self.ctx
        inverse = np.linalg.inv(np.asarray(view_proj, dtype=np.float64).reshape(4, 4).T).T
        u = self.program.get("u_invViewProj", None)
        if u is not None:
            u.write(inverse.astype("f4").tobytes())
        self._set("u_eye", tuple(float(v) for v in eye))
        self._set("u_resolution", tuple(float(v) for v in target.size))
        values = gel.uniforms
        for name in ("u_boxMin", "u_boxMax"):
            self._set(name, tuple(float(v) for v in values[name]))
        self._set("u_len", float(values["u_len"]))
        self._set("u_time", float(values["u_time"]))
        self._set("u_depth", 0)
        self._set("u_track", 1)
        target.depth.use(0)
        self.track.use(1)
        ctx.enable_only(moderngl.BLEND)
        # What is behind is tinted by what the gel lets through, then the gel's own light is added.
        ctx.blend_func = (moderngl.ZERO, moderngl.SRC_COLOR)
        self._set("u_pass", 0)
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self._set("u_pass", 1)
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        ctx.enable_only(moderngl.NOTHING)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
