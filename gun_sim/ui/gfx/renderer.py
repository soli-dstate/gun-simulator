"""OpenGL renderer of the 3D views: one physically based shader, meshes, a section cut, a point light, overlays.

Scene code never touches OpenGL. It hands over a camera and a list of items (mesh, model matrix, material, clip), and
this module uploads what it hasn't seen yet, draws the items of one mesh and material in a single instanced call, and
leaves the picture in a texture for the UI to show.

Section cut: fragments on the far side of a plane are discarded. Meshes are closed solids wound counter-clockwise from
outside, so any back face that shows through the cut is the inside of solid material and is drawn flat in the section
colour, which reads as a cut face.

Volume effects need the scene's depth. The multisampled depth is resolved into a texture for them, and they are drawn
on the resolved picture, so the ray march runs once per pixel however many samples the meshes use.
"""

from __future__ import annotations

from collections import deque

import moderngl
import numpy as np

from ..scene.mat4 import multiply
from .shaders import BACKGROUND_FS, BACKGROUND_VS, MESH_FS, MESH_VS, TEXTURED_FS, TEXTURED_VS

NO_GLOW = (0.0, 0.0, 0.0)
NO_CLIP = (0.0, 0.0, 0.0, 0.0)
MAT4 = 64   # bytes


class _GpuMesh:
    """A mesh's buffers on the GPU. When the mesh goes, its buffers are queued for the GL thread to free."""

    __slots__ = ("vao", "buffers", "instances", "capacity", "count", "trash")

    def __init__(self, vao, buffers, instances, count, trash):
        self.vao = vao
        self.buffers = buffers
        self.instances = instances
        self.capacity = MAT4
        self.count = count
        self.trash = trash

    def __del__(self):
        self.trash.append((self.vao, self.instances, *self.buffers))


class _GpuPictures:
    """A textured material's textures, freed the same way."""

    __slots__ = ("textures", "trash")

    def __init__(self, textures, trash):
        self.textures = textures
        self.trash = trash

    def __del__(self):
        self.trash.append(tuple(self.textures.values()))


# What a material without a picture of its own has: white, or flat.
BLANK = {"color": b"\xff\xff\xff\xff", "surface": b"\xff\xff\xff\xff", "normal": b"\x80\x80\xff\xff"}
UNIFORMS = ("u_viewProj", "u_eye", "u_color", "u_metallic", "u_roughness", "u_clipPlane", "u_sectionColor",
            "u_pointPos", "u_pointColor", "u_pointRange", "u_emissive", "u_cutout")


class Target:
    """What a view draws into: multisampled colour and depth, resolved into textures for the UI and the effects."""

    def __init__(self, ctx: moderngl.Context, samples: int = 4):
        self.ctx = ctx
        self.samples = samples
        self.size = (0, 0)
        self._objects = []
        self.msaa = self.resolved = self.picture = self.color = self.depth = None

    def ensure(self, width: int, height: int) -> None:
        size = (max(1, int(width)), max(1, int(height)))
        if size == self.size:
            return
        self.release()
        ctx, samples = self.ctx, self.samples
        self.size = size
        ms_color = ctx.renderbuffer(size, 4, samples=samples)
        ms_depth = ctx.depth_renderbuffer(size, samples=samples)
        self.color = ctx.texture(size, 4)
        self.color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.color.repeat_x = self.color.repeat_y = False
        self.depth = ctx.depth_texture(size)
        self.depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth.repeat_x = self.depth.repeat_y = False
        self.depth.compare_func = ""
        self.msaa = ctx.framebuffer([ms_color], ms_depth)
        self.resolved = ctx.framebuffer([self.color], self.depth)   # the blit's target
        self.picture = ctx.framebuffer([self.color])                # draws on the picture while reading its depth
        self._objects = [self.msaa, self.resolved, self.picture, ms_color, ms_depth, self.color, self.depth]

    def release(self) -> None:
        for o in self._objects:
            o.release()
        self._objects = []
        self.size = (0, 0)

    @property
    def glo(self) -> int:
        return self.color.glo


class Renderer:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.trash = deque()
        self.program = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.u = {name: self.program.get(name, None) for name in UNIFORMS}
        self.textured = ctx.program(vertex_shader=TEXTURED_VS, fragment_shader=TEXTURED_FS)
        self.tu = {name: self.textured.get(name, None) for name in UNIFORMS}
        for unit, kind in enumerate(BLANK):
            self.textured[f"u_{kind}Map"].value = unit
        self.backdrop = ctx.vertex_array(ctx.program(vertex_shader=BACKGROUND_VS, fragment_shader=BACKGROUND_FS), [])
        self.stats = {"batches": 0, "items": 0, "triangles": 0}

    def gpu_mesh(self, mesh) -> _GpuMesh:
        """The mesh's buffers, uploading them the first time it is seen."""
        gpu = mesh.gpu
        if gpu is not None:
            return gpu
        ctx = self.ctx
        vbo = ctx.buffer(mesh.positions.tobytes())
        nbo = ctx.buffer(mesh.normals.tobytes())
        ibo = ctx.buffer(mesh.indices.tobytes())
        instances = ctx.buffer(reserve=MAT4, dynamic=True)
        layout = [(vbo, "3f", "a_position"), (nbo, "3f", "a_normal"), (instances, "16f/i", "a_model")]
        program = self.program
        buffers = [vbo, nbo, ibo]
        if getattr(mesh, "uvs", None) is not None:
            program = self.textured
            ubo, tbo = ctx.buffer(mesh.uvs.tobytes()), ctx.buffer(mesh.tangents.tobytes())
            layout += [(ubo, "2f", "a_uv"), (tbo, "4f", "a_tangent")]
            buffers += [ubo, tbo]
        vao = ctx.vertex_array(program, layout, index_buffer=ibo, index_element_size=4)
        gpu = mesh.gpu = _GpuMesh(vao, buffers, instances, mesh.indices.size, self.trash)
        return gpu

    def gpu_pictures(self, material) -> dict:
        """A textured material's textures, uploading them the first time it is seen."""
        if material.gpu is None:
            textures = {}
            for kind, blank in BLANK.items():
                w, h, data = material.images.get(kind, (1, 1, blank))
                t = textures[kind] = self.ctx.texture((w, h), 4, data)
                t.build_mipmaps()
                t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                t.anisotropy = 8.0
            material.images = {}        # the GPU has them now
            material.gpu = _GpuPictures(textures, self.trash)
        return material.gpu.textures

    def _empty_trash(self) -> None:
        while self.trash:
            for o in self.trash.popleft():
                o.release()

    @staticmethod
    def _batches(items) -> list:
        """Items of one mesh, material and clip, in the order they first appear."""
        batches = {}
        for mesh, model, material, clip in items:
            if not mesh.indices.size:
                continue
            key = (id(mesh), id(material), clip)
            batch = batches.get(key)
            if batch is None:
                batches[key] = (mesh, material, clip, [model])
            else:
                batch[3].append(model)
        return list(batches.values())

    def _draw(self, batches, clip_plane) -> None:
        clip_on = clip_plane if clip_plane is not None else NO_CLIP
        triangles = 0
        count = 0
        for mesh, material, clip, models in batches:
            gpu = self.gpu_mesh(mesh)
            data = np.array(models, dtype="f4").tobytes()
            if len(data) > gpu.capacity:
                gpu.capacity = len(data) * 2
                gpu.instances.orphan(gpu.capacity)
            else:
                gpu.instances.orphan()      # a fresh buffer each time, so the driver never has to wait for the last draw
            gpu.instances.write(data)
            u = self.u
            if getattr(mesh, "uvs", None) is not None:
                u = self.tu
                u["u_cutout"].value = material.cutout
                for unit, texture in enumerate(self.gpu_pictures(material).values()):
                    texture.use(unit)
            u["u_clipPlane"].value = tuple(clip_on) if clip else NO_CLIP
            u["u_color"].value = tuple(material.color)
            u["u_metallic"].value = material.metallic
            u["u_roughness"].value = material.roughness
            u["u_sectionColor"].value = tuple(material.section)
            u["u_emissive"].value = tuple(material.emissive) if material.emissive is not None else NO_GLOW
            gpu.vao.render(moderngl.TRIANGLES, instances=len(models))
            triangles += gpu.count // 3 * len(models)
            count += len(models)
        self.stats = {"batches": len(batches), "items": count, "triangles": triangles}

    def render(self, target: Target, camera, items, clip_plane=None, point_light=None, overlay=None) -> None:
        """Draw a frame into target, then leave the window's framebuffer bound for the UI.

        camera has view, proj and eye; items are (mesh, model, material, clip) tuples; clip_plane is [nx, ny, nz, d] or
        None; point_light has position, color and range. overlay(target, view_proj) runs last, on the resolved picture.
        """
        self._empty_trash()
        ctx = self.ctx
        view_proj = multiply(camera.proj, camera.view)
        target.msaa.use()
        ctx.enable_only(moderngl.NOTHING)
        ctx.depth_mask = True
        target.msaa.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self.backdrop.render(moderngl.TRIANGLES, vertices=3)

        ctx.enable_only(moderngl.DEPTH_TEST)
        ctx.depth_func = "<"
        for u in (self.u, self.tu):
            u["u_viewProj"].write(np.asarray(view_proj, dtype="f4").tobytes())
            u["u_eye"].value = tuple(float(v) for v in camera.eye)
            u["u_pointPos"].value = tuple(point_light.position) if point_light else NO_GLOW
            u["u_pointColor"].value = tuple(point_light.color) if point_light else NO_GLOW
            u["u_pointRange"].value = point_light.range if point_light else 0.0
        self._draw(self._batches(items), clip_plane)

        ctx.copy_framebuffer(target.resolved, target.msaa)
        if overlay is not None:
            target.picture.use()
            overlay(target, view_proj)
        ctx.enable_only(moderngl.NOTHING)
        ctx.screen.use()
