"""A gun's own 3D model (.glb) in place of the procedural one, its parts moved as the simulation moves them.

The file's nodes are sorted into parts by their names (PARTS below): a node that matches nothing goes with its parent, and
what matches nowhere is fixed to the gun. So a model made of one piece still works, it just recoils as a whole.

The model is lined up by its barrel and its bolt: the bore is the barrel's axis, the closed bolt's face is x = 0 and the
barrel's front end is the simulated muzzle. A file beside the model, <model>.rig.toml, can say better. Everything in it is
optional, and lengths are in the model's own units unless they say mm:

    forward = "+x"          # the axes of the file that point to the muzzle and up
    up = "+y"
    scale = 100.0           # mm per unit
    bolt_face = 0.33        # how far forward the face of the closed bolt is
    bore = [0.834, 0.0]     # the bore's height, and how far right it is
    striker_throw = 50.0    # mm the striker is held back when cocked
    trigger_angle = 11.0    # degrees the trigger turns
    [parts]                 # a node's name = the part it belongs to (a name in PARTS, "fixed" or "hidden")
    some_node = "carrier"

Only what the glTF 2.0 core has is read: triangles, one set of texture coordinates, and metal/roughness materials.
"""

from __future__ import annotations

import io
import json
import math
import re
import struct
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .jsobj import clamp, smooth
from .lathe import Mesh
from .materials import Material
from .mat4 import chain, rotation_x, rotation_z, translation

# What a node is, by its name: the first that matches. Names are compared in lower case.
PARTS = (
    ("hidden", r"^(bullet|cartridge|round|ammo|shell|casing)"),
    ("striker_spring", r"^(action|striker|hammer|main)_?spring(?!_?base)"),
    ("striker", r"^(action|striker)_?spring_?base_?02|^(striker|hammer)(?!.*spring)"),
    ("recoil_spring", r"^(recoil+|return|buffer)_?spring(?!_?base)"),
    ("carrier", r"^(recoil+)_?spring_?base_?02|carrier|piston|^slide(?!.*(stop|release|catch))|charging_?handle|op_?rod"),
    ("bolt", r"^bolt(?!.*(catch|stop|release|handle))"),
    ("magazine_latch", r"^mag(azine)?_?(latch|catch|release)(?!.*pin)"),
    ("fixed", r"^mag(azine)?_?(latch|catch|release).*pin|^magwell|trigger_?(guard|spring|pin)"),
    ("magazine", r"^mag(azine)?"),
    ("trigger", r"^trigger(_?0?1)?(_low|_high)?$"),
    ("fixed", r"^(barrel|silencer|suppressor|stock|grip|handguard|receiver|reciever|gunbase|trigger)|spring_?base"),
)
PART_NAMES = {name for name, _ in PARTS}
SPRINGS = ("recoil_spring", "striker_spring")
TEXTURE = 2048          # texels across, at most: a 4K set of these would fill a laptop's video memory
MAX_BYTES = 1 << 30
STRIKER_FALL = 0.003    # s (simulated) the striker takes to fall
TRIGGER_HOLD = 0.06     # s (simulated) the trigger is held after the last shot
SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
NUMBERS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


class ModelError(ValueError):
    pass


class TexturedMaterial(Material):
    """A material with pictures for its colour, its roughness and metal, and its relief."""

    __slots__ = ("images", "cutout", "gpu", "__weakref__")

    def __init__(self, images: dict, factors: dict, cutout: bool):
        super().__init__(factors["color"], factors["metallic"], factors["roughness"], (0.10, 0.10, 0.11), factors["emissive"])
        self.images = images        # "color", "surface", "normal": (width, height, RGBA bytes); given up once on the GPU
        self.cutout = cutout
        self.gpu = None             # set by the renderer


class TexturedMesh(Mesh):
    __slots__ = ("uvs", "tangents")

    def __init__(self, positions, normals, indices, uvs, tangents):
        super().__init__(positions, normals, indices)
        self.uvs = np.asarray(uvs, dtype=np.float32)
        self.tangents = np.asarray(tangents, dtype=np.float32)


# ---- reading the file ----

def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    m = np.eye(4)
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get("scale", (1, 1, 1)))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


class _Glb:
    def __init__(self, path: Path):
        if path.stat().st_size > MAX_BYTES:
            raise ModelError("the model is over 1 GB")
        data = path.read_bytes()
        if len(data) < 20 or data[:4] != b"glTF":
            raise ModelError("not a .glb file (in Blender: File > Export > glTF 2.0, format glTF Binary)")
        if struct.unpack_from("<I", data, 4)[0] != 2:
            raise ModelError("only glTF version 2 can be read")
        self.json, self.bin = None, b""
        at = 12
        while at + 8 <= len(data):
            size, kind = struct.unpack_from("<II", data, at)
            chunk = memoryview(data)[at + 8:at + 8 + size]
            if kind == 0x4E4F534A:
                self.json = json.loads(bytes(chunk))
            elif kind == 0x004E4942:
                self.bin = chunk
            at += 8 + size
        if self.json is None:
            raise ModelError("the file has no scene in it")
        needs = [e for e in self.json.get("extensionsRequired", ()) if e != "KHR_texture_transform"]
        if needs:
            raise ModelError(f"it's compressed in a way that can't be read ({', '.join(needs)}); export it without compression")

    def view(self, index: int) -> tuple:
        v = self.json["bufferViews"][index]
        start = v.get("byteOffset", 0)
        return self.bin[start:start + v["byteLength"]], v.get("byteStride", 0)

    def array(self, index: int) -> np.ndarray:
        a = self.json["accessors"][index]
        if "sparse" in a or "bufferView" not in a:
            raise ModelError("it has sparse data, which can't be read")
        kind, width, n = np.dtype(NUMBERS[a["componentType"]]), SIZES[a["type"]], a["count"]
        raw, stride = self.view(a["bufferView"])
        size = kind.itemsize * width
        stride = stride or size
        start = a.get("byteOffset", 0)
        if n and start + stride * (n - 1) + size > len(raw):
            raise ModelError("the file is cut short")
        rows = np.ndarray((n, width), kind, raw, start, (stride, kind.itemsize)).copy()
        if a.get("normalized") and kind.kind == "u":
            rows = rows.astype(np.float32) / np.iinfo(kind).max
        return rows


def _picture(glb: _Glb, texture: int) -> tuple:
    from PIL import Image
    image = glb.json["images"][glb.json["textures"][texture]["source"]]
    if "bufferView" not in image:
        raise ModelError("its pictures are in separate files; export it as one .glb")
    with Image.open(io.BytesIO(bytes(glb.view(image["bufferView"])[0]))) as im:
        im = im.convert("RGBA")
        k = math.ceil(max(im.size) / TEXTURE)
        if k > 1:
            im = im.reduce(k)
        return im.width, im.height, im.tobytes()


def _materials(glb: _Glb) -> list:
    wanted = {}
    rows = []
    for m in glb.json.get("materials", ()):
        pbr = m.get("pbrMetallicRoughness", {})
        maps = {"color": pbr.get("baseColorTexture"), "surface": pbr.get("metallicRoughnessTexture"), "normal": m.get("normalTexture")}
        maps = {k: v["index"] for k, v in maps.items() if v}
        wanted.update(dict.fromkeys(maps.values()))
        rows.append((maps, {"color": tuple(pbr.get("baseColorFactor", (1, 1, 1, 1)))[:3], "metallic": pbr.get("metallicFactor", 1.0),
                            "roughness": pbr.get("roughnessFactor", 1.0), "emissive": tuple(m.get("emissiveFactor", (0, 0, 0)))},
                     m.get("alphaMode", "OPAQUE") != "OPAQUE"))
    with ThreadPoolExecutor(4) as pool:
        pictures = dict(zip(wanted, pool.map(lambda i: _picture(glb, i), wanted)))
    return [TexturedMaterial({k: pictures[i] for k, i in maps.items()}, factors, cutout) for maps, factors, cutout in rows]


def part_of(name: str) -> str | None:
    name = name.lower()
    return next((part for part, pattern in PARTS if re.search(pattern, name)), None)


def _axis(text: str) -> np.ndarray:
    if not re.fullmatch(r"[+-][xyz]", text):
        raise ModelError(f"{text!r} isn't an axis: use +x, -x, +y, -y, +z or -z")
    v = np.zeros(3)
    v["xyz".index(text[1])] = 1 if text[0] == "+" else -1
    return v


class CustomModel:
    """A model as read: {part: [(mesh, material)]} in the file's units, x to the muzzle and y up."""

    def __init__(self, path: str | Path):
        path = Path(path)
        glb = _Glb(path)
        rig_path = path.with_suffix(".rig.toml")
        rig = self.rig = tomllib.loads(rig_path.read_text(encoding="utf8")) if rig_path.is_file() else {}
        named = {k.lower(): v for k, v in rig.get("parts", {}).items()}
        for v in named.values():
            if v not in PART_NAMES:
                raise ModelError(f"{rig_path.name}: there's no part called {v!r}")
        forward, up = _axis(rig.get("forward", "+x")), _axis(rig.get("up", "+y"))
        if abs(forward @ up) > 0:
            raise ModelError(f"{rig_path.name}: forward and up have to be different axes")
        turn = np.eye(4)
        turn[:3, :3] = np.stack((forward, up, np.cross(forward, up)))

        nodes = glb.json.get("nodes", [])
        materials = _materials(glb) or []
        plain = TexturedMaterial({}, {"color": (0.1, 0.1, 0.11), "metallic": 0.6, "roughness": 0.5, "emissive": (0, 0, 0)}, False)
        pieces: dict[str, dict] = {}        # part: {material's index: [arrays]}
        self.boxes: dict[str, np.ndarray] = {}      # node or part: its lowest and highest corner
        self.pivots: dict[str, np.ndarray] = {}     # part: the origin of its first node, which its maker turned it about
        triangles = 0

        def box(name, p):
            lo, hi = p.min(axis=0), p.max(axis=0)
            have = self.boxes.get(name)
            self.boxes[name] = np.stack((lo, hi)) if have is None else np.stack((np.minimum(have[0], lo), np.maximum(have[1], hi)))

        scene = glb.json.get("scenes", [{}])[glb.json.get("scene", 0)]
        stack = [(i, turn, "fixed", "", 0) for i in reversed(scene.get("nodes", []))]
        while stack:
            i, parent, part, owner, depth = stack.pop()
            if depth > 200:
                raise ModelError("its parts are nested in a circle")
            node = nodes[i]
            name = str(node.get("name", "")).lower()
            at = parent @ _node_matrix(node)
            found = named.get(name) or part_of(name)
            if found and "mesh" not in node:        # a mesh's own name repeats its node's, with its material's after it
                part, owner = found, name
                self.pivots.setdefault(part, at[:3, 3])
            elif found and part == "fixed" and not owner:
                part, owner = found, name
                self.pivots.setdefault(part, at[:3, 3])
            stack.extend((c, at, part, owner, depth + 1) for c in reversed(node.get("children", [])))
            if "mesh" not in node or part == "hidden":
                continue
            flip = np.linalg.det(at[:3, :3]) < 0
            turned = at[:3, :3]
            for prim in glb.json["meshes"][node["mesh"]]["primitives"]:
                attrs = prim["attributes"]
                if prim.get("mode", 4) != 4 or "POSITION" not in attrs:
                    continue
                p = glb.array(attrs["POSITION"]) @ turned.T + at[:3, 3]
                n = len(p)
                idx = glb.array(prim["indices"]).ravel().astype(np.uint32) if "indices" in prim else np.arange(n, dtype=np.uint32)
                idx = idx[: len(idx) // 3 * 3]
                if not len(idx):
                    continue
                if int(idx.max()) >= n:
                    raise ModelError("the file is damaged")
                if flip:
                    idx = idx.reshape(-1, 3)[:, ::-1].ravel()
                if "NORMAL" in attrs:
                    nor = glb.array(attrs["NORMAL"]) @ np.linalg.inv(turned)
                else:
                    t = p[idx.reshape(-1, 3)]
                    face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    nor = np.zeros_like(p)
                    np.add.at(nor, idx, np.repeat(face, 3, axis=0))
                nor = nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)
                uv = glb.array(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else np.zeros((n, 2))
                tan = np.zeros((n, 4))
                if "TANGENT" in attrs:
                    tan = glb.array(attrs["TANGENT"]).astype(np.float64)
                    tan[:, :3] = tan[:, :3] @ turned.T
                    if flip:
                        tan[:, 3] *= -1
                pieces.setdefault(part, {}).setdefault(prim.get("material", -1), []).append((p, nor, idx, uv, tan))
                box(part, p)
                box("", p)
                if owner:
                    box(owner, p)
                triangles += len(idx) // 3
        if not pieces:
            raise ModelError("there's nothing to draw in it")
        self.triangles = triangles
        self.parts: dict[str, list] = {}
        for part, by_material in pieces.items():
            for k, arrays in by_material.items():
                starts = np.cumsum([0] + [len(a[0]) for a in arrays[:-1]])
                mesh = TexturedMesh(*(np.concatenate([a[j] for a in arrays]).ravel() for j in (0, 1)),
                                    np.concatenate([a[2] + s for a, s in zip(arrays, starts)]),
                                    *(np.concatenate([a[j] for a in arrays]).ravel() for j in (3, 4)))
                self.parts.setdefault(part, []).append((mesh, materials[k] if 0 <= k < len(materials) else plain))
        extras = (glb.json.get("asset") or {}).get("extras")
        extras = extras if isinstance(extras, dict) else {}
        plain_text = lambda key: re.sub(r"\s*\(?https?://\S+", "", str(extras.get(key, "")))[:80].strip()
        self.credit = ", ".join(filter(None, (plain_text("title"), plain_text("author") and f"by {plain_text('author')}", plain_text("license"))))

    @property
    def moving(self) -> list[str]:
        return [p for p in self.parts if p != "fixed"]

    # ---- lining it up ----

    def place(self, layout) -> None:
        """Lines the model up with a gun's layout (build_rifle's), in mm."""
        rig = self.rig
        barrel = next((b for n, b in self.boxes.items() if n.startswith("barrel")), None)
        bolt = self.boxes.get("bolt")
        whole = self.boxes[""]
        face = rig.get("bolt_face", bolt[1][0] if bolt is not None else barrel[0][0] if barrel is not None else None)
        scale = rig.get("scale")
        if scale is None:
            if barrel is not None and barrel[1][0] > face:
                scale = layout.muzzleX / (barrel[1][0] - face)
            else:
                scale = (layout.flashX - min(layout.buttX, layout.boltRear)) / max(whole[1][0] - whole[0][0], 1e-9)
        if not (math.isfinite(scale) and scale > 0):
            raise ModelError("the scale has to be above 0")
        if face is None:
            face = whole[1][0] - layout.flashX / scale
        middle = (barrel[0] + barrel[1]) / 2 if barrel is not None else (whole[0] + whole[1]) / 2
        height, right = rig.get("bore", (middle[1], middle[2]))
        self.scale = scale
        self.offset = np.array([-face, -height, -right]) * scale
        m = translation(*self.offset)
        m[0] = m[5] = m[10] = scale
        self.at = m

    def point(self, p) -> np.ndarray:
        return np.asarray(p) * self.scale + self.offset

    def span(self, part: str) -> tuple:
        b = self.boxes[part]
        return tuple(float(self.point(c)[0]) for c in b)

    @property
    def rear(self) -> float:
        return self.span("")[0]

    @property
    def front(self) -> float:
        return self.span("")[1]

    # ---- moving it ----

    def striker_back(self, view, travel: float) -> float:
        """How far back (mm) the striker is: cocked until the trigger is pulled, then forward, then pushed back by the
        carrier and held by the sear until the next shot."""
        throw = float(self.rig.get("striker_throw", 25.0))
        a = view._action
        if view.shot is None or view.T < view.pin_fall or a is None or not view._auto or view.shot.cycled:
            return max(throw * (1 - view.pin), travel)
        t = view.tSim
        times = list(view._shot_times)
        k = view._shot_at(t)
        bolt = np.asarray(a.bolt) * 1e3
        clock = np.asarray(a.time)
        been = bolt[(clock >= times[k - 1]) & (clock <= t)]
        if not len(been) or been.max() < throw:
            return travel
        held = throw
        if k < len(times):
            held *= clamp((times[k] - t) / STRIKER_FALL, 0, 1)
        return max(held, travel)

    def trigger_pull(self, view) -> float:
        """0 let go, 1 pulled."""
        if view.shot is None:
            return 0.0
        if view.T < view.pin_fall:
            return smooth(view.T / 0.05)
        times = view._shot_times
        return 1.0 - smooth((view.tSim - times[-1] - TRIGGER_HOLD) / 0.03)

    def _squeezed(self, part: str, by: float) -> np.ndarray:
        """A spring whose front end is pushed back `by` mm, its rear end staying put."""
        x0, x1 = self.span(part)
        k = max(0.05, 1 - by / max(x1 - x0, 1e-6))
        m = translation(x0 * (1 - k), 0, 0)
        m[0] = k
        return m

    def _turned(self, part: str, angle: float) -> np.ndarray:
        x, y, z = self.point(self.pivots[part])
        return chain(translation(x, y, z), rotation_z(angle), translation(-x, -y, -z))

    def items(self, view, pose, gun_at, mag_at) -> list:
        """What to draw for a FiringRange's moment: (mesh, model, material, clip) tuples."""
        back = pose.carrier
        striker = self.striker_back(view, back)
        slid = lambda by: translation(-by, 0, 0)
        reload = view.reload
        latch = 0.0
        if reload is not None and reload.t is not None:
            latch = smooth(reload.t / 0.06) * (1 - smooth((reload.t - 0.3) / 0.15))
        moved = {
            "carrier": lambda: slid(back),
            "bolt": lambda: chain(slid(pose.travel), rotation_x(pose.angle)),
            "striker": lambda: slid(striker),
            "recoil_spring": lambda: self._squeezed("recoil_spring", back),
            "striker_spring": lambda: self._squeezed("striker_spring", striker),
            "trigger": lambda: self._turned("trigger", -math.radians(self.rig.get("trigger_angle", 11.0)) * self.trigger_pull(view)),
            "magazine_latch": lambda: self._turned("magazine_latch", math.radians(10.0) * latch),
        }
        out = []
        for part, meshes in self.parts.items():
            if part == "magazine":
                model = chain(mag_at, self.at)
            elif part in moved:
                model = chain(gun_at, moved[part](), self.at)
            else:
                model = chain(gun_at, self.at)
            # The bolt group stays whole in the cutaway, as the procedural one does.
            out += [(mesh, model, material, part in ("fixed", "magazine")) for mesh, material in meshes]
        return out


def find(name: str, *folders) -> Path | None:
    """A gun's appearance.model as a file: a full path, or one from any of the folders."""
    p = Path(name).expanduser()
    places = [p] if p.is_absolute() else [Path(f) / p for f in folders if f]
    return next((q for q in places if q.is_file()), None)
