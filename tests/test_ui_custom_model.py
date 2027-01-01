"""A gun's own 3D model: read, sorted into parts, lined up with the barrel, and moved as the simulation moves."""

import json
import struct

import numpy as np
import pytest

from gun_sim.ui import api
from gun_sim.ui.scene.custom_model import CustomModel, ModelError, find, part_of
from gun_sim.ui.scene.jsobj import wrap
from gun_sim.ui.scene.mat4 import apply
from gun_sim.ui.scene.range_view import FiringRange

# Each part as a box: its name, its low and high corners. One unit is 100 mm; the bolt's face is at x = 1, the bore at y = 2.
BOXES = {"barrel": ((1, 1.9, -0.1), (5, 2.1, 0.1)), "receiver": ((-2, 1, -0.3), (1, 2.5, 0.3)),
         "bolt_carrier": ((-1, 1.9, -0.1), (0.5, 2.3, 0.1)), "bolt": ((0, 1.9, -0.1), (1, 2.1, 0.1)),
         "trigger": ((-0.9, 0.9, -0.05), (-0.8, 1.2, 0.05)), "magazine": ((-0.3, -1, -0.1), (0.5, 1.5, 0.1)),
         "recoil_spring": ((-4, 2.2, -0.05), (-1, 2.3, 0.05)), "bullet": ((8, 0, 0), (9, 1, 1))}
TRIANGLES = np.array([0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3], "<u2")


def write_glb(path, turn=lambda p: p, **more):
    blob = TRIANGLES.tobytes()
    views, accessors = [{"buffer": 0, "byteLength": len(blob)}], [{"bufferView": 0, "componentType": 5123, "count": 36, "type": "SCALAR"}]
    nodes, meshes = [], []
    for name, (lo, hi) in BOXES.items():
        p = np.array([turn([(lo, hi)[i & 1][0], (lo, hi)[i >> 1 & 1][1], (lo, hi)[i >> 2 & 1][2]]) for i in range(8)], "<f4")
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": p.nbytes})
        blob += p.tobytes()
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "count": 8, "type": "VEC3"})
        meshes.append({"primitives": [{"attributes": {"POSITION": len(accessors) - 1}, "indices": 0}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    data = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}], **more}
    text = json.dumps(data).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path


@pytest.fixture(scope="module")
def gun():
    return api.list_presets()["ak74"]


@pytest.fixture
def view(gun, tmp_path):
    v = FiringRange()
    v.set_gun(wrap(gun))
    v.set_custom(CustomModel(write_glb(tmp_path / "gun.glb")))
    return v


def where(view, part, corner=1):
    """A corner of a part, as it is drawn now."""
    mesh = view.custom.parts[part][0][0]
    model = next(m for shape, m, *_ in view.scene(1.5).items if shape is mesh)
    return np.array(apply(model, view.custom.boxes[part][corner]))


def test_names_are_sorted_into_parts():
    assert [part_of(n) for n in ("bolt_carrier_low", "gas_piston_low", "bolt_low", "hammer_low", "magazine_low", "trigger01_low")] \
        == ["carrier", "carrier", "bolt", "striker", "magazine", "trigger"]
    assert [part_of(n) for n in ("recoill_spring", "recoill_spring_base02_low", "action_spring", "bullet_low")] \
        == ["recoil_spring", "carrier", "striker_spring", "hidden"]
    assert all(part_of(n) in (None, "fixed") for n in ("trigger_guard", "bolt_release", "recoill_spring_base01_low", "magazine_latch_pin_low"))


def test_it_lines_up_with_the_barrel(view):
    assert where(view, "bolt")[0] == pytest.approx(0, abs=1e-3)
    assert view.custom.point(view.custom.boxes["barrel"][1])[0] == pytest.approx(view.layout.muzzleX)
    assert "hidden" not in view.custom.parts and "bullet" not in view.custom.boxes


def test_a_rig_turns_a_model_that_faces_another_way(gun, tmp_path):
    path = write_glb(tmp_path / "turned.glb", turn=lambda p: (-p[2], -p[0], p[1]))     # muzzle to -y, up is z
    (tmp_path / "turned.rig.toml").write_text('forward = "-y"\nup = "+z"\n')
    model = CustomModel(path)
    for part, (lo, hi) in {"bolt": BOXES["bolt"], "magazine": BOXES["magazine"]}.items():
        assert np.allclose(model.boxes[part], (lo, hi), atol=1e-5)


def test_the_parts_move_with_the_shot(view, gun):
    before = {p: where(view, p) for p in ("carrier", "bolt", "fixed", "magazine", "trigger", "recoil_spring")}
    spring_rear = where(view, "recoil_spring", 0)
    result = wrap(api.simulate({"gun": gun, "models": ["lumped"]})["results"][0])
    action = result.action
    back = int(np.argmax(action.bolt))
    view._start_shot(result)
    view.frozen = True
    while view.tSim < action.time[back]:
        view._step(1 / 60)
    pose = view._bolt_pose()
    gun_back = where(view, "fixed")[0] - before["fixed"][0]
    moved = {p: where(view, p)[0] - before[p][0] - gun_back for p in before}
    assert pose.travel > 50
    assert moved["carrier"] == pytest.approx(-pose.carrier, abs=3)     # the gun's pitch as it recoils is in here too
    assert moved["recoil_spring"] == pytest.approx(-pose.carrier, abs=3)
    assert where(view, "recoil_spring", 0)[0] - spring_rear[0] - gun_back == pytest.approx(0, abs=3)
    assert abs(moved["magazine"]) < 3
    assert view.custom.trigger_pull(view) == 1


def test_the_magazine_comes_out_to_reload(view):
    before = where(view, "magazine")
    view.start_reload()
    for _ in range(25):
        view._step(1 / 60)
    assert where(view, "magazine")[1] < before[1] - 50
    while view.reload is not None:
        view._step(1 / 60)
    assert np.allclose(where(view, "magazine"), before)


def test_taking_it_away_brings_back_the_built_in_shapes(view):
    def steel():
        return any(mesh is view.meshes.steel for mesh, *_ in view.scene(1.5).items)
    assert not steel()
    view.set_custom(None)
    assert steel()


def test_files_that_cant_be_used_say_why(tmp_path):
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"solid not a model, but long enough to look at")
    with pytest.raises(ModelError, match="not a .glb"):
        CustomModel(bad)
    with pytest.raises(ModelError, match="without compression"):
        CustomModel(write_glb(tmp_path / "packed.glb", extensionsRequired=["KHR_draco_mesh_compression"]))


def test_the_setting_is_saved_and_found(gun, tmp_path):
    from gun_sim.ui.workspace import to_toml
    write_glb(tmp_path / "gun.glb")
    again = api.parse_toml(to_toml({**gun, "appearance": {**gun["appearance"], "model": "gun.glb"}}))
    assert again["appearance"]["model"] == "gun.glb"
    assert find("gun.glb", None, tmp_path) == tmp_path / "gun.glb"
    assert find("other.glb", tmp_path) is None
