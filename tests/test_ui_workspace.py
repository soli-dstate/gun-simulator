"""The gun being worked on: changes against its origin, undo, files, and getting the session back after a restart."""

import tomllib

import pytest

from gun_sim.config import Gun
from gun_sim.ui import fields
from gun_sim.ui.workspace import Settings, Workspace, preset_category, same, to_toml

TRAVEL = fields.BY_PATH["barrel.travel"]
CHARGE = fields.BY_PATH["propellant.charge_mass"]


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path)
    w.load_preset("example_rifle")
    return w


def test_the_pressure_tile_reads_against_a_recipes_maximum(ws):
    from types import SimpleNamespace

    from gun_sim.ui.panels.results_panel import ResultsPanel

    panel = ResultsPanel(SimpleNamespace(ws=ws))
    assert panel._pressure_limit(3e8) == ("", "")    # not from a recipe, so there's no one maximum to read against
    cart = ws.cartridge_info("556")
    limit = cart["max_pressure"]
    ws.recipe = ws.default_recipe("556")
    assert panel._pressure_limit(limit * 0.9) == ("90 % of NATO EPVAT", "")
    assert panel._pressure_limit(limit * 1.05)[1] == "warn"
    assert panel._pressure_limit(limit * 1.2)[1] == "bad"


def test_a_change_counts_against_the_origin(ws):
    start = ws.value(TRAVEL)
    assert not ws.is_changed(TRAVEL) and not ws.overrides()
    ws.set(TRAVEL, start * 0.9)
    assert ws.is_changed(TRAVEL) and TRAVEL in ws.overrides()
    assert ws.origin_value(TRAVEL) == start
    ws.reset_field(TRAVEL)
    assert ws.value(TRAVEL) == start and not ws.is_changed(TRAVEL)


def test_undo_and_redo(ws):
    start = ws.value(TRAVEL)
    assert ws.undo() is None
    ws.set(TRAVEL, 0.5)
    ws.commit("Shorter")
    ws.set(CHARGE, 0.002)
    ws.commit("Less powder")
    assert ws.undo_label == "Less powder"
    ws.undo()
    assert ws.value(CHARGE) != 0.002 and ws.value(TRAVEL) == 0.5
    assert ws.redo_label == "Less powder"
    ws.undo()
    assert ws.value(TRAVEL) == start
    ws.redo()
    assert ws.value(TRAVEL) == 0.5
    ws.set(TRAVEL, 0.45)        # a new change ends the redo chain
    ws.commit()
    assert ws.redo_label is None


def test_commit_without_a_change_adds_no_step(ws):
    ws.set(TRAVEL, ws.value(TRAVEL))
    ws.commit()
    assert ws.undo_label is None


def test_a_gun_file_round_trips(ws, tmp_path):
    ws.set(TRAVEL, 0.5)
    ws.commit()
    path = ws.save_file(tmp_path / "mine.toml")
    assert not ws.dirty
    data = tomllib.loads(path.read_text(encoding="utf8"))
    Gun.from_dict(data)     # the simulator can read it
    assert same(data["barrel"]["travel"], 0.5)

    other = Workspace(tmp_path)
    other.load_preset("m4a1")
    other.load_file(path)
    assert other.value(TRAVEL) == 0.5
    assert other.gun["action"] == ws.gun["action"]
    assert not other.dirty


def alike(a, b, path=""):
    """TOML has no null, so a None comes back missing."""
    if isinstance(a, dict):
        assert isinstance(b, dict), path
        for k in set(a) | set(b):
            if a.get(k) is not None or b.get(k) is not None:
                alike(a.get(k), b.get(k), f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            alike(x, y, f"{path}[{i}]")
    else:
        assert same(a, b), (path, a, b)


@pytest.mark.parametrize("preset", ["example_rifle", "m4a1", "2a46m5_125_t90", "colt_anaconda", "m61_vulcan"])
def test_to_toml_reads_back(ws, preset):
    ws.load_preset(preset)
    gun = ws.snapshot()
    alike(tomllib.loads(to_toml(gun)), gun)


def test_the_session_comes_back(ws, tmp_path):
    ws.set(CHARGE, ws.value(CHARGE) * 1.1)
    ws.commit("More powder")
    ws.settings.pins.append("barrel.twist")
    ws.write_session()

    again = Workspace(tmp_path)
    assert again.restore_session()
    assert again.gun == ws.gun and again.origin == ws.origin and again.origin_label == ws.origin_label
    assert again.is_changed(CHARGE)
    assert "barrel.twist" in again.settings.pins


def test_a_broken_session_file_is_ignored(tmp_path):
    (tmp_path / "session.json").write_text("{ this isn't json", encoding="utf8")
    assert not Workspace(tmp_path).restore_session()


def test_unknown_settings_are_dropped_not_fatal(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"level": 2, "something_from_a_later_version": 1}', encoding="utf8")
    assert Settings.load(path).level == 2


def test_every_preset_has_a_category(ws):
    for name, gun in ws.presets.items():
        assert preset_category(name, gun)


def test_saving_to_the_library_lists_the_gun(ws):
    ws.set_name("My rifle")
    ws.save_to_library()
    ws.refresh_library()
    listed = [row for rows in ws.library().values() for row in rows]
    assert any("My rifle" in str(row) for row in listed)


def test_undo_goes_back_to_the_file_too(tmp_path):
    """Or Save would write the gun it went back to over the file that was opened after it."""
    w = Workspace(tmp_path / "data")
    w.load_preset("example_rifle")
    other = tmp_path / "other.toml"
    w.load_preset("glock_17")
    w.save_file(other)
    saved = other.read_text(encoding="utf8")
    w.load_preset("example_rifle")
    w.load_file(other)
    w.undo()
    assert w.path is None and w.title == w.presets["example_rifle"]["name"]
    w.redo()
    assert w.path == other and not w.dirty
    w.set("barrel.travel", 0.2)
    w.commit()
    w.undo()            # an edit stays in its file
    assert w.path == other and other.read_text(encoding="utf8") == saved
