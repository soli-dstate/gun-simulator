"""The parameter table: everything can be found on every gun, the detail levels nest, and irrelevant rows go away."""

import pytest

from gun_sim.ui import api, fields


@pytest.fixture(scope="module")
def presets():
    return api.list_presets()


def test_every_gun_field_exists_on_every_preset(presets):
    for name, gun in presets.items():
        for f in fields.GUN_FIELDS:
            assert f.section in gun, (name, f.path)
            fields.get(gun, f)      # doesn't raise


def test_detail_levels_nest():
    def at(level):
        return {f.path for f in fields.GUN_FIELDS if f.tier <= level}
    assert 0 < len(at(fields.ESSENTIALS)) < len(at(fields.STANDARD)) < len(at(fields.EVERYTHING))
    assert at(fields.ESSENTIALS) <= at(fields.STANDARD) <= at(fields.EVERYTHING)
    assert at(fields.EVERYTHING) == {f.path for f in fields.GUN_FIELDS}


def test_essentials_have_what_a_newcomer_reaches_for():
    essential = {f.path for f in fields.GUN_FIELDS if f.tier <= fields.ESSENTIALS}
    assert {"barrel.travel", "propellant.charge_mass", "projectile.mass"} <= essential


def test_paths_are_unique_and_looked_up():
    assert len({f.path for f in fields.ALL}) == len(fields.ALL)
    assert all(fields.BY_PATH[f.path] is f for f in fields.ALL)


def test_a_rule_hides_what_does_nothing(presets):
    bolt = next(g for g in presets.values() if g["action"]["type"] == "bolt")
    gas = next(g for g in presets.values() if g["action"]["type"] == "gas")
    port = next(f for f in fields.GUN_FIELDS if f.key == "gas_port_diameter")
    assert not port.applies(bolt) and port.applies(gas)


def test_search_finds_a_field_by_its_name():
    assert fields.search("charge mass")[0].path == "propellant.charge_mass"
    assert fields.search("nothing like this at all") == []


def test_drag_ranges_are_sane():
    for f in fields.GUN_FIELDS:
        if f.flag or f.choices is not None:
            continue
        lo, hi, _ = fields.range_for(f, 1.0)
        assert lo < hi, f.path
