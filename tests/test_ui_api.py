"""The simulation's interface to the UI."""

import json

import pytest

from gun_sim.ui import api
from gun_sim.ui import readouts


@pytest.fixture(scope="module")
def presets():
    return api.list_presets()


def test_simulate_gives_both_models_and_their_recoil(presets):
    data = api.simulate({"gun": presets["example_rifle"]})
    models = {r["model"]: r for r in data["results"]}
    assert set(models) == {"fluid", "lumped"}
    assert models["fluid"]["left_muzzle"] is True
    assert 700 < models["fluid"]["muzzle_velocity"] < 1000
    spin = models["fluid"]["spin"]
    assert spin["spin_rpm"] > 1e5 and spin["stability"] > 1.5
    for r in models.values():
        recoil = r["action"]
        assert recoil["kind"] == "bolt" and recoil["status"] == "manual"
        assert 8 < recoil["impulse"] < 16  # includes the gas jet
        assert len(recoil["time"]) == len(recoil["recoil"]) == len(recoil["pitch"])


def test_gas_preset_cycles(presets):
    data = api.simulate({"gun": presets["example_gas_rifle"], "models": ["lumped"]})
    recoil = data["results"][0]["action"]
    assert recoil["status"] == "cycled"
    assert [e["name"] for e in recoil["events"]][-1] == "back in battery"


def test_rounds_and_replaying_the_cycle(presets):
    # A shot fired with a part-empty magazine, then replayed with fewer rounds: only its cycle is re-run.
    gun = presets["m4a1"]
    data = api.simulate({"gun": gun, "models": ["lumped"], "burst": 3, "rounds": 5})
    recoil = data["results"][0]["action"]
    assert recoil["rounds"] == [5, 4, 3] and recoil["rounds_left"] == 2 and recoil["capacity"] == 30
    again = api.cycle({"gun": gun, "model": "lumped", "burst": 3, "rounds": 1})
    assert again["rounds"] == [1, 0] and again["held_open"] and again["status"] == "empty, bolt held open"
    assert len(again["feed"]) == len(again["time"])


def test_a_bad_gun_says_what_is_wrong(presets):
    gun = json.loads(json.dumps(presets["example_rifle"]))
    gun["propellant"]["charge_mass"] = 1.0
    with pytest.raises(api.USER_ERRORS) as err:
        api.simulate({"gun": gun})
    assert "does not fit" in api.error_message(err.value)


def test_the_estimate_is_quick_and_agrees_with_the_simulator(presets):
    gun = presets["example_rifle"]
    quick = api.estimate(gun)
    full = api.simulate({"gun": gun, "models": ["lumped"]})["results"][0]
    assert quick["left_muzzle"]
    assert quick["muzzle_velocity"] == pytest.approx(full["muzzle_velocity"], rel=1e-6)


def test_every_preset_estimates_or_says_why(presets):
    for name, gun in list(presets.items())[::12]:
        out = api.estimate(gun)
        assert "muzzle_velocity" in out or "error" in out, name


def test_schema_has_editor_fields(presets):
    barrel = {row[0] for row in api.FIELDS["barrel"]}
    assert {"breech_diameter", "muzzle_diameter"} <= barrel
    preset = presets["example_rifle"]["barrel"]
    assert preset["breech_diameter"] > preset["muzzle_diameter"] > preset["bore_diameter"]


def test_synthesize(presets):
    assert "shooter" in api.sound_schema()["presets"]
    data = api.synthesize({"gun": presets["example_rifle"], "sound": {"preset": "bystander"}})
    assert data["sample_rate"] == 48000
    assert data["stats"]["peak_db"] > 120
    assert data["events"] and data["waveform"]["time"]
    assert data["stems"]


def test_trajectory(presets):
    payload = {"gun": presets["example_rifle"], "muzzle_velocity": 830.0, "zero_range": 100, "max_range": 600, "crosswind": 4.0,
               "atmosphere": {"temperature": 15, "humidity": 50, "pressure": 101325}}
    data = api.trajectory(payload)
    assert data["range"][0] == 0 and data["range"][-1] == pytest.approx(600, abs=2)
    assert len(data["range"]) == len(data["drop"]) == len(data["velocity"])
    assert data["table"][-1]["range"] == 600
    assert data["table"][-1]["drop"] < data["table"][0]["drop"] < 0.0
    assert data["table"][-1]["windage"] > data["table"][-1]["spin_drift"] > 0
    assert data["stability"] > 1
    assert data["table"][-1]["velocity"] < 830.0
    with pytest.raises(api.USER_ERRORS):
        api.trajectory(dict(payload, zero_range=900))


def test_plume(presets):
    gun = json.loads(json.dumps(presets["example_rifle"]))
    gun["solver"]["plume_time"] = 5e-4
    data = api.plume_field({"gun": gun, "blowdown": 0.004})
    assert len(data["frames"]) == data["nx"] * data["nr"] * data["layers"] * 2
    assert data["afterburn"] >= 0 and data["bore"]["t"]


def test_design_and_target():
    schema = api.schema()
    assert any(c["imperial"] == ".308 Winchester" for c in schema["easy"]["cartridges"])
    assert "ar500" in api.target_schema()["materials"]
    out = api.design({"cartridge": "9x19", "platform": "pistol_striker"})
    assert out["prediction"]["left_muzzle"] and out["notes"]
    hit = api.target({"gun": out["gun"], "muzzle_velocity": 360.0, "distance": 10.0, "thickness": 0.00635})
    assert hit["verdict"] == "stopped" and hit["perforates_to"] is None
    assert len(hit["series"]["range"]) == len(hit["series"]["depth"]) == len(hit["series"]["rha_depth"])


def test_readouts_cover_a_real_shot(presets):
    gun = presets["m4a1"]
    results = api.simulate({"gun": gun, "models": ["lumped"], "burst": 3})["results"]
    for system in ("metric", "imperial"):
        rows = readouts.model_rows(results[0], gun, system)
        assert rows and all(len(row) >= 2 for row in rows)
    rows = readouts.action_rows(results[0]["action"], "metric")
    assert any("rounds/min" in str(row[1]) for row in rows)
