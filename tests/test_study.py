"""Goal seek, sweeps and the assistants."""

import threading

import numpy as np
import pytest

from gun_sim import assistants, study
from gun_sim.ui import api


@pytest.fixture(scope="module")
def rifle():
    return api.list_presets()["example_rifle"]


def test_set_path_leaves_the_original_alone(rifle):
    out = study.set_path(rifle, "barrel.travel", 0.4)
    assert out["barrel"]["travel"] == 0.4 and rifle["barrel"]["travel"] != 0.4


def test_linspace():
    assert study.linspace(1.0, 3.0, 3) == pytest.approx([1.0, 2.0, 3.0])
    assert study.linspace(1.0, 100.0, 3, log=True) == pytest.approx([1.0, 10.0, 100.0])


def test_goal_seek_on_a_known_curve(rifle):
    calls = []

    def call(gun):
        calls.append(gun)
        return {"muzzle_velocity": gun["barrel"]["travel"] * 1000.0}

    out = study.goal_seek(rifle, "barrel.travel", "muzzle_velocity", 700.0, 0.1, 2.0, call)
    assert out.status == "found"
    assert out.value == pytest.approx(0.7, rel=0.003)
    assert len(calls) < 15


def test_goal_seek_says_when_it_cannot_get_there(rifle):
    out = study.goal_seek(rifle, "barrel.travel", "muzzle_velocity", 5000.0, 0.1, 2.0,
                          lambda g: {"muzzle_velocity": g["barrel"]["travel"] * 1000.0})
    assert out.status == "closest"
    assert out.value == pytest.approx(2.0, rel=0.01)
    assert out.message


def test_goal_seek_copes_with_points_that_fail(rifle):
    def call(gun):
        travel = gun["barrel"]["travel"]
        return {"muzzle_velocity": None if travel < 0.3 else travel * 1000.0}

    out = study.goal_seek(rifle, "barrel.travel", "muzzle_velocity", 700.0, 0.1, 2.0, call)
    assert out.value == pytest.approx(0.7, rel=0.003)


def test_goal_seek_on_an_integer_field(rifle):
    out = study.goal_seek(rifle, "barrel.travel", "muzzle_velocity", 7.2, 1, 20, lambda g: {"muzzle_velocity": float(g["barrel"]["travel"])}, integer=True)
    assert out.value in (7, 8) and float(out.value).is_integer()


def test_goal_seek_stops_when_cancelled(rifle):
    runs = []

    def call(gun):
        runs.append(1)
        return {"muzzle_velocity": gun["barrel"]["travel"]}

    study.goal_seek(rifle, "barrel.travel", "muzzle_velocity", 700.0, 0.1, 2.0, call, cancelled=lambda: len(runs) >= 2)
    assert len(runs) <= 3


def test_goal_seek_with_the_real_quick_model(rifle):
    out = study.goal_seek(rifle, "propellant.charge_mass", "muzzle_velocity", 800.0, 0.0015, 0.0034, study.evaluate)
    assert out.status == "found"
    assert out.achieved == pytest.approx(800.0, rel=0.003)


def test_sweep_grid():
    s = study.Sweep("barrel.travel", [0.1, 0.2, 0.3], "propellant.charge_mass", [1.0, 2.0])
    assert s.total == 6
    s.points[(0, 0)] = {"m": 1.0}
    s.points[(2, 1)] = {"m": 5.0}
    g = s.grid("m")
    assert g.shape == (2, 3) and g[0, 0] == 1.0 and g[1, 2] == 5.0 and np.isnan(g[0, 1])
    assert s.best("m") == (2, 1)
    assert s.best("m", target=1.2) == (0, 0)
    assert s.best("something else") is None


def test_sweep_runs_real_points(rifle):
    s = study.run_sweep(rifle, study.Sweep("barrel.travel", [0.3, 0.45, 0.6]))
    assert s.finished and s.done == 3
    line = s.line("muzzle_velocity")
    assert np.all(np.diff(line) > 0)        # more barrel, more speed


def test_sweep_can_be_cancelled(rifle):
    cancel = threading.Event()
    cancel.set()
    s = study.run_sweep(rifle, study.Sweep("barrel.travel", study.linspace(0.3, 0.6, 12)), cancel=cancel)
    assert s.cancelled and s.done < 12


def test_action_tuner_gets_a_gas_gun_cycling():
    gun = api.list_presets()["example_belt_fed"]
    out = assistants.tune_action(gun)
    assert out["gun"] is not None and out["text"]
    assert api.simulate({"gun": out["gun"], "models": ["lumped"]})["results"][0]["action"]["status"] == "cycled"


def test_action_tuner_leaves_a_bolt_gun_alone(rifle):
    out = assistants.tune_action(rifle)
    assert out["gun"] is None and out["text"]


def test_burn_rate_tuner_reaches_the_speed(rifle):
    out = assistants.tune_burn_rate(rifle, 800.0)
    assert api.estimate(out["gun"])["muzzle_velocity"] == pytest.approx(800.0, rel=0.01)
