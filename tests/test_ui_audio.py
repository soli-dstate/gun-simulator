"""The audio engine: its reflections against numbers frozen from the JavaScript it was ported from, and a shot through the whole chain."""

import gzip
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from gun_sim.ui import api
from gun_sim.ui.audio import engine, impact

REF = json.loads(gzip.decompress((Path(__file__).parent / "golden" / "audio_geometry.json.gz").read_bytes()))


def test_air_and_pan_match_the_javascript():
    assert np.allclose([engine.air_lowpass(d) for d in (1, 5, 50, 500, 5000)], REF["lp"], rtol=1e-5)
    assert np.allclose(engine.pan(3, 4, 30), REF["pan"], rtol=1e-5)


@pytest.mark.parametrize("case", REF["out"], ids=lambda c: c["name"])
def test_reflections_match_the_javascript(case):
    env = engine.ENVIRONMENTS[case["name"]]
    geometry = {"listener": case["listener"], "facing": case["facing"], "c": 340}
    blast = engine.blast_echoes(env, geometry)
    crack = engine.crack_echoes(env, geometry, REF["src"])
    assert len(blast) == len(case["blast"]) and len(crack) == len(case["crack"])
    for mine, theirs in zip(blast, case["blast"]):
        for k in ("delay", "amp", "gl", "gr", "smear", "lp"):
            assert mine[k] == pytest.approx(theirs[k], rel=1e-4, abs=1e-9), k
        for side in engine.SIDES:
            assert mine["weights"][side] == pytest.approx(theirs["weights"][side], abs=1e-4)
    for mine, theirs in zip(crack, case["crack"]):
        for k in ("time", "amp", "gl", "gr", "duration", "smear", "lp"):
            assert mine[k] == pytest.approx(theirs[k], rel=1e-4, abs=1e-9), k


def test_one_pole_filter_is_the_recursion():
    x = np.random.default_rng(1).uniform(-1, 1, 5000)
    a = 0.9
    y, p = np.zeros_like(x), 0.0
    for i, v in enumerate(x):
        p = (1 - a) * v + a * p
        y[i] = p
    assert np.abs(engine.one_pole(x, a) - y).max() < 1e-5


def test_tail_has_the_energy_it_was_asked_for():
    tail = engine.ENVIRONMENTS["forest"]["tail"]
    h = engine.decaying_tail(int(48000 * 3), tail, 48000, np.random.default_rng(1))
    assert float(np.dot(h, h)) == pytest.approx(tail["energy"], rel=0.05)


@pytest.fixture(scope="module")
def player():
    data = api.synthesize({"gun": api.list_presets()["example_rifle"], "sound": {}})
    p = engine.ShotPlayer(seed=1)
    p.load(data)
    yield p
    p.close()


@pytest.mark.parametrize("level", ["recorded", "normalized", "calibrated"])
def test_a_shot_renders_at_every_level(player, level):
    player.set_level(level=level)
    out = player.render_offline()
    assert out.size > 48000 * 0.1
    assert np.isfinite(out).all()
    assert 0.0 < np.abs(out).max() <= 1.0


def test_a_mix_for_every_environment(player):
    peaks = {}
    for name in engine.ENVIRONMENTS:
        player.environment = name
        peaks[name] = float(np.abs(player.render_offline()).max())
    player.environment = "open"
    assert all(v > 0 for v in peaks.values())


def test_hearing_protection_quietens_the_shot(player):
    player.set_level(level="calibrated")
    player.protection = "none"
    bare = float(np.sqrt((player.render_offline() ** 2).mean()))
    player.protection = "muffs"
    muffed = float(np.sqrt((player.render_offline() ** 2).mean()))
    player.protection = "none"
    assert muffed < bare


def test_save_wav(player, tmp_path):
    path = tmp_path / "shot.wav"
    player.save_wav(str(path))
    with wave.open(str(path)) as w:
        assert w.getframerate() == 48000 and w.getnframes() > 4800 and w.getnchannels() == 2


def test_impact_sounds():
    ring, scatter = impact.plate_sound({"thickness": 0.01, "diameter": 0.3, "modulus": 2.1e11, "density": 7850, "loss": 0.001, "energy": 3000, "contact": 5e-5,
                                        "holed": True, "tear": 0.6, "debris": 30, "splash": 10, "seed": 5})
    assert ring.size > 4800 and np.isfinite(ring).all() and np.abs(ring).max() > 0
    assert len(scatter) > 0
    gel = impact.gel_sound({"energy": 800, "cavity": 0.1})
    assert gel.size > 480 and np.isfinite(gel).all()
