"""The audio engine: its reflections against numbers frozen from the JavaScript it was ported from, and a shot through the whole chain."""

import gzip
import json
import time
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


def ends_quietly(x, down_db=60.0):
    return np.abs(x[-48:]).max() < 10 ** (-down_db / 20) * np.abs(x).max()


def test_the_hit_sounds_ring_out():
    # A large thin plate rings longer than it's allowed to, and still has to end at nothing.
    big = {"thickness": 0.003, "diameter": 1.0, "modulus": 2.1e11, "density": 7850, "loss": 0.0005, "energy": 3000, "contact": 5e-5, "debris": 30, "seed": 5}
    ring, scatter = impact.plate_sound(big)
    assert ring.size / engine.STREAM_RATE > 4.0 and ends_quietly(ring)
    assert all(ends_quietly(buffer) for buffer, _, _ in scatter)
    assert ends_quietly(impact.gel_sound({"energy": 800, "cavity": 0.1}))


def playing_player(monkeypatch, player):
    """The shot's player with a mixer of its own, and no sound card."""
    monkeypatch.setattr(player, "mixer", engine.Mixer(engine.STREAM_RATE))
    monkeypatch.setattr(player, "_open", lambda: True)
    monkeypatch.setattr(player, "_voices", [])
    player.prepare()        # the tests before this one may have left it in other surroundings
    while player.rendering:
        time.sleep(0.01)
    player.set_level(level="recorded")
    player.play()
    assert player.is_ready()
    return player


def test_a_new_shot_lets_the_last_one_ring_out(monkeypatch, player):
    p = playing_player(monkeypatch, player)
    p.mixer.process(engine.BLOCK * 8)
    heard = [v for v in p._voices if v.start <= p.mixer.frame]
    waiting = engine.Voice(np.ones((4800, 2), dtype=np.float32), "action", p.mixer.frame + 48000)
    p.mixer.inbox.append(waiting)
    p._voices.append(waiting)
    p.play()
    assert heard and not any(v.stopped for v in heard)
    assert waiting.stopped      # it was never heard, so it never will be
    for _ in range(40):
        p.mixer.process(engine.BLOCK)
    assert waiting not in p.mixer.voices
    assert any(v in p.mixer.voices for v in heard)
    assert all(v.pos > 0 for v in heard)


def test_every_shot_keeps_the_level_it_started_at(monkeypatch, player):
    p = playing_player(monkeypatch, player)
    p.mixer.process(engine.BLOCK)
    voice = p._voices[0]
    level = voice.gain
    assert level == p._gain(p.mixer, p.shot, p.shot.mixes[(p.environment, p.protection)], voice.part)
    p.shot.stats["near_peak"] *= 100
    p.shot.peak *= 100           # the next gun is far louder, so everything of it is turned down
    p._apply_level()
    p.play()
    p.shot.peak /= 100
    p.shot.stats["near_peak"] /= 100
    assert voice.gain == level and p._voices[-1].gain < level / 2


def test_stop_falls_silent_without_a_step():
    m = engine.Mixer(engine.STREAM_RATE)
    m.volume, m.recorded = 1.0, True
    m.set_drive(36.0)
    m.makeup = 1.0
    v = engine.Voice(np.full((480000, 2), 0.5, dtype=np.float32), "blast", 0)
    m.inbox.append(v)
    m.process(engine.BLOCK)
    v.stopped = True
    blocks = [m.process(engine.BLOCK)[:, 0] for _ in range(int(engine.FADE_OUT * m.fs / engine.BLOCK) + 2)]
    out = np.concatenate(blocks)
    assert np.abs(np.diff(out)).max() < 0.03            # no step, even with the recorder holding it flat for a while
    assert abs(out[-1]) < 1e-6 and v not in m.voices    # and then it's gone
    assert 0.02 < np.argmax(np.abs(out) < 0.5) / m.fs   # flat for a while, then falling


def test_a_stopped_voice_that_never_started_is_dropped():
    m = engine.Mixer(engine.STREAM_RATE)
    v = engine.Voice(np.ones((4800, 2), dtype=np.float32), "blast", 48000)
    m.inbox.append(v)
    m.process(engine.BLOCK)
    v.stopped = True
    assert np.abs(m.process(engine.BLOCK)).max() == 0.0 and not m.voices


def synced_player(monkeypatch, player, times):
    """Following the range's clock, on a mixer of its own and no sound card."""
    monkeypatch.setattr(player, "mixer", engine.Mixer(engine.STREAM_RATE))
    monkeypatch.setattr(player, "_open", lambda: True)
    monkeypatch.setattr(player, "_voices", [])
    while player.rendering:
        time.sleep(0.01)
    player.render_offline(times=times)      # its mix, ready
    player.start_sync(times, level="recorded")
    return player


@pytest.mark.parametrize("first_step", [0.004, 0.0167, 0.05])
def test_a_shot_on_the_range_is_heard_from_its_start(monkeypatch, player, first_step):
    # The clock's first step is already past the muzzle blast: skipping to it would leave the bang itself out.
    p = synced_player(monkeypatch, player, [0.0])
    p.sync_to(first_step, 1.0)
    blast = [v for v in p._voices if v.part == "blast"]
    assert len(blast) == 1 and blast[0].pos == 0.0
    assert blast[0].start >= p.mixer.frame + engine.BLOCK       # with time for every part to get there


def test_a_burst_on_the_range_keeps_time(monkeypatch, player):
    # The window draws at its own uneven pace, and the mixer's frame count moves a block at a time.
    times = [0.0, 0.075, 0.15, 0.225]
    p = synced_player(monkeypatch, player, times)
    rng = np.random.default_rng(3)
    t, played = 0.0, 0
    while t < 0.3:
        t += float(rng.uniform(0.008, 0.03))
        p.sync_to(t, 1.0)
        while played + engine.BLOCK <= t * engine.STREAM_RATE:
            p.mixer.process(engine.BLOCK)
            played += engine.BLOCK
    starts = [v.start for v in p._voices if v.part == "blast"]
    assert len(starts) == 4 and np.abs(np.diff(starts) - 0.075 * engine.STREAM_RATE).max() <= 1


def test_a_sound_joined_part_way_comes_up_without_a_step():
    m = engine.Mixer(engine.STREAM_RATE)
    m.volume = 1.0
    v = engine.Voice(np.full((48000, 2), 0.5, dtype=np.float32), "blast", 0, pos=1000.0)
    v.rise = round(engine.RISE * m.fs)
    m.inbox.append(v)
    out = m.process(engine.BLOCK)[:, 0]
    assert abs(out[0]) < 1e-6 and np.abs(np.diff(out)).max() < 0.01 and out[-1] == pytest.approx(0.5)


def test_the_sound_cards_small_pieces_add_up_to_the_same_sound(player):
    while player.rendering:
        time.sleep(0.01)
    player.set_level(level="recorded")
    player.render_offline()
    whole, pieces = engine.Mixer(engine.STREAM_RATE), engine.Mixer(engine.STREAM_RATE)
    mix = player.shot.mixes[(player.environment, player.protection)]
    for m in (whole, pieces):
        player._apply_level(m)
        player._schedule(m, player.shot, mix, None, 1, 600, 0.0)
    out = np.zeros((engine.BLOCK * 20, 2), dtype=np.float32)
    pieces.fill(out)
    assert np.abs(out - whole.process(len(out))).max() < 1e-4


def test_stop_silences_the_hits_too(monkeypatch, player):
    monkeypatch.setattr(player, "mixer", engine.Mixer(engine.STREAM_RATE))
    monkeypatch.setattr(player, "_open", lambda: True)
    player.play_direct(np.ones(480000, dtype=np.float32))
    player.mixer.process(engine.BLOCK)
    player.stop()
    for _ in range(int(engine.FADE_OUT * 48000 / engine.BLOCK) + 2):
        player.mixer.process(engine.BLOCK)
    assert not player.mixer.active


def test_an_open_field_rings_out_without_a_gap(player):
    """Not a pop, a silence, and then the treeline's echo as a burst of hiss of its own."""
    while player.rendering:
        time.sleep(0.01)
    player.environment, player.protection = "open", "none"
    player.set_level(level="recorded")
    out = player.render_offline()
    step = 4800
    db = [max(20 * np.log10(np.sqrt((out[i: i + step] ** 2).mean()) + 1e-9), -65.0) for i in range(0, 48000 * 3, step)]
    assert max(b - min(db[: i + 1]) for i, b in enumerate(db)) < 6.0       # nothing you could hear swells up again after it


def test_walking_away_from_the_gun_makes_it_quieter():
    gun = api.list_presets()["example_rifle"]
    heard = {name: [] for name in engine.ENVIRONMENTS}
    for distance in (1.0, 5.0, 20.0, 60.0, 200.0):
        p = engine.ShotPlayer(seed=1)
        p.load(api.synthesize({"gun": gun, "sound": {"distance": distance, "angle": 135.0}}))
        p.set_level(level="recorded")
        for name, seen in heard.items():
            p.environment = name
            seen.append(loudness(p.render_offline()))
    for name, seen in heard.items():
        rise = 4.0 if name == "valley" else 1.0      # 200 m out this way is most of the way to the valley's wall, and its echo
        assert all(b < a + rise for a, b in zip(seen, seen[1:])) and seen[-1] < seen[0] - (1 if name == "indoor" else 3), (name, seen)


def test_downrange_hears_the_crack_then_the_thump():
    p = engine.ShotPlayer(seed=1)
    p.load(api.synthesize({"gun": api.list_presets()["m4a1"], "sound": dict(distance=100.0, angle=1.5, facing=180.0)}))
    p.set_level(level="recorded")
    out = np.abs(p.render_offline()).max(axis=1)
    start = p.shot.mix_time - p.shot.start
    crack, thump = (out[int((t - p.shot.mix_time + start) * 48000) - 500:][:2000].max() for t in (0.127, 0.294))
    assert crack > 0.5 and 0.1 < thump < crack


def loudness(x):
    """dB over the loudest 400 ms."""
    power = np.concatenate(((0.0,), np.cumsum((np.pad(x, ((0, 19200), (0, 0))) ** 2).sum(axis=1))))
    return 10 * np.log10((power[19200:] - power[:-19200]).max() / 19200)


@pytest.mark.parametrize("distance", [0.0, 200.0])
def test_every_surroundings_can_be_heard(distance):
    p = engine.ShotPlayer(seed=1)
    p.load(api.synthesize({"gun": api.list_presets()["example_rifle"], "sound": {"distance": distance, "angle": 130.0}}))
    p.set_level(level="recorded")
    heard = {}
    for name in engine.ENVIRONMENTS:
        p.environment = name
        heard[name] = loudness(p.render_offline())
    assert min(heard.values()) > -35 and max(heard.values()) - min(heard.values()) < 18, heard


def test_normalised_leaves_room_for_the_echoes():
    p = engine.ShotPlayer(seed=1)
    p.environment = "indoor"
    p.load(api.synthesize({"gun": api.list_presets()["example_rifle"], "sound": {"distance": 200.0, "angle": 130.0}}))
    p.set_level(level="normalized", volume=1.0)
    assert np.abs(p.render_offline()).max() < 0.95


@pytest.mark.parametrize("surroundings", ["none", "open"])
def test_a_shot_at_the_shooters_ear_has_body(surroundings):
    """Not a few ms squared off flat and then nothing, which sounds like a toy's pop."""
    p = engine.ShotPlayer(seed=1)
    p.environment = surroundings
    p.load(api.synthesize({"gun": api.list_presets()["m4a1"], "sound": dict(distance=0.0, angle=172.0)}))
    p.set_level(level="recorded")
    out = np.abs(p.render_offline()).max(axis=1)
    top = int(out.argmax())
    peak = [20 * np.log10(out[top + int(a * 48):top + int(b * 48)].max() / out[top]) for a, b in ((16, 30), (36, 60), (75, 120))]
    assert peak[0] > -12 and peak[1] > -18 and peak[2] > -24, peak


def test_a_bullet_going_past_is_more_than_a_click():
    p = engine.ShotPlayer(seed=1)
    p.environment = "none"
    data = api.synthesize({"gun": api.list_presets()["m4a1"], "sound": dict(distance=100.0, angle=1.5, facing=180.0)})
    p.load(data)
    p.set_level(level="recorded")
    out = p.render_offline()
    passes = next(e["time"] for e in data["events"] if e["name"].startswith("supersonic crack (direct"))
    heard = out[int((passes - p.shot.start) * 48000) - 100:][:4800]        # before the blast gets here
    level = np.abs(heard).max(axis=1)
    assert level[2000:3000].max() > 0.05 * level.max()
    power = (np.abs(np.fft.rfft(heard, axis=0)) ** 2).sum(axis=1)
    assert (np.fft.rfftfreq(len(heard), 1 / 48000) * power).sum() / power.sum() < 2900      # Hz
