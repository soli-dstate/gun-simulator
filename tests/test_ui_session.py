"""The session's bookkeeping of a shot on its way: no simulation, no window."""

from types import SimpleNamespace

import pytest

from gun_sim.ui import session as session_module
from gun_sim.ui.session import Session
from gun_sim.ui.workspace import Workspace


class HeldJobs:
    """Jobs that finish when told to, with the newest of a kind superseding the rest, as the real ones do."""

    def __init__(self):
        self.latest = {}

    def start(self, kind, fn, *args, done=None, failed=None, label="", **kwargs):
        self.latest[kind] = SimpleNamespace(args=args, done=done, failed=failed)


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module.parallel, "is_warm", lambda lane: True)
    ws = Workspace(tmp_path)
    ws.load_preset("example_rifle")
    s = Session(ws, HeldJobs())
    monkeypatch.setattr(s, "_add_run", lambda gun, out, burst, revision: SimpleNamespace(gun=gun, burst=burst, plume=None))
    s.launched = []
    s.on_launch = lambda run, plume: s.launched.append(run)
    return s


def test_a_sound_setting_changed_while_a_shot_is_on_its_way_does_not_strand_it(session):
    assert session.fire()
    session._resynthesize()             # supersedes the sound the shot is waiting for
    jobs = session.jobs.latest
    for kind in ("simulate", "plume", "sound"):
        assert not session.launched
        jobs[kind].done({})
    assert len(session.launched) == 1


def test_firing_takes_up_a_sound_change_still_waiting(session):
    session.sound_changed()
    assert session.fire() and session._resound_at is None


def test_a_run_answers_only_the_gun_it_was_fired_with(tmp_path):
    ws = Workspace(tmp_path)
    ws.load_preset("example_rifle")
    s = Session(ws, HeldJobs())
    run = session_module.Run(1, 0.0, "", ws.snapshot(), [], 0.5, 1, {}, revision=ws.revision)
    s.current = run
    assert s.fired_revision == ws.revision
    ws.set("barrel.travel", 0.3)
    s.fire()                    # until it's in, the run shown is still the old gun's
    assert s.fired_revision != ws.revision
