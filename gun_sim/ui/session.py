"""Everything that runs the simulator on the workspace's gun: the live estimate, the doctor, firing, studies.

All of it happens in worker processes, reached from job threads, and comes back through Jobs.poll on the UI thread.
The window stays small until something needs the compiled solvers. Lanes that sit idle are shut down again.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .. import assistants, parallel, study
from ..config import Gun
from ..sound.settings import PRESETS, SoundSettings
from . import api
from .jobs import Jobs
from .workspace import Workspace

DEBOUNCE = 0.15       # s after an edit before the estimate reruns
DOCTOR_DELAY = 0.3    # s after a bad edit before the assistant looks for a fix
RESOUND_DELAY = 0.25  # s after a change to the sound settings before it is resynthesised
IDLE_LANES = 300.0    # s before an idle worker is let go
HISTORY = 30
PLUMES = 5            # runs that keep their flash and smoke, which are large

TRAJECTORY_DEFAULTS = {"metric": (100.0, 1000.0), "imperial": (91.44, 914.4)}   # m: zero and range, 100 and 1000 of either unit

OK_STATUS = ("cycled", "manual", "fired", "breech opened")


def action_ok(status: str | None) -> bool:
    return bool(status) and (status in OK_STATUS or status.startswith("empty"))


@dataclass
class Run:
    id: int
    when: float
    name: str
    gun: dict
    results: list              # one per model, as api.simulate has them
    travel: float
    burst: int
    headline: dict             # the same keys as an estimate
    note: str = ""
    baseline: bool = False
    revision: int = -1         # the workspace's when it was fired
    plume: dict | None = field(default=None, repr=False)   # its flash and smoke: only the latest runs keep theirs
    _arrays: dict = field(default_factory=dict, repr=False)

    @property
    def main(self) -> dict:
        """The fluid model's shot if it was run, else the first."""
        return next((r for r in self.results if r["model"] == "fluid"), self.results[0])

    def result(self, model: str) -> dict | None:
        return next((r for r in self.results if r["model"] == model), None)

    def array(self, model: str, *keys: str) -> np.ndarray | None:
        """A series of the result as an array, kept for reuse: charts ask for these every frame."""
        k = (model, *keys)
        if k in self._arrays:
            return self._arrays[k]
        node = self.result(model)
        for key in keys:
            node = None if node is None else node.get(key)
        out = None if node is None else np.asarray(node, dtype=np.float64)
        self._arrays[k] = out
        return out


def headline_of(result: dict, gun: dict) -> dict:
    g = Gun.from_dict(gun)
    v = result["muzzle_velocity"]
    action = result.get("action") or {}
    spin = result.get("spin") or {}
    return {"left_muzzle": result["left_muzzle"], "muzzle_velocity": v, "peak_pressure": result["peak_breech_pressure"],
            "burnt": result["burnt_at_muzzle"], "muzzle_time": result["muzzle_time"],
            "muzzle_energy": 0.5 * g.flight_mass * v * v, "stability": spin.get("stability"),
            "impulse": action.get("impulse"), "free_recoil_energy": action.get("free_recoil_energy"),
            "status": action.get("status"), "cyclic_rate": action.get("cyclic_rate"), "spin_rate": spin.get("spin_rate")}


class Session:
    def __init__(self, ws: Workspace, jobs: Jobs | None = None):
        self.ws = ws
        self.jobs = jobs or Jobs()

        # The live answer for the gun as it stands.
        self.estimate: dict | None = None
        self.estimate_revision = -1
        self.estimate_error: str | None = None
        self.baseline: dict | None = None
        self.baseline_label = ""
        self._estimating = False
        self._seen = -1
        self._edited_at = 0.0

        # What's wrong with it.
        self.error: str | None = None
        self.problems: dict | None = None   # doctor's report for the gun at problems_revision
        self.problems_revision = -1
        self._doctoring = False

        # Firing.
        self.runs: list[Run] = []
        self.current: Run | None = None
        self.sound: dict | None = None
        self.sound_error: str | None = None
        self.fired_error: str | None = None
        self.plume: dict | None = None
        self.trajectory: dict | None = None
        self.trajectory_error: str | None = None
        self.target_result: dict | None = None
        self.target_error: str | None = None
        self.target_stale = True
        self._fire_id = 0
        self.comparing = True     # measure changes against a baseline, until told to stop
        self._next_run = 1
        self._launch: dict | None = None
        self._sound_gun: dict | None = None
        self._resound_at: float | None = None
        self.loading_solvers = False

        # Hooks for the panels that show a shot.
        self.want_plume = lambda: True
        self.rounds_at_next_shot = lambda: None
        self.on_run = None        # a new run is in
        self.on_launch = None     # the shot, its plume and its sound are all ready: animate
        self.on_sound = None      # a new sound is in
        self.on_gun_replaced = None

        # Studies.
        self.seek: study.Seek | None = None
        self.seek_note = ""
        self._seek_cancel: threading.Event | None = None
        self.sweep: study.Sweep | None = None
        self._sweep_cancel: threading.Event | None = None

        self._reap_at = time.monotonic() + 60

    @property
    def fired_revision(self) -> int:
        """The workspace's revision the current run was fired at."""
        return self.current.revision if self.current is not None else -1

    # ---- each frame ----

    def tick(self) -> None:
        self.jobs.poll()
        now = time.monotonic()
        ws = self.ws
        if ws.revision != self._seen:
            self._seen = ws.revision
            self._edited_at = now
            self.error = ws.error()
            self.target_stale = True
            if self.error is None:
                ws.last_good = ws.snapshot()
                self.problems = None
            else:
                self.estimate_error = None
        if self.error is None:
            if not self._estimating and self.estimate_revision != ws.revision and now - self._edited_at >= DEBOUNCE:
                self._start_estimate()
        elif not self._doctoring and self.problems_revision != ws.revision and now - self._edited_at >= DOCTOR_DELAY:
            self._start_doctor()
        if self._resound_at is not None and now >= self._resound_at:
            self._resound_at = None
            self._resynthesize()
        if now >= self._reap_at:
            self._reap_at = now + 30
            parallel.reap(IDLE_LANES)
        ws.autosave()

    @property
    def busy(self) -> bool:
        return bool(self.jobs.active())

    @property
    def fresh(self) -> bool:
        """Does the estimate answer the gun as it now stands?"""
        return self.estimate_revision == self.ws.revision

    # ---- the live estimate ----

    def _start_estimate(self) -> None:
        self._estimating = True
        rev = self.ws.revision
        gun = self.ws.snapshot()

        def done(result):
            self._estimating = False
            self.estimate, self.estimate_error, self.estimate_revision = result, None, rev
            if self.baseline is None and self.comparing:
                self.set_baseline("the original")

        def failed(e):
            self._estimating = False
            self.estimate_error, self.estimate_revision = api.error_message(e), rev

        self.jobs.start("estimate", parallel.run, "estimate", api.estimate, gun, done=done, failed=failed, label="Quick estimate")

    def set_baseline(self, label: str = "") -> None:
        self.baseline = copy.deepcopy(self.estimate)
        self.baseline_label = label or "the baseline"
        self.comparing = True

    def clear_baseline(self) -> None:
        self.baseline = None
        self.baseline_label = ""
        self.comparing = False

    def gun_replaced(self) -> None:
        """A different gun was loaded: what was measured on the last one no longer applies."""
        self.clear_baseline()
        self.comparing = True
        self.estimate = None
        self.target_result = None
        self.target_error = None
        self.current = None
        self.sound = None
        self.sound_error = None
        self.plume = None
        self.trajectory = None
        self.trajectory_error = None

    # ---- the doctor ----

    def _start_doctor(self) -> None:
        self._doctoring = True
        rev = self.ws.revision

        def done(report):
            self._doctoring = False
            self.problems, self.problems_revision = report, rev

        def failed(e):
            self._doctoring = False
            self.problems, self.problems_revision = {"errors": [{"message": self.error, "fix": None}], "fixed": None, "complete": False}, rev

        self.jobs.start("doctor", parallel.run, "estimate", api.check, {"gun": self.ws.snapshot(), "reference": self.ws.last_good},
                        done=done, failed=failed, label="Looking for a fix")

    def fix_all(self) -> None:
        if not self.problems or not self.problems.get("fixed"):
            return
        ws = self.ws
        ws.commit()
        fixed = self.problems["fixed"]
        ws.gun = copy.deepcopy({**ws.gun, **fixed})
        ws.revision += 1
        ws.commit("Fix all problems")

    def apply_fix(self, fix: list) -> None:
        ws = self.ws
        ws.commit()
        for change in fix:
            section = ws.gun.setdefault(change["section"], {})
            if change.get("removed"):
                section.pop(change["key"], None)
            else:
                section[change["key"]] = change["new"]
        ws.revision += 1
        ws.commit("Fix a problem")

    # ---- settings of the shot ----

    def sound_settings(self) -> dict:
        return {**asdict(SoundSettings()), **PRESETS["shooter"], **self.ws.settings.sound}

    def burst_limit(self, gun: dict | None = None) -> int:
        gun = gun or self.ws.gun
        kind = gun["action"]["type"]
        if kind == "bolt":
            return 1
        return 400 if kind == "rotary" else 30

    def burst(self, gun: dict | None = None) -> int:
        return max(1, min(int(self.ws.settings.burst), self.burst_limit(gun)))

    def sound_changed(self) -> None:
        """The listener, the air or the model moved: hear the last shot again from the new place, shortly."""
        self._resound_at = time.monotonic() + RESOUND_DELAY

    def _resynthesize(self) -> None:
        if not self.ws.settings.sound_on:
            return
        launch = self._launch
        if launch is not None:
            # A shot is on its way, and a new sound takes the place of the one it's waiting for: make it that shot's.
            launch["waiting"].add("sound")
            self._start_sound(launch["gun"], launch["burst"], launch["id"])
            return
        if self.current is None:
            return
        self._start_sound(self.current.gun, self.current.burst, None)

    def _start_sound(self, gun: dict, burst: int, fire_id: int | None) -> None:
        def done(result):
            self.sound, self.sound_error = result, None
            self._sound_gun = gun
            if self.on_sound:
                self.on_sound(result)
            if fire_id is not None:
                self._part_ready(fire_id, "sound")

        def failed(e):
            self.sound_error = api.error_message(e)
            self.ws.say(f"Sound: {self.sound_error}", "warn")
            if fire_id is not None:
                self._part_ready(fire_id, "sound")

        self.jobs.start("sound", api.synthesize, {"gun": gun, "sound": self.sound_settings(), "burst": burst}, done=done, failed=failed,
                        label="Sound")

    # ---- firing ----

    def fire(self) -> bool:
        """Simulate the gun as it stands and animate the shot. False if it can't be simulated."""
        ws = self.ws
        ws.commit()
        error = ws.error()
        if error:
            self.fired_error = error
            ws.say(f"Can't fire: {error}", "bad")
            return False
        self.fired_error = None
        self._fire_id += 1
        fire_id = self._fire_id
        gun = ws.snapshot()
        s = ws.settings
        sound = self.sound_settings()
        blowdown, ambient = sound["blast_time"], sound["pressure"]
        burst = self.burst(gun)
        rounds = self.rounds_at_next_shot()
        revision = ws.revision
        self.loading_solvers = not parallel.is_warm("bore")

        self._resound_at = None     # this shot's sound has the new settings already
        waiting = {"run"}
        if s.sound_on:
            waiting.add("sound")
            self._start_sound(gun, burst, fire_id)
        else:
            self.sound = None
        wants_plume = self.want_plume()
        if wants_plume:
            waiting.add("plume")
            self.plume = None
            self.jobs.start("plume", api.plume_field, {"gun": gun, "blowdown": blowdown, "ambient_pressure": ambient},
                            done=lambda p: self._plume_ready(fire_id, p), failed=lambda e: self._plume_failed(fire_id, e), label="Muzzle flash")
        self._launch = {"id": fire_id, "waiting": waiting, "run": None, "gun": gun, "burst": burst}

        request = {"gun": gun, "models": list(s.models) or ["fluid"], "burst": burst, "rounds": rounds, "blowdown": blowdown, "ambient_pressure": ambient}

        def done(out):
            self.loading_solvers = False
            run = self._add_run(gun, out, burst, revision)
            if self._launch and self._launch["id"] == fire_id:
                self._launch["run"] = run
            self._part_ready(fire_id, "run")

        def failed(e):
            self.loading_solvers = False
            self.fired_error = api.error_message(e)
            ws.say(f"Fire: {self.fired_error}", "bad")
            self._launch = None

        self.jobs.start("simulate", api.simulate, request, done=done, failed=failed, label="Interior ballistics")
        return True

    def _plume_failed(self, fire_id: int, e: BaseException) -> None:
        """The shot still plays, without its flash and smoke."""
        self.ws.say(f"Muzzle flash: {api.error_message(e)}", "warn")
        self._plume_ready(fire_id, None)

    def _plume_ready(self, fire_id: int, plume: dict | None) -> None:
        self.plume = plume
        self._part_ready(fire_id, "plume")

    def _part_ready(self, fire_id: int, part: str) -> None:
        launch = self._launch
        if launch is None or launch["id"] != fire_id:
            return
        launch["waiting"].discard(part)
        if not launch["waiting"] and launch["run"] is not None:
            self._launch = None
            launch["run"].plume = self.plume
            for old in self.runs[:-PLUMES]:
                old.plume = None
            if self.on_launch:
                self.on_launch(launch["run"], self.plume)

    def _add_run(self, gun: dict, out: dict, burst: int, revision: int = -1) -> Run:
        results = out["results"]
        main = next((r for r in results if r["model"] == "fluid"), results[0])
        run = Run(self._next_run, time.time(), gun.get("name", "Gun"), gun, results, out["travel"], burst, headline_of(main, gun), revision=revision)
        self._next_run += 1
        self.runs.append(run)
        del self.runs[:-HISTORY]
        self.current = run
        self.target_stale = True
        if self.baseline is None and self.comparing:
            self.set_baseline("the original")
        self.ws.say(f"Fired {run.name}: {run.headline['muzzle_velocity']:.0f} m/s, {run.headline['peak_pressure'] / 1e6:.0f} MPa peak.")
        if self.on_run:
            self.on_run(run)
        self.run_trajectory()
        return run

    def replay(self, rounds: int | None) -> bool:
        """Animate the last shot again. The range may have fewer rounds now, so its action is re-run for them."""
        run = self.current
        if run is None:
            return False
        main = run.main
        action = main.get("action")
        if not action or rounds is None or (action.get("rounds") or [None])[0] == rounds:
            if self.on_launch:
                self.on_launch(run, run.plume)
            return True
        sound = self.sound_settings()

        def done(fresh):
            main["action"] = fresh
            run._arrays.clear()
            if self.on_launch:
                self.on_launch(run, run.plume)

        self.jobs.start("cycle", api.cycle, {"gun": run.gun, "model": main["model"], "burst": run.burst, "rounds": rounds,
                                             "blowdown": sound["blast_time"], "ambient_pressure": sound["pressure"]},
                        done=done, failed=lambda e: self.ws.say(f"Replay: {api.error_message(e)}", "bad"), label="Action")
        return True

    # ---- other shots from the last one ----

    def run_trajectory(self) -> None:
        run = self.current
        if run is None or not run.main["left_muzzle"]:
            self.trajectory = None
            return
        s = self.ws.settings
        t = s.trajectory
        snd = self.sound_settings()
        zero, far = TRAJECTORY_DEFAULTS[s.system]
        payload = {"gun": run.gun, "muzzle_velocity": run.main["muzzle_velocity"], "zero_range": t.get("zero", zero), "max_range": t.get("range", far),
                   "sight_height": t.get("sight", 0.04), "crosswind": t.get("wind", 0.0),
                   "atmosphere": {"temperature": snd["temperature"], "pressure": snd["pressure"], "humidity": snd["humidity"]}}

        def done(result):
            self.trajectory, self.trajectory_error = result, None

        def failed(e):
            self.trajectory, self.trajectory_error = None, api.error_message(e)

        self.jobs.start("trajectory", parallel.run, "estimate", api.trajectory, payload, done=done, failed=failed, label="Trajectory")

    def run_target(self) -> None:
        run = self.current
        if run is None or not run.main["left_muzzle"]:
            return
        s = self.ws.settings.target
        snd = self.sound_settings()
        payload = {"gun": run.gun, "muzzle_velocity": run.main["muzzle_velocity"], "distance": s.get("distance", 100.0),
                   "thickness": s.get("thickness", 9.525e-3), "angle": s.get("angle", 0.0), "target": s.get("material", "ar500"),
                   "max_range": max(1000.0, s.get("distance", 100.0) * 1.5),
                   "atmosphere": {"temperature": snd["temperature"], "pressure": snd["pressure"], "humidity": snd["humidity"]}}
        run_id = run.id

        def done(result):
            self.target_result, self.target_error, self.target_stale = {**result, "_gun": run.gun, "_run": run_id}, None, False

        def failed(e):
            self.target_result, self.target_error = None, api.error_message(e)

        self.jobs.start("target", parallel.run, "estimate", api.target, payload, done=done, failed=failed, label="Target")

    # ---- assistants ----

    def tune_action(self) -> None:
        self._assist("Tune action", assistants.tune_action, self.ws.snapshot())

    def tune_burn_rate(self, velocity: float) -> None:
        self._assist("Tune burn rate", assistants.tune_burn_rate, self.ws.snapshot(), velocity)

    def _assist(self, label: str, fn, *args) -> None:
        def done(out):
            self.ws.say(out["text"], "good" if out["gun"] else "warn")
            if out["gun"]:
                ws = self.ws
                ws.commit()
                ws.gun = out["gun"]
                ws.revision += 1
                ws.commit(label)

        self.jobs.start("assist", parallel.run, "estimate", fn, *args, done=done,
                        failed=lambda e: self.ws.say(f"{label}: {api.error_message(e)}", "bad"), label=label)

    # ---- studies ----

    def start_seek(self, path: str, metric: str, target: float, lo: float, hi: float, full: bool = False, integer: bool = False) -> None:
        cancel = threading.Event()
        self._seek_cancel = cancel
        gun = self.ws.snapshot()
        lane = "bore" if full else "estimate"
        call = study.evaluator(full)
        self.seek = study.Seek(path, metric, target, status="running")

        def work():
            def progress(state):
                self.seek = state
            return study.goal_seek(gun, path, metric, target, lo, hi, lambda g: parallel.run(lane, call, g), progress=progress,
                                   cancelled=cancel.is_set, integer=integer)

        def done(result):
            self.seek = result

        def failed(e):
            self.seek = study.Seek(path, metric, target, status="failed", message=api.error_message(e))

        self.jobs.start("seek", work, done=done, failed=failed, label="Goal seek")

    def cancel_seek(self) -> None:
        if self._seek_cancel:
            self._seek_cancel.set()

    def apply_seek(self) -> None:
        seek = self.seek
        if seek and seek.value is not None:
            self.ws.commit()
            value = seek.value
            current = self.ws.gun.get(seek.path.split(".")[0], {}).get(seek.path.split(".", 1)[1])
            if isinstance(current, int) and not isinstance(current, bool):
                value = int(round(value))
            self.ws.set(seek.path, value)
            self.ws.commit("Apply goal seek")

    def start_sweep(self, x_path: str, xs: list, y_path: str | None = None, ys: list | None = None, full: bool = False) -> None:
        cancel = threading.Event()
        self._sweep_cancel = cancel
        sweep = study.Sweep(x_path, xs, y_path, ys if y_path and ys else [0.0])
        self.sweep = sweep
        gun = self.ws.snapshot()
        self.jobs.start("sweep", study.run_sweep, gun, sweep, full, cancel, done=lambda _: None,
                        failed=lambda e: self.ws.say(f"Sweep: {api.error_message(e)}", "bad"), label="Sweep")

    def cancel_sweep(self) -> None:
        if self._sweep_cancel:
            self._sweep_cancel.set()

    # ---- shutting down ----

    def shutdown(self) -> None:
        self.cancel_seek()
        self.cancel_sweep()
        self.jobs.shutdown()
        parallel.shutdown()
