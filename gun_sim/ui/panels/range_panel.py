"""The firing range: the gun in 3D, the shot played out on a timeline, its sound following the clock."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from imgui_bundle import imgui
from imgui_bundle import icons_fontawesome_6 as icons

from .. import theme, widgets
from ..scene.custom_model import CustomModel, find
from ..scene.jsobj import wrap
from ..scene.range_view import FiringRange
from ..widgets import text_dim, tooltip
from .viewport import Viewport

CAMERAS = [("auto", "Director"), ("rifle", "Whole gun"), ("breech", "Breech"), ("follow", "Follow projectile"), ("muzzle", "Muzzle")]
SEEK_EVERY = 0.12     # s between jumps while the timeline is dragged: each one replays the shot from the start
MAX_WAIT = 1.5        # s the animation waits for the sound's mix


def slow_seconds(v: float) -> float:
    """The slider's 0..1 as display seconds per simulated millisecond."""
    return 0.2 * 100 ** v


class RangePanel:
    def __init__(self, app):
        self.app = app
        s = app.ws.settings
        self.range = FiringRange(on_shot=self._on_shot, on_clock=self._on_clock, on_change=self._changed)
        if s.camera_mode not in dict(CAMERAS):
            s.camera_mode = "auto"
        self.range.set_camera_mode(s.camera_mode)
        self.range.set_cutaway(s.cutaway)
        self.range.set_auto_cycle(s.auto_cycle)
        self._apply_slow()
        self.view = Viewport(app)
        self.effects = None
        self._effects_scale = None
        self.build_error: str | None = None
        self._model_name = ""               # the gun's appearance.model, as last looked for
        self._model_load: dict | None = None    # the one being read: {"done", "model" or "error"}, filled in by its thread
        self.model_error = ""
        self._gun_revision = -1
        self._built_gun: dict | None = None
        self._pending: tuple | None = None
        self._result = None
        self._shown_run = None
        self._moving = False
        self._visible_frame = -1
        self._seeking = False
        self._seek_wanted: float | None = None
        self._seek_at = 0.0
        self._log_t: list[float] = []
        self._log_sim: list[float] = []
        self.duration = 0.0
        session = app.session
        session.want_plume = lambda: True
        session.rounds_at_next_shot = self.rounds_at_next_shot
        session.on_launch = self.launch
        session.on_sound = self._sound_ready

    # ---- the session's hooks ----

    def rounds_at_next_shot(self):
        try:
            return self.range.rounds_at_next_shot()
        except Exception:
            return None

    def _sound_ready(self, data: dict) -> None:
        session = self.app.session
        player = self.app.player
        fresh_shot = session._launch is not None
        action = session.current.main.get("action") if session.current and not fresh_shot else None
        player.load(data, action.get("shot_times") if action else None)
        if not fresh_shot and self.app.ws.settings.sound_on and self._result is not None:
            self.app.sound_panel.play()      # a change to the settings: hear it again from the new place

    def launch(self, run, plume) -> None:
        """The shot, its plume and its sound are all in. Start once the sound has been mixed, or nearly."""
        s = self.app.ws.settings
        self._show_gun(run.gun)
        result = wrap(run.main)
        if run.main["left_muzzle"] and plume is not None:
            result.plume = wrap(plume)
        self._shown_run = run
        times = (run.main.get("action") or {}).get("shot_times")
        if self._visible_frame < self.app.frame - 1:
            self._result = result
            self.app.session.loading_solvers = False
            if s.sound_on:
                self.app.sound_panel.play()
            return
        if s.sound_on:
            self.app.player.prepare(times)
        self._pending = (result, times, time.monotonic() + MAX_WAIT)
        self.app.session.loading_solvers = False

    def show_run(self, run) -> None:
        """An earlier shot again, from the history."""
        session = self.app.session
        session.current = run
        session._launch = None      # a shot still being worked out goes to the history, without taking over from this one
        if self.app.ws.settings.sound_on:
            session._start_sound(run.gun, run.burst, None)
        session.target_stale = True
        session.run_trajectory()
        self.launch(run, run.plume)

    def replay(self) -> None:
        self.app.session.replay(self.rounds_at_next_shot())

    def _show_gun(self, gun: dict) -> None:
        if gun is self._built_gun:
            return
        self._built_gun = gun
        self.range.set_gun(wrap(gun))
        self.view.dirty = True

    def _on_shot(self, result) -> None:
        if self._seeking:
            return
        self._log_t, self._log_sim = [], []
        self.duration = 0.0
        self._result = result
        player = self.app.player
        player.stop_sync()
        s = self.app.ws.settings
        session = self.app.session
        if s.sound_on and session.sound is not None and player.shot is not None and self._shown_run is not None and session._sound_gun is self._shown_run.gun:
            player.stretch = s.stretch
            player.environment = s.environment
            player.protection = s.protection
            times = result.action.shot_times if result.action is not None else None
            player.start_sync(times or [0.0], level=s.level_mode, full_scale_db=s.full_scale_db, volume=s.volume, drive=s.drive_db)

    def _on_clock(self, t_sim: float, rate: float) -> None:
        if not self._seeking:
            self.app.player.sync_to(t_sim, rate)

    def _changed(self) -> None:
        self.view.dirty = True

    # ---- other panels' questions ----

    def muzzle_x(self):
        """Where the muzzle is from the breech face, for the loading readout."""
        layout = self.range.layout if self.range.rifle is not None else None
        return layout.muzzleX if layout is not None else None

    def wants_frames(self) -> bool:
        return self._visible_frame >= self.app.frame - 1 and (
            self._moving or self._pending is not None or self._seek_wanted is not None or self._model_load is not None)

    def stop_audio(self) -> None:
        self.app.player.stop()

    # ---- each frame ----

    def _apply_slow(self) -> None:
        s = self.app.ws.settings
        self.range.set_slow_motion(0 if s.real_time else slow_seconds(s.slow))

    def _sync_gun(self) -> None:
        ws = self.app.ws
        if ws.revision == self._gun_revision or self.range.busy or self._pending is not None:
            return
        self._gun_revision = ws.revision
        if self.app.session.error:
            return
        try:
            self._built_gun = None
            self._show_gun(ws.snapshot())
            self.build_error = None
        except Exception as e:      # some dimensions are valid to the simulator and impossible to draw
            self.build_error = f"Can't draw this gun: {e}"

    def _sync_model(self) -> None:
        """The gun's own 3D model, read on a thread: a big one takes a few seconds."""
        ws = self.app.ws
        name = str((ws.gun.get("appearance") or {}).get("model") or "")
        if name != self._model_name:
            self._model_name = name
            self._model_load = None
            self.model_error = ""
            self.range.set_custom(None)
            self.view.dirty = True
            if name:
                root = Path(__file__).resolve().parents[3]
                path = find(name, ws.path.parent if ws.path else None, Path.cwd(), root)
                if path is None:
                    self.model_error = f"Can't find the 3D model {name}"
                else:
                    load = self._model_load = {"done": False}

                    def read():
                        try:
                            load["model"] = CustomModel(path)
                        except Exception as e:
                            load["error"] = f"Can't use {path.name}: {e}"
                        load["done"] = True
                    threading.Thread(target=read, daemon=True, name="3D model").start()
        load = self._model_load
        if load is not None and load["done"]:
            self._model_load = None
            self.model_error = load.get("error", "")
            if "model" in load:
                try:
                    self.range.set_custom(load["model"])
                except Exception as e:
                    self.model_error = f"Can't line up {name}: {e}"
            self.view.dirty = True

    def reload_model(self) -> None:
        """Read the model again, its file or its rig having changed."""
        self._model_name = ""

    def _tick(self, dt: float) -> None:
        r = self.range
        if self._pending is not None:
            result, times, deadline = self._pending
            s = self.app.ws.settings
            if not s.sound_on or self.app.player.is_ready(times) or time.monotonic() > deadline:
                self._pending = None
                r.frozen = False
                r.fire(result)
                self.view.dirty = True
        if self._seek_wanted is not None and time.monotonic() >= self._seek_at:
            self._seek(self._seek_wanted)
        before = r.T
        self._moving = bool(r.tick(dt))
        if self._moving:
            self.view.dirty = True
        if r.shot is not None and r.T > before:
            self._log_t.append(r.T)
            self._log_sim.append(r.tSim)
            self.duration = max(self.duration, r.T)

    def _seek(self, t: float) -> None:
        self._seek_wanted = None
        self._seek_at = time.monotonic() + SEEK_EVERY
        if self._result is None:
            return
        self._seeking = True
        try:
            self.app.player.stop_sync()
            self.range.seek(self._result, t)
            self.view.dirty = True
        finally:
            self._seeking = False

    def _draw(self, aspect: float) -> None:
        app = self.app
        settings = app.ws.settings
        if self.effects is None or self._effects_scale != settings.smoke_scale:
            from ..gfx.volume import VolumeEffects
            self.effects = VolumeEffects(app.gl, settings.smoke_scale)
            self._effects_scale = settings.smoke_scale
        scene = self.range.scene(aspect)
        overlay = None
        if scene.effects is not None and self.effects.set(scene.effects):
            eye, clip = scene.camera.eye, scene.clipPlane

            def overlay(target, view_proj):
                self.effects.draw(target, view_proj, eye, clip)
        app.renderer.render(self.view.target, scene.camera, scene.items, scene.clipPlane, scene.pointLight, overlay)
        self.view.dirty = False

    # ---- the panel ----

    def gui(self) -> None:
        self._visible_frame = self.app.frame
        self._sync_gun()
        self._sync_model()
        self._tick(imgui.get_io().delta_time)
        self._controls()
        avail = imgui.get_content_region_avail()
        timeline = imgui.get_frame_height() + imgui.get_style().item_spacing.y
        view = self.view
        aspect = view.place("##range", (avail.x, max(avail.y - timeline, 40)))
        d = view.drag()
        if d:
            self.range.orbit(*d)
            view.dirty = True
        wheel = view.wheel()
        if wheel:
            self.range.zoom_by(-wheel * 100)
            view.dirty = True
        if view.double_clicked():
            self.range.reset_view()
            view.dirty = True
        if self.range.rifle is None and self.build_error is None:
            text_dim("Fix the gun's problems to see it here.")
            return
        if view.dirty and self.range.rifle is not None:
            try:
                self._draw(aspect)
            except Exception as e:      # a pose the scene can't work out shouldn't take the window down
                self.build_error = f"Can't draw this moment: {e}"
                view.dirty = False
        view.show()
        self._overlay()
        self._timeline()

    def _controls(self) -> None:
        app = self.app
        r = self.range
        s = app.ws.settings
        gun = app.ws.gun
        kind = gun["action"]["type"]
        font = imgui.get_font_size()

        imgui.begin_disabled(app.session.current is None or self._pending is not None)
        if imgui.button(icons.ICON_FA_ROTATE_RIGHT):
            self.replay()
        imgui.end_disabled()
        tooltip("Show the last shot again.")
        imgui.same_line(0, 3)
        imgui.begin_disabled(r.shot is None)
        if imgui.button(icons.ICON_FA_PLAY if r.frozen else icons.ICON_FA_PAUSE):
            r.frozen = not r.frozen
        imgui.end_disabled()
        tooltip("Resume." if r.frozen else "Hold this moment. Drag to look around it.")
        imgui.same_line(0, 10)

        pistol = (gun.get("appearance") or {}).get("style") in ("1911", "beretta", "polymer") and kind != "revolver"
        cycle_label = "Cock hammer" if kind == "revolver" else "Rack slide" if pistol else "Cycle bolt"
        imgui.begin_disabled(kind == "rotary" or r.cycle is not None or r.reload is not None or r.rifle is None)
        if imgui.button(cycle_label):
            r.start_cycle()
            self.view.dirty = True
        imgui.end_disabled()
        tooltip("Cock the hammer: the hand turns the next chamber up under it" if kind == "revolver" else "Work the bolt: eject and chamber a new round (clears a jam)")
        imgui.same_line(0, 3)
        imgui.begin_disabled(r.cycle is not None or r.reload is not None or r.rifle is None)
        if imgui.button("Reload"):
            r.start_reload()
            self.view.dirty = True
        imgui.end_disabled()
        if kind == "revolver":
            tooltip("Open the loading gate and reload a chamber at a time" if (gun.get("feed") or {}).get("loading") == "gate"
                    else "Swing the cylinder out, eject, and speedload it")
        else:
            tooltip("Change the magazine (or belt) for a full one.")

        self._next_group(14, font * 7.5)
        new_mode = widgets.combo("##camera", s.camera_mode, CAMERAS, font * 7.5)
        if new_mode != s.camera_mode:
            s.camera_mode = new_mode
            r.set_camera_mode(new_mode)
            self.view.dirty = True
        tooltip("Where the camera goes. Director moves it with the action.")
        self._next_group(8, font * 5.5)
        pressed, cut = imgui.checkbox("Cutaway", s.cutaway)
        if pressed:
            s.cutaway = cut
            r.set_cutaway(cut)
            self.view.dirty = True
        tooltip("Cut the gun in half lengthwise to see the bore, the bolt and the round.")
        self._next_group(8, font * 6.5)
        pressed, auto = imgui.checkbox("Auto cycle", s.auto_cycle)
        if pressed:
            s.auto_cycle = auto
            r.set_auto_cycle(auto)
        tooltip("Work a manual bolt after each shot by itself.")

        self._next_group(14, font * (6 if s.real_time else 13))
        pressed, real = imgui.checkbox("Real time", s.real_time)
        if pressed:
            s.real_time = real
            self._apply_slow()
        tooltip("Play the shot as fast as it happens. Otherwise it's slowed so you can see it.")
        if not s.real_time:
            imgui.same_line(0, 6)
            imgui.set_next_item_width(font * 5)
            changed, v = imgui.slider_float("##slow", s.slow, 0.0, 1.0, "")
            if changed:
                s.slow = v
                self._apply_slow()
            tooltip("Display seconds per simulated millisecond while the projectile is in the bore.")
            imgui.same_line(0, 6)
            widgets.text_dim(f"{slow_seconds(s.slow):.2g} s/ms")

    @staticmethod
    def _next_group(gap: float, width: float) -> None:
        """Beside the last control if the next group fits, on a line of its own if it doesn't."""
        imgui.same_line(0, gap)
        if imgui.get_content_region_avail().x < width:
            imgui.new_line()

    def _overlay(self) -> None:
        view = self.view
        r = self.range
        pad = 10.0
        if self.build_error:
            view.text_panel(pad, pad, [(self.build_error, theme.u32("bad"))])
            return
        if r.rifle is None:
            return
        try:
            hud = r.hud()
        except Exception:
            return
        lines = [(hud.title or "", theme.u32("text"))] if hud.title else []
        lines += [(f"{k}: {v}", theme.u32("dim", 1.0)) for k, v in (hud.rows or []) if v not in ("", None)]
        top = view.text_panel(pad, pad, lines) if lines else 0.0
        session = self.app.session
        status = None
        if self._model_load is not None:
            status = "Loading the 3D model..."
        elif self._pending is not None:
            status = "Mixing the sound..."
        elif session.loading_solvers:
            status = "Loading the solvers: the first shot of a session takes a little longer."
        elif session.jobs.busy("simulate"):
            status = "Simulating the shot..."
        if status:
            view.text_panel(pad, pad + top + 6, [(status, theme.u32("accent"))])
        warnings = list(r.rifle.warnings or []) + ([self.model_error] if self.model_error else [])
        if r.custom is not None and r.custom.credit and not warnings:
            view.text_panel(pad, view.size.y - imgui.get_text_line_height_with_spacing() - 14 - pad,
                            [(f"3D model: {r.custom.credit}", theme.u32("dim", 1.0))])
        if warnings:
            height = (imgui.get_text_line_height_with_spacing()) * len(warnings) + 14
            view.text_panel(pad, view.size.y - height - pad, [(str(w), theme.u32("warn")) for w in warnings])

    def _timeline(self) -> None:
        r = self.range
        if r.shot is None and not self.duration:
            imgui.begin_disabled()
            imgui.set_next_item_width(-1)
            imgui.slider_float("##time", 0.0, 0.0, 1.0, "Fire to see the shot")
            imgui.end_disabled()
            return
        font = imgui.get_font_size()
        imgui.set_next_item_width(-font * 9.5)
        top = max(self.duration, r.T, 1e-3)
        changed, t = imgui.slider_float("##time", float(r.T), 0.0, float(top), "%.2f s")
        rect_min, rect_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        if changed:
            r.frozen = True
            self._seek_wanted = t
        tooltip("The shot, in the time it takes to show. Drag to go back to any moment.")
        self._event_marks(rect_min, rect_max, top)
        imgui.same_line()
        if r.shot is not None and r.tSim:
            text_dim(self._sim_text(r.tSim))

    @staticmethod
    def _sim_text(t: float) -> str:
        return f"{t * 1e3:.3f} ms simulated" if t < 1 else f"{t:.3f} s simulated"

    def _event_marks(self, rect_min, rect_max, top: float) -> None:
        """Ticks on the timeline for what the action did, with their names on hover."""
        result = self._result
        if result is None or result.action is None or not self._log_t:
            return
        events = result.action.events or []
        if not events:
            return
        dl = imgui.get_window_draw_list()
        sim = np.array(self._log_sim)
        t = np.array(self._log_t)
        col = theme.u32("dim", 0.8)
        mouse = imgui.get_mouse_pos()
        over = rect_min.y <= mouse.y <= rect_max.y
        near = None
        width = rect_max.x - rect_min.x - 16
        for e in events[:200]:
            if e.time is None or e.time > sim[-1]:
                continue
            x = rect_min.x + 8 + width * float(np.interp(e.time, sim, t)) / top
            dl.add_line(imgui.ImVec2(x, rect_max.y - 5), imgui.ImVec2(x, rect_max.y), col, 1.0)
            if over and abs(mouse.x - x) < 4:
                near = e
        if near is not None:
            imgui.begin_tooltip()
            imgui.text_unformatted(f"{near.name}: {self._sim_text(near.time)}")
            imgui.end_tooltip()

