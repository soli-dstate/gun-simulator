"""The window: a docked workspace of native panels, drawn only when something changes."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from imgui_bundle import hello_imgui, imgui, immapp, implot
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import portable_file_dialogs as pfd

from .. import doctor, parallel
from . import fields, theme, widgets
from .audio.engine import ShotPlayer
from .audio.impact import ImpactSound
from .jobs import Jobs
from .panels import (analysis_panel, cartridge_panel, compare_panel, gun_panel, log_panel, palette, range_panel, results_panel,
                     sound_panel, study_panel, target_panel, trajectory_panel)
from .session import Session
from .workspace import Workspace

TITLE = "Gun Simulator"
MOD = "Cmd" if sys.platform == "darwin" else "Ctrl"     # ImGui swaps the two on a Mac: its key_ctrl is the Cmd key there
FILETYPES = ["Gun files (*.toml)", "*.toml", "All files", "*"]


def write_png(path: str, rgb: np.ndarray) -> None:
    """Rows top first, three bytes a pixel."""
    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def working_set_mb() -> float:
    """This process's memory, in MB. Workers are counted separately."""
    if sys.platform != "win32":
        return 0.0

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if ctypes.windll.psapi.GetProcessMemoryInfo(process(), ctypes.byref(c), c.cb):
        return c.WorkingSetSize / 1e6
    return 0.0


class App:
    def __init__(self, args):
        self.args = args
        self.ws = Workspace(Path(args.data) if args.data else None)
        self.session = Session(self.ws, Jobs())
        self.rows = widgets.FieldRows(self)
        self.problem_fields: set[str] = set()
        self._problem_revision = -1
        self.gl = None
        self.renderer = None
        self.frame = 0
        self.animating = False
        self.memory = 0.0
        self._memory_at = 0.0
        self._theme_applied = None
        self._scale_applied = None
        self._seen_structure = -1
        self._focus_next: str | None = None
        self._dialog = None
        self._shot_taken = False
        self._capture_to: str | None = None
        self._layout_to_apply: str | None = None

        self.player = ShotPlayer()
        self.impact = ImpactSound(self.player)

        self.gun_panel = gun_panel.GunPanel(self)
        self.results_panel = results_panel.ResultsPanel(self)
        self.range_panel = range_panel.RangePanel(self)
        self.cartridge_panel = cartridge_panel.CartridgePanel(self)
        self.target_panel = target_panel.TargetPanel(self)
        self.analysis_panel = analysis_panel.AnalysisPanel(self)
        self.study_panel = study_panel.StudyPanel(self)
        self.compare_panel = compare_panel.ComparePanel(self)
        self.sound_panel = sound_panel.SoundPanel(self)
        self.trajectory_panel = trajectory_panel.TrajectoryPanel(self)
        self.log_panel = log_panel.LogPanel(self)
        self.palette = palette.CommandPalette(self)

        self.script = None
        if args.script:
            spec = importlib.util.spec_from_file_location("gun_sim_ui_script", args.script)
            self.script = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.script)

        if args.gun:
            self.open_path(args.gun)
        elif args.preset:
            self.load_preset(args.preset)
        elif args.fresh or not self.ws.restore_session():
            self.ws.load_preset("example_rifle")
        if not self.ws.gun:
            self._start_without(args)

    # ---- things any panel can ask for ----

    @property
    def system(self) -> str:
        return self.ws.settings.system

    def focus_panel(self, name: str) -> None:
        self._focus_next = name

    def open_path(self, path: str) -> None:
        try:
            self.ws.load_file(path)
            self.ws.say(f"Opened {Path(path).name}.")
        except Exception as e:
            self.ws.say(f"Couldn't open {path}: {e}", "bad")

    def _start_without(self, args) -> None:
        """The gun asked for at the start couldn't be opened: the last session's, or the example, with the reason said last."""
        reason = self.ws.messages[-1] if self.ws.messages else None
        if args.fresh or not self.ws.restore_session():
            self.ws.load_preset("example_rifle")
        self.ws.path = self.ws.saved = None     # so Save can't write over the file that needs mending
        if reason:
            self.ws.say(reason[2], reason[1])

    def load_preset(self, key: str) -> None:
        try:
            self.ws.load_preset(key)
        except KeyError as e:
            self.ws.say(str(e), "bad")

    def new_recipe(self) -> None:
        self.gun_panel.open_recipe()
        self.focus_panel("Gun")

    def open_dialog(self) -> None:
        self._dialog = ("open", pfd.open_file("Open a gun", str(self.ws.user_guns), FILETYPES))

    def model_dialog(self) -> None:
        self._dialog = ("model", pfd.open_file("Use a 3D model for this gun", str(Path.home()), ["3D models (*.glb)", "*.glb"]))

    def set_model(self, path: str) -> None:
        """Draw the gun with this .glb file, or with its built-in shapes if path is empty."""
        ws = self.ws
        ws.commit()
        ws.gun.setdefault("appearance", {})["model"] = path
        ws.revision += 1
        ws.commit("Use a 3D model" if path else "Remove the 3D model")
        self.focus_panel("Range")

    def save(self) -> None:
        if self.ws.path is None:
            self.save_as()
            return
        path = self.ws.save_file()
        self.ws.say(f"Saved {path.name}.", "good")

    def save_as(self) -> None:
        self._dialog = ("save", pfd.save_file("Save the gun", str(self.ws.user_guns / f"{self.ws.title}.toml"), FILETYPES))

    def save_to_library(self) -> None:
        path = self.ws.save_to_library()
        self.ws.say(f"Saved to My guns as {path.stem}.", "good")

    def _dialogs(self) -> None:
        if not self._dialog:
            return
        kind, dialog = self._dialog
        if not dialog.ready(0):
            return
        self._dialog = None
        result = dialog.result()
        if kind == "open" and result:
            self.open_path(result[0])
        elif kind == "model" and result:
            self.set_model(result[0])
        elif kind == "save" and result:
            path = result if result.lower().endswith(".toml") else result + ".toml"
            self.ws.save_file(path)
            self.ws.say(f"Saved {Path(path).name}.", "good")

    def undo(self) -> None:
        label = self.ws.undo()
        if label:
            self.ws.say(f"Undid: {label}.")

    def redo(self) -> None:
        label = self.ws.redo()
        if label:
            self.ws.say(f"Redid: {label}.")

    def switch_layout(self, name: str) -> None:
        self._layout_to_apply = name

    # ---- each frame ----

    def before_gui(self) -> None:
        self.frame += 1
        if self.gl is None:
            import moderngl

            from .gfx.renderer import Renderer
            self.gl = moderngl.create_context()
            self.renderer = Renderer(self.gl)
        s = self.ws.settings
        if self._theme_applied != s.theme or self._scale_applied != s.ui_scale:
            self._theme_applied, self._scale_applied = s.theme, s.ui_scale
            theme.apply(s.theme, s.ui_scale)
        self.session.tick()
        self.player.tick()
        self._dialogs()
        if self.ws.structure != self._seen_structure:
            self._seen_structure = self.ws.structure
            self.session.gun_replaced()
        if self.ws.revision != self._problem_revision:
            self._problem_revision = self.ws.revision
            self.problem_fields = set()
            if self.session.error:
                try:
                    shown, _ = doctor.suspects(self.session.error, self.ws.gun)
                    self.problem_fields = {f"{s_}.{k}" for s_, k in shown}
                except Exception:
                    pass
        if self._layout_to_apply:
            hello_imgui.switch_layout(self._layout_to_apply)
            self._layout_to_apply = None
        self._shortcuts()
        self.palette.gui()
        if self._focus_next:
            hello_imgui.get_runner_params().docking_params.focus_dockable_window(self._focus_next)
            self._focus_next = None

        now = time.monotonic()
        if now - self._memory_at > 2.0:
            self._memory_at = now
            self.memory = working_set_mb()

        # Draw only as fast as something on screen needs.
        self.animating = self.range_panel.wants_frames() or self.target_panel.wants_frames()
        runner = hello_imgui.get_runner_params()
        runner.fps_idling.enable_idling = not (self.animating or self.session.busy or self.args.shot)
        if self.script:
            self.script.step(self, self.frame)

    def _shortcuts(self) -> None:
        io = imgui.get_io()
        if io.want_text_input and not io.key_ctrl:
            return
        ctrl = io.key_ctrl
        if ctrl and imgui.is_key_pressed(imgui.Key.k, False):
            self.palette.open()
        elif ctrl and not io.key_shift and imgui.is_key_pressed(imgui.Key.z, False):
            self.undo()
        elif ctrl and (imgui.is_key_pressed(imgui.Key.y, False) or (io.key_shift and imgui.is_key_pressed(imgui.Key.z, False))):
            self.redo()
        elif ctrl and imgui.is_key_pressed(imgui.Key.s, False):
            self.save_as() if io.key_shift else self.save()
        elif ctrl and imgui.is_key_pressed(imgui.Key.o, False):
            self.open_dialog()
        elif not io.want_text_input and imgui.is_key_pressed(imgui.Key.f5, False):
            self.session.fire()
        elif not (io.want_text_input or ctrl or io.nav_visible or imgui.is_popup_open("", imgui.PopupFlags_.any_popup_id)) and imgui.is_key_pressed(imgui.Key.space, False):
            self.sound_panel.play()

    # ---- the frame around the panels ----

    def toolbar(self) -> None:
        ws = self.ws
        s = ws.settings
        session = self.session
        imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + 2)

        # Which gun.
        imgui.set_next_item_width(imgui.get_font_size() * 16)
        if imgui.begin_combo("##gun", f"{icons.ICON_FA_GUN}  {ws.title}{' *' if ws.dirty else ''}", imgui.ComboFlags_.height_large):
            self.gun_menu_items()
            imgui.end_combo()
        widgets.tooltip(f"Choose a gun to start from. {MOD}+K searches everything.")

        imgui.same_line()
        imgui.begin_disabled(not ws.undo_label)
        if imgui.button(icons.ICON_FA_ROTATE_LEFT):
            self.undo()
        imgui.end_disabled()
        widgets.tooltip(f"Undo: {ws.undo_label}  ({MOD}+Z)" if ws.undo_label else "Nothing to undo")
        imgui.same_line(0, 2)
        imgui.begin_disabled(not ws.redo_label)
        if imgui.button(icons.ICON_FA_ROTATE_RIGHT):
            self.redo()
        imgui.end_disabled()
        widgets.tooltip(f"Redo: {ws.redo_label}  ({MOD}+Y)" if ws.redo_label else "Nothing to redo")

        imgui.same_line(0, 14)
        running = session.jobs.busy("simulate")
        label = f"{icons.ICON_FA_SPINNER}  Firing" if running else f"{icons.ICON_FA_BOLT}  Fire"
        imgui.begin_disabled(running)
        if widgets.primary_button(f"{label}##fire", (imgui.get_font_size() * 6.2, 0), "fire"):
            session.fire()
        imgui.end_disabled()
        widgets.tooltip("Run the full simulation and show the shot on the range. (F5)")

        limit = session.burst_limit()
        imgui.same_line()
        imgui.begin_disabled(limit <= 1)
        imgui.set_next_item_width(imgui.get_font_size() * 4.2)
        changed, burst = imgui.drag_int("##burst", session.burst(), 0.15, 1, limit, "%d shot" if session.burst() == 1 else "%d shots")
        if changed:
            s.burst = burst
        imgui.end_disabled()
        widgets.tooltip("How many shots per trigger pull." if limit > 1 else "A manual bolt fires one shot at a time.")

        # Right side.
        font = imgui.get_font_size()
        right = imgui.get_window_width() - font * 27.5
        imgui.same_line(max(imgui.get_cursor_pos_x(), right))
        widgets.text_dim("Detail")
        imgui.same_line()
        level = widgets.segmented("level", [
            (fields.ESSENTIALS, "Essentials", "What most what-if questions change. A dozen or so fields."),
            (fields.STANDARD, "Standard", "What a designer or handloader works with: case dimensions, burn rate, gas system, springs."),
            (fields.EVERYTHING, "Everything", "Every field the simulator has, down to hammer friction and solver limits."),
        ], s.level)
        if level != s.level:
            s.level = level
            s.section_levels.clear()
        imgui.same_line(0, 10)
        s.system = widgets.segmented("units", [("metric", "Metric"), ("imperial", "Imperial")], s.system)
        imgui.same_line(0, 10)
        if imgui.button(icons.ICON_FA_MAGNIFYING_GLASS):
            self.palette.open()
        widgets.tooltip(f"Find a parameter, a gun or an action. ({MOD}+K)")

    def gun_menu_items(self) -> None:
        if imgui.selectable(f"{icons.ICON_FA_WAND_MAGIC_SPARKLES}  New gun from a recipe...##recipe", False)[0]:
            self.new_recipe()
        imgui.separator()
        for category, guns in self.ws.library().items():
            if imgui.begin_menu(category):
                for key, gun in guns:
                    if imgui.menu_item_simple(gun.get("name", key)):
                        self.load_preset(key)
                imgui.end_menu()

    def menus(self) -> None:
        ws = self.ws
        if imgui.begin_menu("File"):
            if imgui.menu_item_simple("New gun from a recipe..."):
                self.new_recipe()
            if imgui.begin_menu("Library"):
                self.gun_menu_items()
                imgui.end_menu()
            imgui.separator()
            if imgui.menu_item_simple("Open...", f"{MOD}+O"):
                self.open_dialog()
            if imgui.begin_menu("Open recent", bool(ws.settings.recent)):
                for path in ws.settings.recent:
                    if imgui.menu_item_simple(path):
                        self.open_path(path)
                imgui.end_menu()
            imgui.separator()
            if imgui.menu_item_simple("Save", f"{MOD}+S"):
                self.save()
            if imgui.menu_item_simple("Save as...", f"{MOD}+Shift+S"):
                self.save_as()
            if imgui.menu_item_simple("Save to My guns"):
                self.save_to_library()
            imgui.separator()
            model = (ws.gun.get("appearance") or {}).get("model")
            if imgui.menu_item_simple("Use a 3D model..."):
                self.model_dialog()
            if imgui.menu_item_simple("Reload the 3D model", "", False, bool(model)):
                self.range_panel.reload_model()
            if imgui.menu_item_simple("Remove the 3D model", "", False, bool(model)):
                self.set_model("")
            imgui.separator()
            if imgui.menu_item_simple("Export the charts as CSV..."):
                self.analysis_panel.export_csv()
            if imgui.menu_item_simple("Export the sound as WAV...", "", False, self.session.sound is not None):
                self.sound_panel.export_wav()
            imgui.separator()
            if imgui.menu_item_simple("Quit"):
                hello_imgui.get_runner_params().app_shall_exit = True
            imgui.end_menu()
        if imgui.begin_menu("Edit"):
            if imgui.menu_item_simple(f"Undo {ws.undo_label or ''}".strip(), f"{MOD}+Z", False, bool(ws.undo_label)):
                self.undo()
            if imgui.menu_item_simple(f"Redo {ws.redo_label or ''}".strip(), f"{MOD}+Y", False, bool(ws.redo_label)):
                self.redo()
            imgui.separator()
            if imgui.menu_item_simple("Find...", f"{MOD}+K"):
                self.palette.open()
            imgui.separator()
            if imgui.menu_item_simple("Set the baseline to this gun", "", False, self.session.estimate is not None):
                self.session.set_baseline(ws.title)
            if imgui.menu_item_simple("Put everything back to the original", "", False, bool(ws.overrides())):
                ws.reset_all()
            imgui.end_menu()
        if imgui.begin_menu("Tools"):
            if imgui.menu_item_simple("Fire", "F5"):
                self.session.fire()
            imgui.separator()
            if imgui.menu_item_simple("Tune the action so it cycles"):
                self.session.tune_action()
            if imgui.menu_item_simple("Tune the burn rate to a velocity..."):
                self.study_panel.prepare_burn_rate()
            if imgui.menu_item_simple("Set the chamber to the case's volume"):
                self.results_panel.chamber_from_case()
            imgui.separator()
            if imgui.menu_item_simple("Goal seek..."):
                self.study_panel.prepare_seek(None)
            if imgui.menu_item_simple("Sweep..."):
                self.study_panel.prepare_sweep(None)
            imgui.end_menu()
        if imgui.begin_menu("View"):
            for name in LAYOUT_NAMES:
                if imgui.menu_item_simple(f"{name} layout", "", hello_imgui.current_layout_name() == name):
                    self.switch_layout(name)
            imgui.separator()
            s = ws.settings
            if imgui.menu_item_simple("Dark theme", "", s.theme == "dark"):
                s.theme = "dark"
            if imgui.menu_item_simple("Light theme", "", s.theme == "light"):
                s.theme = "light"
            imgui.set_next_item_width(imgui.get_font_size() * 6)
            changed, scale = imgui.slider_float("UI scale", s.ui_scale, 0.7, 2.0, "%.2f")
            if changed:
                s.ui_scale = round(scale * 20) / 20
            imgui.separator()
            changed, s.show_all = imgui.checkbox("Show fields that do nothing on this gun", s.show_all)
            changed, sharp = imgui.checkbox("Sharp smoke and shock waves", s.smoke_scale >= 1.0)
            if changed:
                s.smoke_scale = 1.0 if sharp else 0.5
            widgets.tooltip("Off draws the smoke at half resolution: blurrier, and much lighter on a slow graphics card.")
            imgui.end_menu()
        if imgui.begin_menu("Help"):
            imgui.push_text_wrap_pos(imgui.get_font_size() * 24)
            imgui.text_unformatted("Click a number to type. It takes any unit: 16 in, 62 gr, 1.5 ft + 3 mm.")
            imgui.text_unformatted("Drag a number to scrub. Shift goes faster and Alt slower.")
            imgui.text_unformatted("Right-click a field to pin, sweep or goal seek it.")
            imgui.text_unformatted(f"{MOD}+K finds any parameter, gun or action.")
            imgui.text_unformatted("F5 fires. Space plays the last shot's sound again.")
            imgui.pop_text_wrap_pos()
            imgui.end_menu()

    def status(self) -> None:
        session = self.session
        jobs = session.jobs.active()
        if session.loading_solvers:
            widgets.text_color("warn", f"{icons.ICON_FA_HOURGLASS_HALF} Loading the solvers. The first shot takes the longest.")
            imgui.same_line(0, 14)
        elif jobs:
            widgets.text_dim(f"{icons.ICON_FA_GEARS} " + ", ".join(j.label for j in jobs[:4]))
            imgui.same_line(0, 14)
        elif session.error:
            widgets.text_color("bad", f"{icons.ICON_FA_TRIANGLE_EXCLAMATION} This gun can't be simulated as it stands. See Problems in Results.")
            imgui.same_line(0, 14)
        elif self.ws.messages and self.ws.messages[-1][1] == "bad":
            widgets.text_color("bad", f"{icons.ICON_FA_TRIANGLE_EXCLAMATION} {self.ws.messages[-1][2]}")
            imgui.same_line(0, 14)
        else:
            widgets.text_dim("Ready")
            imgui.same_line(0, 14)
        lanes = parallel.running()
        fps = imgui.get_io().framerate
        right = f"Window {self.memory:.0f} MB    Workers {len(lanes)}    {fps:.0f} fps"
        imgui.same_line(imgui.get_window_width() - imgui.calc_text_size(right).x - imgui.get_font_size())
        widgets.text_dim(right)
        if lanes:
            widgets.tooltip("Worker processes running now: " + ", ".join(lanes) + ". They close by themselves after five idle minutes.")

    def capture(self, path: str) -> None:
        """The whole window to a PNG at the end of this frame."""
        self._capture_to = path

    def before_swap(self) -> None:
        if self._capture_to:
            path, self._capture_to = self._capture_to, None
            self._write_capture(path)
        if self.args.shot and not self._shot_taken and self.frame >= self.args.frames:
            self._shot_taken = True
            self._write_capture(self.args.shot)
            hello_imgui.get_runner_params().app_shall_exit = True

    def _write_capture(self, path: str) -> None:
        io = imgui.get_io()
        w = int(io.display_size.x * io.display_framebuffer_scale.x)
        h = int(io.display_size.y * io.display_framebuffer_scale.y)
        self.gl.screen.use()
        data = np.frombuffer(self.gl.screen.read((0, 0, w, h), 3), dtype=np.uint8).reshape(h, w, 3)[::-1]
        write_png(path, data)

    def on_exit(self) -> None:
        self.ws.commit()
        self.ws.write_session()
        self.player.close()
        self.session.shutdown()


# ---- layouts ----

MAIN, LEFT, RIGHT, BOTTOM = "MainDockSpace", "LeftSpace", "RightSpace", "BottomSpace"
LAYOUT_NAMES = ("Design", "Range", "Analysis", "Compare")


def _split(new: str, where: str, direction, ratio: float):
    return hello_imgui.DockingSplit(where, new, direction, ratio)


def _windows(app: App, placement: dict[str, str]) -> list:
    panels = [("Gun", app.gun_panel), ("Range", app.range_panel), ("Cartridge", app.cartridge_panel), ("Target", app.target_panel),
              ("Analysis", app.analysis_panel), ("Study", app.study_panel), ("Compare", app.compare_panel), ("Sound", app.sound_panel),
              ("Trajectory", app.trajectory_panel), ("Log", app.log_panel), ("Results", app.results_panel)]
    out = []
    for name, panel in panels:
        w = hello_imgui.DockableWindow(name, placement.get(name, MAIN), panel.gui, True, False)
        out.append(w)
    return out


def _layout(app: App, name: str, left: float, right: float, bottom: float, placement: dict[str, str]):
    d = hello_imgui.DockingParams()
    d.layout_name = name
    d.docking_splits = [_split(BOTTOM, MAIN, imgui.Dir.down, bottom), _split(LEFT, MAIN, imgui.Dir.left, left), _split(RIGHT, MAIN, imgui.Dir.right, right)]
    d.dockable_windows = _windows(app, placement)
    return d


def _placement(**where) -> dict:
    return {name: space for space, names in where.items() for name in names}


def layouts(app: App) -> list:
    design = _placement(LeftSpace=("Gun",), RightSpace=("Results",), BottomSpace=("Analysis", "Study", "Compare", "Sound", "Trajectory", "Log"),
                        MainDockSpace=("Range", "Cartridge", "Target"))
    return [_layout(app, "Design", 0.27, 0.27, 0.32, design),
            _layout(app, "Range", 0.2, 0.2, 0.26, design),
            _layout(app, "Analysis", 0.2, 0.22, 0.62, design),
            _layout(app, "Compare", 0.2, 0.22, 0.55, _placement(LeftSpace=("Gun",), RightSpace=("Results",),
                                                                BottomSpace=("Compare", "Study", "Analysis", "Sound", "Trajectory", "Log"),
                                                                MainDockSpace=("Range", "Cartridge", "Target")))]


def run(args) -> None:
    app = App(args)
    params = hello_imgui.RunnerParams()
    win = params.app_window_params
    win.window_title = TITLE
    win.window_geometry.size = (args.width, args.height)
    win.restore_previous_geometry = not args.shot

    win_params = params.imgui_window_params
    win_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
    win_params.enable_viewports = False
    win_params.show_menu_bar = True
    win_params.show_menu_app = False
    win_params.show_menu_view = False
    win_params.show_status_bar = True
    win_params.show_status_fps = False
    win_params.remember_status_bar_settings = False
    win_params.remember_theme = False

    params.ini_folder_type = hello_imgui.IniFolderType.absolute_path
    params.ini_filename = str(app.ws.folder / "layout.ini")
    params.ini_disable = bool(args.shot)
    params.remember_selected_alternative_layout = True

    params.fps_idling.enable_idling = True
    params.fps_idling.fps_idle = 12
    params.fps_idling.time_active_after_last_event = 0.4
    params.fps_idling.vsync_to_monitor = not args.shot

    layout = layouts(app)
    params.docking_params = layout[0]
    params.alternative_docking_layouts = layout[1:]

    cb = params.callbacks
    cb.load_additional_fonts = theme.load_fonts
    cb.setup_imgui_style = lambda: theme.apply(app.ws.settings.theme, app.ws.settings.ui_scale)
    cb.show_gui = app.before_gui
    cb.show_menus = app.menus
    cb.show_status = app.status
    cb.before_swap = app.before_swap
    cb.before_exit = app.on_exit
    options = hello_imgui.EdgeToolbarOptions()
    options.size_em = 2.6
    options.window_padding_em = imgui.ImVec2(0.6, 0.25)
    cb.add_edge_toolbar(hello_imgui.EdgeToolbarType.top, app.toolbar, options)

    addons = immapp.AddOnsParams()
    addons.with_implot = True
    immapp.run(params, addons)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="gun-simulator", description="Interior ballistics, recoil and sound, in a window.")
    p.add_argument("gun", nargs="?", help="a gun file (.toml) to open")
    p.add_argument("--preset", help="start with this preset")
    p.add_argument("--fresh", action="store_true", help="don't restore the last session")
    p.add_argument("--data", help="folder for settings and saved guns")
    p.add_argument("--width", type=int, default=1600, help=argparse.SUPPRESS)
    p.add_argument("--height", type=int, default=950, help=argparse.SUPPRESS)
    p.add_argument("--shot", help=argparse.SUPPRESS)      # write a PNG of the window here after --frames frames, then exit
    p.add_argument("--frames", type=int, default=30, help=argparse.SUPPRESS)
    p.add_argument("--script", help=argparse.SUPPRESS)    # a Python file whose step(app, frame) is called every frame: tests/ui_robot.py
    args = p.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
