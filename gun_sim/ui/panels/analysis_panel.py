"""Reading a shot: a scope with any channels in linked panes, the bore's own charts, the muzzle device, the blast."""

from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np
from imgui_bundle import imgui, implot
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import portable_file_dialogs as pfd

from .. import theme, units, widgets
from ..widgets import text_dim, tooltip


@dataclass(frozen=True)
class Channel:
    id: str
    label: str
    group: str
    pane: str         # channels in a pane share a y axis, so a pane holds one kind of quantity
    keys: tuple       # where the series is in a result
    x_keys: tuple
    slot: int         # its colour: fixed, so it doesn't change with what else is shown


BORE = ("time",)
ACTION = ("action", "time")
BED = ("grain_bed", "t")
GAP = ("gap", "t")

CHANNELS = [
    Channel("breech", "Breech pressure", "Bore", "pressure", ("breech_pressure",), BORE, 0),
    Channel("base", "Base pressure", "Bore", "pressure", ("base_pressure",), BORE, 1),
    Channel("velocity", "Projectile velocity", "Bore", "velocity", ("velocity",), BORE, 0),
    Channel("travel", "Projectile travel", "Bore", "length", ("travel",), BORE, 0),
    Channel("lit", "Charge alight", "Burn", "share", ("grain_bed", "lit"), BED, 2),
    Channel("burnt", "Charge burnt", "Burn", "share", ("grain_bed", "burnt"), BED, 3),
    Channel("gap", "Cylinder gap flow", "Burn", "flow", ("gap", "mdot"), GAP, 4),
    Channel("recoil", "Gun recoil", "Action", "length", ("action", "recoil"), ACTION, 1),
    Channel("bolt", "Bolt travel", "Action", "length", ("action", "bolt"), ACTION, 2),
    Channel("recoil_velocity", "Recoil velocity", "Action", "velocity", ("action", "recoil_velocity"), ACTION, 1),
    Channel("bolt_velocity", "Bolt velocity", "Action", "velocity", ("action", "bolt_velocity"), ACTION, 2),
    Channel("pitch", "Muzzle rise", "Action", "angle", ("action", "pitch"), ACTION, 3),
    Channel("force", "Force on the gun", "Action", "force", ("action", "force"), ACTION, 4),
    Channel("shoulder", "Force on the shooter or mount", "Action", "force", ("action", "shoulder_force"), ACTION, 5),
    Channel("gas", "Gas cylinder pressure", "Action", "pressure", ("action", "gas_pressure"), ACTION, 6),
    Channel("hammer", "Hammer angle", "Action", "angle", ("action", "hammer"), ACTION, 7),
    Channel("cylinder", "Cylinder turned", "Action", "count", ("action", "cylinder"), ACTION, 2),
    Channel("drive", "Drive", "Action", "count", ("action", "drive"), ACTION, 6),
    Channel("feed", "Feed", "Action", "count", ("action", "feed"), ACTION, 5),
]
GROUPS = ("Bore", "Burn", "Action")
DEFAULT_ON = ("breech", "base", "velocity")


def pane_unit(pane: str, system: str) -> tuple[str, float]:
    """(label, SI per display unit) of a pane's y axis."""
    if pane == "pressure":
        return units.unit("pressure", system)[:2]
    if pane == "velocity":
        return units.unit("velocity", system)[:2]
    if pane == "length":
        return units.unit("length_mm", system)[:2]
    if pane == "force":
        return units.unit("force", system)[:2]
    return {"angle": ("mrad", 1e-3), "share": ("%", 0.01), "flow": ("g/s", 1e-3), "count": ("", 1.0)}.get(pane, ("", 1.0))


PANE_TITLE = {"pressure": "Pressure", "velocity": "Velocity", "length": "Distance", "force": "Force", "angle": "Angle", "share": "Share of the charge",
              "flow": "Mass flow", "count": "Count"}

# Device field colours, low pressure to high. They only ever get lighter, so the field still reads without colour vision.
HEAT = np.array([[0.05, 0.07, 0.25], [0.29, 0.1, 0.5], [0.68, 0.15, 0.42], [0.96, 0.45, 0.2], [0.99, 0.85, 0.35], [1, 1, 0.85]], dtype=np.float32)
ATMOSPHERE = 101325.0
HEAT_DECADES = 2.6    # the ramp runs from one atmosphere up this many powers of ten


def heat(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0) * (len(HEAT) - 1)
    i = np.minimum(v.astype(int), len(HEAT) - 2)
    f = (v - i)[..., None]
    return HEAT[i] * (1 - f) + HEAT[i + 1] * f


def model_spec(slot: int, main: bool):
    """A channel's colour, in a lighter shade for the model it's being compared with."""
    spec = implot.Spec()
    spec.line_color = theme.series(slot, 1.0 if main else 0.45)
    spec.line_weight = 2.0 if main else 1.5
    return spec


class AnalysisPanel:
    def __init__(self, app):
        self.app = app
        scope = app.ws.settings.scope
        self.on: set[str] = set(scope.get("on", DEFAULT_ON))
        self.show_lumped = scope.get("show_lumped", False)
        self._fit = True
        self._cache: dict = {}
        self._run_seen = None
        self._snap = 0
        self._device_tex = None
        self._device_key = None
        self._dialog = None

    # ---- data ----

    def _series(self, run, model: str, ch: Channel, system: str):
        """(x in ms, y in display units), or None if this shot doesn't have it."""
        key = (run.id, id(run.result(model).get("action")), model, ch.id, system)
        if key in self._cache:
            return self._cache[key]
        x = run.array(model, *ch.x_keys)
        y = run.array(model, *ch.keys)
        out = None
        if x is not None and y is not None and len(x) and len(y):
            n = min(len(x), len(y))
            _, per = pane_unit(ch.pane, system)
            out = (x[:n] * 1e3, y[:n] / per)
        self._cache[key] = out
        return out

    def _available(self, run) -> dict[str, list[str]]:
        """{channel id: models that have it}."""
        out: dict[str, list[str]] = {}
        for ch in CHANNELS:
            for r in run.results:
                if self._series(run, r["model"], ch, self.app.system) is not None:
                    out.setdefault(ch.id, []).append(r["model"])
        return out

    # ---- the panel ----

    def gui(self) -> None:
        run = self.app.session.current
        if run is None:
            widgets.text_wrapped_dim("Fire to see the shot here: pressure, velocity, recoil, the bolt, the sound and anything else the simulator works out.")
            return
        if run.id != self._run_seen:
            self._run_seen = run.id
            self._fit = True
            self._cache = {k: v for k, v in self._cache.items() if k[0] == run.id or k[0] in {o.id for o in self.app.compare_panel.overlays()}}
        if imgui.begin_tab_bar("views", imgui.TabBarFlags_.draw_selected_overline):
            if imgui.begin_tab_item("Scope")[0]:
                self._scope(run)
                imgui.end_tab_item()
            if imgui.begin_tab_item("Bore")[0]:
                self._bore(run)
                imgui.end_tab_item()
            if imgui.begin_tab_item("Recoil")[0]:
                self._recoil(run)
                imgui.end_tab_item()
            device = next((r for r in run.results if r.get("device")), None)
            if device and imgui.begin_tab_item("Muzzle device")[0]:
                self._device(device, run)
                imgui.end_tab_item()
            if self.app.session.sound and imgui.begin_tab_item("Blast")[0]:
                self._blast()
                imgui.end_tab_item()
            imgui.end_tab_bar()
        self._poll_dialog()

    # ---- scope ----

    def _scope(self, run) -> None:
        avail = self._available(run)
        font = imgui.get_font_size()
        imgui.begin_child("channels", (font * 13.5, 0), imgui.ChildFlags_.resize_x)
        for group in GROUPS:
            rows = [c for c in CHANNELS if c.group == group and c.id in avail]
            if not rows:
                continue
            imgui.separator_text(group)
            for ch in rows:
                pressed, value = imgui.checkbox(ch.label, ch.id in self.on)
                if pressed:
                    (self.on.add if value else self.on.discard)(ch.id)
                    self.app.ws.settings.scope["on"] = sorted(self.on)
                    self._fit = True
        imgui.separator()
        if len(run.results) > 1:
            _, self.show_lumped = imgui.checkbox("Show the quick model too", self.show_lumped)
            self.app.ws.settings.scope["show_lumped"] = self.show_lumped
            tooltip("Draws the lumped model's curves beside the fluid model's, in a lighter shade.")
        if imgui.button(f"{icons.ICON_FA_EXPAND} Fit"):
            self._fit = True
        imgui.same_line()
        if imgui.button(f"{icons.ICON_FA_FILE_CSV} CSV"):
            self.export_csv()
        tooltip("Save the ticked channels as a spreadsheet.")
        imgui.end_child()
        imgui.same_line()

        chosen = [c for c in CHANNELS if c.id in self.on and c.id in avail]
        panes: dict[str, list[Channel]] = {}
        for c in chosen:
            panes.setdefault(c.pane, []).append(c)
        if not panes:
            imgui.begin_child("empty")
            text_dim("Tick a channel on the left.")
            imgui.end_child()
            return

        system = self.app.system
        overlays = self.app.compare_panel.overlays()
        models = [r["model"] for r in run.results]
        main = run.main["model"]
        shown_models = models if self.show_lumped else [main]
        t_end = 0.0
        for c in chosen:
            s = self._series(run, main, c, system)
            if s is not None and len(s[0]):
                t_end = max(t_end, float(s[0][-1]))

        flags = implot.SubplotFlags_.link_all_x.value
        # Scrolls only when the panes wouldn't be readable in the room there is. Only the bottom pane has a time axis.
        height = max(imgui.get_content_region_avail().y, font * (5.5 * len(panes) + 2.5))
        imgui.begin_child("panes")
        if implot.begin_subplots("##scope", len(panes), 1, (-1, height), flags):
            for number, (pane, channels) in enumerate(panes.items()):
                unit, _ = pane_unit(pane, system)
                last = number == len(panes) - 1
                series = len(channels) * len(shown_models) + len(overlays)
                plot_flags = implot.Flags_.no_title.value | (0 if series > 1 else implot.Flags_.no_legend.value)
                if implot.begin_plot(f"##{pane}", (-1, 0), plot_flags):
                    # The time axis is shared: only the bottom pane spends room on it.
                    x_flags = 0 if last else implot.AxisFlags_.no_tick_labels.value | implot.AxisFlags_.no_label.value
                    implot.setup_axes("time (ms)" if last else "", f"{PANE_TITLE[pane]} ({unit})" if unit else PANE_TITLE[pane], x_flags)
                    implot.setup_legend(implot.Location_.north_east, implot.LegendFlags_.none)
                    if self._fit:
                        implot.setup_axis_limits(implot.ImAxis_.x1, 0, max(t_end, 1e-3), imgui.Cond_.always)
                        implot.setup_axis(implot.ImAxis_.y1, None, implot.AxisFlags_.auto_fit)
                    for ch in channels:
                        for model in shown_models:
                            s = self._series(run, model, ch, system)
                            if s is None:
                                continue
                            lighter = model != main
                            name = ch.label if not lighter else f"{ch.label} ({model})"
                            implot.plot_line(name, s[0], s[1], model_spec(ch.slot, not lighter))
                        for n, other in enumerate(overlays):
                            s = self._series(other, other.main["model"], ch, system) if other.result(other.main["model"]) else None
                            if s is None:
                                continue
                            spec = implot.Spec()
                            spec.line_color = theme.series(ch.slot, 0.35)
                            spec.line_weight = 1.5
                            implot.plot_line(f"{ch.label} (run {other.id})", s[0], s[1], spec)
                    self._cursor(run, channels, shown_models, unit)
                    self._markers(run)
                    implot.end_plot()
            implot.end_subplots()
        imgui.end_child()
        self._fit = False

    def _markers(self, run) -> None:
        """Where the projectile left the muzzle."""
        t = run.main.get("muzzle_time")
        if t:
            spec = implot.Spec()
            spec.line_color = theme.color("faint")
            spec.line_weight = 1.0
            implot.plot_inf_lines("##exit", np.array([t * 1e3]), spec)

    def _cursor(self, run, channels, models, unit: str) -> None:
        if not implot.is_plot_hovered():
            return
        t = implot.get_plot_mouse_pos().x
        imgui.begin_tooltip()
        text_dim(f"{t:.3f} ms")
        for ch in channels:
            for model in models:
                s = self._series(run, model, ch, self.app.system)
                if s is None or not s[0][0] <= t <= s[0][-1]:
                    continue
                y = float(np.interp(t, s[0], s[1]))
                name = ch.label if model == run.main["model"] else f"{ch.label} ({model})"
                imgui.text_unformatted(f"{name}: {widgets.nice(y, 5)} {unit}".rstrip())
        imgui.end_tooltip()

    # ---- other views ----

    def _bore(self, run) -> None:
        system = self.app.system
        pl, pp = units.unit("pressure", system)[:2]
        vl, vp = units.unit("velocity", system)[:2]
        ml, mp = units.unit("length_mm", system)[:2]
        bed = next((r for r in run.results if r.get("grain_bed")), None)
        fluid = next((r for r in run.results if r.get("profiles")), None)
        cols = 2 + (1 if bed else 0)
        if implot.begin_subplots("##bore", 1, cols, (-1, -1)):
            if implot.begin_plot("Velocity along the bore"):
                implot.setup_axes(f"travel ({ml})", f"velocity ({vl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                for r in run.results:
                    implot.plot_line(r["model"], run.array(r["model"], "travel") / mp, run.array(r["model"], "velocity") / vp, model_spec(0, r["model"] == run.main["model"]))
                implot.end_plot()
            if implot.begin_plot("Pressure along the bore"):
                implot.setup_axes(f"position from the seated base ({ml})", f"pressure ({pl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                implot.setup_legend(implot.Location_.north_east)
                if fluid:
                    profiles = fluid["profiles"]
                    step = max(1, len(profiles) // 4)
                    for i, p in enumerate(profiles[::step][:4]):
                        implot.plot_line(f"{p['time'] * 1e3:.3f} ms", np.asarray(p["x"]) / mp, np.asarray(p["p"]) / pp, widgets.line_spec(i, 2.0))
                implot.end_plot()
            if bed and implot.begin_plot("Grain bed"):
                implot.setup_axes("time (ms)", "share of the charge (%)", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                b = bed["grain_bed"]
                t = np.asarray(b["t"]) * 1e3
                implot.plot_line("alight", t, np.asarray(b["lit"]) * 100, widgets.line_spec(2, 2.0))
                implot.plot_line("burnt", t, np.asarray(b["burnt"]) * 100, widgets.line_spec(3, 2.0))
                implot.end_plot()
            implot.end_subplots()

    def _recoil(self, run) -> None:
        results = [r for r in run.results if r.get("action")]
        if not results:
            text_dim("No recoil: the projectile didn't leave the muzzle.")
            return
        system = self.app.system
        shown = run.main if run.main.get("action") else results[0]
        a = shown["action"]
        stance = a["stance"]
        free = stance == "free"
        title = {"mount": "Force on the mount", "hands": "Force on the shooter's hands", "free": "Free recoil velocity"}.get(stance, "Force on the shooter's shoulder")
        fl, fp = units.unit("force", system)[:2]
        model = shown["model"]
        t = run.array(model, "action", "time") * 1e3
        revolver = a["kind"] == "revolver"
        fit = implot.AxisFlags_.auto_fit
        if implot.begin_subplots("##recoil", 1, 4 if revolver else 3, (-1, -1)):
            has_bolt = not revolver and a["kind"] != "bolt"
            if implot.begin_plot("Gun and bolt" if has_bolt else "Gun recoil", (-1, -1), 0 if has_bolt else implot.Flags_.no_legend.value):
                implot.setup_axes("time (ms)", "travel (mm)", fit, fit)
                implot.setup_legend(implot.Location_.north_east)
                implot.plot_line("gun recoil", t, run.array(model, "action", "recoil") * 1e3, widgets.line_spec(1, 2.0))
                if has_bolt:
                    implot.plot_line("bolt travel", t, run.array(model, "action", "bolt") * 1e3, widgets.line_spec(2, 2.0))
                implot.end_plot()
            if implot.begin_plot("Muzzle rise", (-1, -1), implot.Flags_.no_legend):
                implot.setup_axes("time (ms)", "rise (mrad)", fit, fit)
                implot.plot_line("muzzle rise", t, run.array(model, "action", "pitch") * 1e3, widgets.line_spec(3, 2.0))
                implot.end_plot()
            if revolver and implot.begin_plot("Cylinder", (-1, -1), implot.Flags_.no_legend):
                implot.setup_axes("time (ms)", "turned (chambers)", fit, fit)
                implot.plot_line("cylinder turned", t, run.array(model, "action", "cylinder"), widgets.line_spec(2, 2.0))
                implot.end_plot()
            if implot.begin_plot(title, (-1, -1), 0 if len(results) > 1 else implot.Flags_.no_legend.value):
                implot.setup_legend(implot.Location_.north_east)
                implot.setup_axes("time (ms)", "velocity (cm/s)" if free else f"force ({fl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                for r in results:
                    tt = run.array(r["model"], "action", "time") * 1e3
                    y = run.array(r["model"], "action", "recoil_velocity") * 100 if free else run.array(r["model"], "action", "shoulder_force") / fp
                    implot.plot_line(r["model"], tt, y, model_spec(1 if free else 5, r["model"] == model))
                implot.end_plot()
            implot.end_subplots()

    def _device_texture(self, device: dict, snap: int):
        gl = self.app.gl
        key = (id(device), snap)
        kind = np.asarray(device["kind"], dtype=np.int8)
        p = np.asarray(device["snapshots"][snap]["p"], dtype=np.float32)
        if self._device_key != key:
            colors = heat(np.log10(np.maximum(p, 1.0) * 1e3 / ATMOSPHERE) / HEAT_DECADES)
            colors[kind == 1] = np.array((70, 72, 78), dtype=np.float32) / 255
            colors[kind == 2] = np.array((150, 154, 160), dtype=np.float32) / 255
            vent = kind == 3
            colors[vent] = colors[vent] * 0.75 + 40 / 255
            whole = np.concatenate((colors[::-1], colors), axis=0)   # mirrored about the axis
            data = (np.clip(whole, 0, 1) * 255).astype(np.uint8)
            h, w = data.shape[:2]
            if self._device_tex is None or self._device_tex.size != (w, h):
                if self._device_tex is not None:
                    self._device_tex.release()
                self._device_tex = gl.texture((w, h), 3)
                self._device_tex.filter = (gl.NEAREST, gl.NEAREST)
            self._device_tex.write(data.tobytes(), alignment=1)
            self._device_key = key
        return self._device_tex

    def _device(self, r: dict, run) -> None:
        d = r["device"]
        snaps = d["snapshots"]
        if not snaps:
            text_dim("No snapshots from the muzzle device.")
            return
        self._snap = min(self._snap, len(snaps) - 1)
        imgui.set_next_item_width(imgui.get_font_size() * 14)
        _, self._snap = imgui.slider_int("Moment", self._snap, 0, len(snaps) - 1)
        imgui.same_line()
        dims = d["dims"]
        text_dim(f"{snaps[self._snap]['t'] * 1e3:.2f} ms after exit. {str(dims.get('type', '')).replace('_', ' ').capitalize()}, {dims.get('h', 0) * 1e3:.2f} mm cells.")
        tex = self._device_texture(d, self._snap)
        avail = imgui.get_content_region_avail()
        w = avail.x * 0.62
        aspect = tex.size[1] / max(tex.size[0], 1)
        h = min(w * aspect, avail.y - imgui.get_text_line_height_with_spacing())
        imgui.begin_group()
        imgui.image(imgui.ImTextureRef(tex.glo), (h / aspect, h))
        self._heat_scale(h / aspect)
        imgui.end_group()
        imgui.same_line()
        fl, fp = units.unit("force", self.app.system)[:2]
        if implot.begin_plot("Force on the device", (-1, -1), implot.Flags_.no_legend):
            implot.setup_axes("time after exit (ms)", f"force ({fl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            implot.plot_line("force", np.asarray(d["t"]) * 1e3, np.asarray(d["force"]) / fp, widgets.line_spec(0, 2.0))
            implot.end_plot()

    def _heat_scale(self, width: float) -> None:
        """What the field's colours stand for, as wide as the field."""
        system = self.app.system
        low = units.fmt(ATMOSPHERE, "pressure", system, 1)
        high = units.fmt(ATMOSPHERE * 10**HEAT_DECADES, "pressure", system, 0)
        spacing = imgui.get_style().item_spacing.x
        left = imgui.get_cursor_pos_x()
        text_dim(f"Pressure  {low}")
        imgui.same_line()
        bar = max(width - (imgui.get_cursor_pos_x() - left) - imgui.calc_text_size(high).x - spacing, 1.0)
        at = imgui.get_cursor_screen_pos()
        tall = imgui.get_text_line_height()
        draw = imgui.get_window_draw_list()
        parts = len(HEAT) - 1
        for n in range(parts):
            a = imgui.get_color_u32(imgui.ImVec4(*map(float, HEAT[n]), 1.0))
            b = imgui.get_color_u32(imgui.ImVec4(*map(float, HEAT[n + 1]), 1.0))
            draw.add_rect_filled_multi_color((at.x + bar * n / parts, at.y), (at.x + bar * (n + 1) / parts, at.y + tall), a, b, b, a)
        imgui.dummy((bar, tall))
        tooltip("Each step along the bar is the same factor of pressure, not the same amount. Grey is the device's metal.")
        imgui.same_line()
        text_dim(high)

    def _blast(self) -> None:
        sound = self.app.session.sound
        w = sound["waveform"]
        nf = sound["near_field"]
        if implot.begin_subplots("##blast", 1, 2, (-1, -1)):
            if implot.begin_plot("Sound at the listener", (-1, -1), implot.Flags_.no_legend):
                implot.setup_axes("time after the shot (ms)", "pressure (Pa)", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                implot.plot_line("pressure", np.asarray(w["time"]) * 1e3, np.asarray(w["pressure"]), widgets.line_spec(0, 1.5))
                implot.end_plot()
            if implot.begin_plot("Blast by radius"):
                implot.setup_axes("time after muzzle exit (ms)", "overpressure (kPa)", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                implot.setup_legend(implot.Location_.north_east)
                t = np.asarray(nf["time"])
                t0 = t[0] if len(t) else 0.0
                for i, radius in enumerate(nf["radii"][:8]):
                    implot.plot_line(f"{radius:.2f} m", (t - t0) * 1e3, np.asarray(nf["pressure"][i]) / 1e3, widgets.line_spec(i, 2.0))
                implot.end_plot()
            implot.end_subplots()

    # ---- export ----

    def export_csv(self) -> None:
        if self.app.session.current is None:
            self.app.ws.say("Fire first: there's nothing to export yet.", "warn")
            return
        name = self.app.ws.title.replace("/", "_")
        self._dialog = pfd.save_file("Save the charts", f"{name}.csv", ["CSV", "*.csv"])

    def _poll_dialog(self) -> None:
        if self._dialog is None or not self._dialog.ready(0):
            return
        path, self._dialog = self._dialog.result(), None
        if path:
            self.write_csv(path if path.lower().endswith(".csv") else path + ".csv")

    def write_csv(self, path: str) -> None:
        """The ticked channels of every model on one time base, blank past the end of a series."""
        run = self.app.session.current
        system = self.app.system
        columns = []
        for ch in CHANNELS:
            if ch.id not in self.on:
                continue
            for r in run.results:
                s = self._series(run, r["model"], ch, system)
                if s is not None:
                    unit, _ = pane_unit(ch.pane, system)
                    columns.append((f"{ch.label} {r['model']} ({unit})".replace(" ()", ""), s))
        if not columns:
            self.app.ws.say("Tick a channel to export.", "warn")
            return
        base = np.unique(np.concatenate([s[0] for _, s in columns]))
        if len(base) > 20000:
            base = base[:: len(base) // 20000]
        with open(path, "w", newline="", encoding="utf8") as f:
            out = csv.writer(f)
            out.writerow(["time (ms)", *[name for name, _ in columns]])
            values = [np.interp(base, s[0], s[1], left=np.nan, right=np.nan) for _, s in columns]
            for i, t in enumerate(base):
                out.writerow([f"{t:.6g}", *["" if np.isnan(v[i]) else f"{v[i]:.6g}" for v in values]])
        self.app.ws.say(f"Saved {len(columns)} channels to {path}.", "good")

    def wants_frames(self) -> bool:
        return False
