"""What-if: find the value that gives an answer, or see how the answers change across a range of values."""

from __future__ import annotations

import math

import numpy as np
from imgui_bundle import imgui, implot
from imgui_bundle import icons_fontawesome_6 as icons

from ... import study
from .. import fields, theme, units, widgets
from ..fields import Field
from ..widgets import text_dim, tooltip

SEQUENTIAL_DARK = ["#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"]


def metric_unit(metric: str, system: str) -> tuple[str, float]:
    """(label, SI per display unit) of a study's answer."""
    kind = study.METRICS[metric][1]
    if kind in units.Q:
        return units.unit(kind, system)[:2]
    return {"fraction": ("%", 0.01), "time_ms": ("ms", 1e-3), "rpm": ("rpm", 1.0), "number": ("", 1.0)}.get(kind, ("", 1.0))


class FieldPicker:
    """A dropdown of the numeric parameters, with a filter."""

    def __init__(self):
        self.text = ""

    def gui(self, id_: str, current: Field | None, app, width: float) -> Field | None:
        out = current
        imgui.set_next_item_width(width)
        if imgui.begin_combo(id_, current.label if current else "Choose a parameter", imgui.ComboFlags_.height_large):
            if imgui.is_window_appearing():
                self.text = ""
                imgui.set_keyboard_focus_here()
            imgui.set_next_item_width(-1)
            _, self.text = imgui.input_text_with_hint("##filter", "Filter", self.text)
            gun = app.ws.gun
            rows = fields.search(self.text, gun, 60) if self.text.strip() else [
                f for f in fields.GUN_FIELDS if f.tier <= app.ws.settings.level and f.applies(gun)]
            last = None
            for f in rows:
                if f.choices is not None or f.flag:
                    continue
                if f.section != last:
                    last = f.section
                    imgui.separator_text(fields.SECTION_TITLE.get(f.section, f.section))
                if imgui.selectable(f"{f.label}##{f.path}", f is current)[0]:
                    out = f
                    imgui.close_current_popup()
            imgui.end_combo()
        return out


class StudyPanel:
    def __init__(self, app):
        self.app = app
        st = app.ws.settings.study
        self.mode = st.get("mode", "seek")
        self.full = bool(st.get("full", False))
        by_path = fields.BY_PATH
        self.seek_field: Field | None = by_path.get(st.get("seek_field", "propellant.burn_rate_coeff"))
        self.seek_metric = st.get("seek_metric", "muzzle_velocity")
        self.seek_target = float(st.get("seek_target", 0.0))
        self.seek_lo: float | None = None
        self.seek_hi: float | None = None
        self.x_field: Field | None = by_path.get(st.get("x_field", "propellant.charge_mass"))
        self.y_field: Field | None = by_path.get(st.get("y_field")) if st.get("y_field") else None
        self.x_range: tuple | None = None
        self.y_range: tuple | None = None
        self.x_steps = int(st.get("x_steps", 15))
        self.y_steps = int(st.get("y_steps", 9))
        self.two = bool(st.get("two", False))
        self.metric = st.get("metric", "muzzle_velocity")
        self.picked: tuple | None = None
        self._pick_seek = FieldPicker()
        self._pick_x = FieldPicker()
        self._pick_y = FieldPicker()
        self._colormap = None

    # ---- entry points from elsewhere ----

    def prepare_seek(self, f: Field | None) -> None:
        self.mode = "seek"
        if f is not None:
            self.seek_field = f
            self.seek_lo = self.seek_hi = None
        self.app.focus_panel("Study")

    def prepare_sweep(self, f: Field | None) -> None:
        self.mode = "sweep"
        if f is not None:
            if self.two and self.x_field is not None:
                self.y_field, self.y_range = f, None
            else:
                self.x_field, self.x_range = f, None
        self.app.focus_panel("Study")

    def prepare_burn_rate(self) -> None:
        self.prepare_seek(fields.BY_PATH["propellant.burn_rate_coeff"])
        self.seek_metric = "muzzle_velocity"

    def _remember(self) -> None:
        self.app.ws.settings.study = {
            "mode": self.mode, "full": self.full, "seek_field": self.seek_field.path if self.seek_field else None, "seek_metric": self.seek_metric,
            "seek_target": self.seek_target, "x_field": self.x_field.path if self.x_field else None, "y_field": self.y_field.path if self.y_field else None,
            "x_steps": self.x_steps, "y_steps": self.y_steps, "two": self.two, "metric": self.metric}

    # ---- helpers ----

    def _default_range(self, f: Field) -> tuple[float, float]:
        """A sensible span for a parameter, in SI: half to double what it is now, inside its usual range."""
        v = self.app.ws.value(f)
        lo = f.lo * f.scale if f.lo is not None else None
        hi = f.hi * f.scale if f.hi is not None else None
        if isinstance(v, (int, float)) and v:
            a, b = (v * 0.5, v * 1.5) if v > 0 else (v * 1.5, v * 0.5)
            if f.log:
                a, b = v / 3 if v > 0 else v * 3, v * 3 if v > 0 else v / 3
            if lo is not None:
                a = max(a, lo)
            if hi is not None:
                b = min(b, hi)
            return a, b
        return (lo if lo is not None else 0.0), (hi if hi is not None else 1.0)

    def _si_input(self, label: str, si: float, f: Field, width: float) -> tuple[bool, float]:
        unit, per = self.app.rows.display_unit(f)
        imgui.set_next_item_width(width)
        changed, value = imgui.input_double(label, si / per, 0, 0, f"%.5g")
        return changed, value * per

    # ---- the panel ----

    def gui(self) -> None:
        font = imgui.get_font_size()
        self.mode = widgets.segmented("mode", [("seek", "Goal seek", "Find the value of a parameter that gives the answer you want."),
                                               ("sweep", "Sweep", "Try a range of values and chart the answers.")], self.mode)
        imgui.same_line(0, 14)
        _, self.full = imgui.checkbox("Full solver", self.full)
        tooltip("Use the fluid model for every point: slower and more accurate than the quick model.")
        imgui.same_line(0, 14)
        imgui.begin_disabled(self.app.session.jobs.busy("assist"))
        if imgui.button(f"{icons.ICON_FA_GEARS}  Tune the action"):
            self.app.session.tune_action()
        imgui.end_disabled()
        tooltip("Resize the gas port, bolt or spring until the action cycles cleanly.")
        imgui.spacing()
        if self.mode == "seek":
            self._seek_gui(font)
        else:
            self._sweep_gui(font)
        self._remember()

    # ---- goal seek ----

    def _seek_gui(self, font: float) -> None:
        app = self.app
        session = app.session
        system = app.system
        left = font * 22
        imgui.begin_child("form", (left, 0))
        label_w = font * 5.0
        width = left - label_w - font

        imgui.align_text_to_frame_padding()
        text_dim("Change")
        imgui.same_line(label_w)
        picked = self._pick_seek.gui("##seekf", self.seek_field, app, width)
        if picked is not self.seek_field:
            self.seek_field = picked
            self.seek_lo = self.seek_hi = None

        imgui.align_text_to_frame_padding()
        text_dim("Until")
        imgui.same_line(label_w)
        self.seek_metric = widgets.combo("##seekm", self.seek_metric, [(k, v[0]) for k, v in study.METRICS.items()], width)

        unit, per = metric_unit(self.seek_metric, system)
        imgui.align_text_to_frame_padding()
        text_dim("Reaches")
        imgui.same_line(label_w)
        imgui.set_next_item_width(width - imgui.calc_text_size(unit).x - 8)
        if self.seek_target == 0 and session.estimate and session.estimate.get(self.seek_metric):
            self.seek_target = float(session.estimate[self.seek_metric])
        _, shown = imgui.input_double("##target", self.seek_target / per, 0, 0, "%.5g")
        self.seek_target = shown * per
        imgui.same_line(0, 4)
        text_dim(unit)

        f = self.seek_field
        if f is not None:
            if self.seek_lo is None:
                self.seek_lo, self.seek_hi = self._default_range(f)
            imgui.align_text_to_frame_padding()
            text_dim("Between")
            imgui.same_line(label_w)
            half = (width - font * 1.2) / 2
            _, self.seek_lo = self._si_input("##lo", self.seek_lo, f, half)
            imgui.same_line(0, 3)
            text_dim("and")
            imgui.same_line(0, 3)
            _, self.seek_hi = self._si_input("##hi", self.seek_hi, f, half)
            text_dim(f"in {app.rows.display_unit(f)[0] or 'its own units'}. It starts from what the gun has now.")

        imgui.spacing()
        running = session.jobs.busy("seek")
        if running:
            if imgui.button(f"{icons.ICON_FA_STOP}  Stop", (-1, 0)):
                session.cancel_seek()
        else:
            imgui.begin_disabled(f is None or session.error is not None)
            if widgets.primary_button(f"{icons.ICON_FA_BULLSEYE}  Seek", (-1, 0)):
                session.start_seek(f.path, self.seek_metric, self.seek_target, min(self.seek_lo, self.seek_hi), max(self.seek_lo, self.seek_hi),
                                   self.full, f.integer)
            imgui.end_disabled()
        imgui.end_child()
        imgui.same_line()

        imgui.begin_child("seek_result")
        seek = session.seek
        if seek is None:
            widgets.text_wrapped_dim("Say what you want, and which parameter may change to get it. Each try is a whole simulation of the gun. "
                                     "For example: the burn rate that makes 900 m/s, the barrel length for 3000 J, the gas port that gives 700 rounds a minute.")
        else:
            self._seek_result(seek, unit, per)
        imgui.end_child()

    def _seek_result(self, seek: study.Seek, unit: str, per: float) -> None:
        app = self.app
        f = fields.BY_PATH.get(seek.path)
        running = app.session.jobs.busy("seek")
        if running:
            text_dim(f"{icons.ICON_FA_SPINNER}  Try {len(seek.trace)}...")
        elif seek.status == "found":
            widgets.text_color("good", f"{icons.ICON_FA_CIRCLE_CHECK}  Found in {len(seek.trace)} tries.")
        elif seek.status == "closest":
            widgets.text_color("warn", f"{icons.ICON_FA_TRIANGLE_EXCLAMATION}  Closest in {len(seek.trace)} tries. {seek.message}")
        else:
            widgets.text_color("bad", f"{icons.ICON_FA_CIRCLE_XMARK}  {seek.message or 'No answer found.'}")
        if seek.value is not None and f is not None:
            v_text = app.rows.format_value(f, seek.value)
            imgui.text_unformatted(f"{f.label}: {v_text}")
            imgui.text_unformatted(f"{study.METRICS[seek.metric][0]}: {widgets.nice(seek.achieved / per, 5)} {unit} (wanted {widgets.nice(seek.target / per, 5)})")
            if not running and widgets.primary_button("Apply to the gun"):
                app.session.apply_seek()
        trace = [(x, y) for x, y in seek.trace if y is not None]
        if len(trace) > 1 and f is not None:
            xp = app.rows.display_unit(f)[1]
            pairs = sorted(trace)
            xs = np.array([p[0] / xp for p in pairs])
            ys = np.array([p[1] / per for p in pairs])
            if implot.begin_plot("##trace", (-1, -1), implot.Flags_.no_title.value | implot.Flags_.no_legend.value):
                implot.setup_axes(f"{f.short_label} ({app.rows.display_unit(f)[0]})", f"{study.METRICS[seek.metric][0]} ({unit})",
                                  implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
                spec = widgets.line_spec(0, 2.0)
                spec.marker = implot.Marker_.circle
                spec.marker_size = 4
                implot.plot_line("tries", xs, ys, spec)
                implot.end_plot()

    # ---- sweep ----

    def _range_row(self, f: Field, rng: tuple | None, steps: int, tag: str, width: float) -> tuple[tuple, int]:
        rng = rng or self._default_range(f)
        font = imgui.get_font_size()
        cell = (width - font * 4.6) / 3
        _, lo = self._si_input(f"##lo{tag}", rng[0], f, cell)
        imgui.same_line(0, 3)
        text_dim("to")
        imgui.same_line(0, 3)
        _, hi = self._si_input(f"##hi{tag}", rng[1], f, cell)
        imgui.same_line(0, 6)
        imgui.set_next_item_width(cell)
        _, steps = imgui.drag_int(f"##n{tag}", steps, 0.2, 2, 200, "%d pts")
        return (lo, hi), steps

    def _sweep_gui(self, font: float) -> None:
        app = self.app
        session = app.session
        left = font * 22
        imgui.begin_child("form", (left, 0))
        label_w = font * 5.0
        width = left - label_w - font

        imgui.align_text_to_frame_padding()
        text_dim("Sweep")
        imgui.same_line(label_w)
        picked = self._pick_x.gui("##xf", self.x_field, app, width)
        if picked is not self.x_field:
            self.x_field, self.x_range = picked, None
        if self.x_field:
            imgui.dummy((label_w - imgui.get_style().item_spacing.x, 0))
            imgui.same_line()
            self.x_range, self.x_steps = self._range_row(self.x_field, self.x_range, self.x_steps, "x", width)

        _, self.two = imgui.checkbox("and also##two", self.two)
        if self.two:
            imgui.same_line(label_w)
            picked = self._pick_y.gui("##yf", self.y_field, app, width)
            if picked is not self.y_field:
                self.y_field, self.y_range = picked, None
            if self.y_field:
                imgui.dummy((label_w - imgui.get_style().item_spacing.x, 0))
                imgui.same_line()
                self.y_range, self.y_steps = self._range_row(self.y_field, self.y_range, self.y_steps, "y", width)

        imgui.align_text_to_frame_padding()
        text_dim("Show")
        imgui.same_line(label_w)
        self.metric = widgets.combo("##metric", self.metric, [(k, v[0]) for k, v in study.METRICS.items()], width)

        imgui.spacing()
        running = session.jobs.busy("sweep")
        sweep = session.sweep
        if running and sweep:
            imgui.progress_bar(sweep.done / max(sweep.total, 1), (-1, 0), f"{sweep.done} of {sweep.total}")
            if imgui.button(f"{icons.ICON_FA_STOP}  Stop", (-1, 0)):
                session.cancel_sweep()
        else:
            total = self.x_steps * (self.y_steps if self.two else 1)
            imgui.begin_disabled(self.x_field is None or (self.two and self.y_field is None) or session.error is not None)
            if widgets.primary_button(f"{icons.ICON_FA_TABLE_CELLS}  Run {total} simulations", (-1, 0)):
                self.picked = None
                xs = study.linspace(*self.x_range, self.x_steps, self.x_field.log)
                ys = study.linspace(*self.y_range, self.y_steps, self.y_field.log) if self.two and self.y_field else None
                # A whole number is tried once, however finely its range was cut.
                xs = sorted({float(round(v)) for v in xs}) if self.x_field.integer else xs
                ys = sorted({float(round(v)) for v in ys}) if ys and self.y_field.integer else ys
                session.start_sweep(self.x_field.path, xs, self.y_field.path if self.two and self.y_field else None, ys, self.full)
            imgui.end_disabled()
        imgui.end_child()
        imgui.same_line()

        imgui.begin_child("sweep_result")
        if sweep is None:
            widgets.text_wrapped_dim("Pick a parameter and a range. Each point is a whole simulation, run at the same time as the others. "
                                     "A second parameter makes a map. Click a point to put those values on the gun.")
        elif sweep.y_path:
            self._map(sweep)
        else:
            self._line(sweep)
        imgui.end_child()

    def _line(self, sweep: study.Sweep) -> None:
        app = self.app
        f = fields.BY_PATH[sweep.x_path]
        unit_x, per_x = app.rows.display_unit(f)
        unit, per = metric_unit(self.metric, app.system)
        ys = sweep.line(self.metric) / per
        xs = np.array(sweep.x) / per_x
        ok = np.isfinite(ys)
        if implot.begin_plot("##line", (-1, -1), implot.Flags_.no_title.value | implot.Flags_.no_legend.value):
            implot.setup_axes(f"{f.short_label} ({unit_x})".replace(" ()", ""), f"{study.METRICS[self.metric][0]} ({unit})".replace(" ()", ""),
                              implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            if ok.any():
                spec = widgets.line_spec(0, 2.0)
                spec.marker = implot.Marker_.circle
                spec.marker_size = 4
                implot.plot_line(study.METRICS[self.metric][0], xs[ok], ys[ok], spec)
            value = app.ws.value(f)
            if isinstance(value, (int, float)):
                line = implot.Spec()
                line.line_color = theme.color("faint")
                implot.plot_inf_lines("the gun now", np.array([value / per_x]), line)
            if implot.is_plot_hovered() and ok.any():
                mouse = implot.get_plot_mouse_pos()
                i = int(np.argmin(np.abs(xs - mouse.x)))
                imgui.begin_tooltip()
                imgui.text_unformatted(f"{f.short_label}: {widgets.nice(xs[i], 5)} {unit_x}")
                imgui.text_unformatted(self._answer_text(sweep, (i, 0)))
                text_dim("Click to put this on the gun.")
                imgui.end_tooltip()
                if imgui.is_mouse_clicked(0):
                    self._apply(sweep, (i, 0))
            implot.end_plot()

    def _answer_text(self, sweep: study.Sweep, key: tuple) -> str:
        r = sweep.points.get(key)
        unit, per = metric_unit(self.metric, self.app.system)
        if r is None:
            return "not run yet"
        if r.get("error"):
            return r["error"]
        v = r.get(self.metric)
        return f"{study.METRICS[self.metric][0]}: {widgets.nice(v / per, 5)} {unit}" if v is not None else "no answer"

    def _map(self, sweep: study.Sweep) -> None:
        app = self.app
        fx = fields.BY_PATH[sweep.x_path]
        fy = fields.BY_PATH[sweep.y_path]
        ux, px = app.rows.display_unit(fx)
        uy, py = app.rows.display_unit(fy)
        unit, per = metric_unit(self.metric, app.system)
        grid = sweep.grid(self.metric) / per
        ok = np.isfinite(grid)
        if not ok.any():
            text_dim("Waiting for the first points...")
            return
        lo, hi = float(np.nanmin(grid)), float(np.nanmax(grid))
        filled = np.where(ok, grid, lo)
        xs, ys = np.array(sweep.x) / px, np.array(sweep.y) / py
        if self._colormap is None:
            colors = np.array([[*theme.rgb(c)] for c in SEQUENTIAL_DARK], dtype=np.float32)
            self._colormap = implot.add_colormap("GunSimSweep", colors)
        implot.push_colormap(self._colormap)
        avail = imgui.get_content_region_avail()
        if implot.begin_plot("##map", (avail.x - imgui.get_font_size() * 6, -1), implot.Flags_.no_title):
            implot.setup_axes(f"{fx.short_label} ({ux})".replace(" ()", ""), f"{fy.short_label} ({uy})".replace(" ()", ""),
                              implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            dx = (xs[-1] - xs[0]) / max(len(xs) - 1, 1) / 2
            dy = (ys[-1] - ys[0]) / max(len(ys) - 1, 1) / 2
            # Row 0 of a heat map is its top, so the highest y goes first.
            implot.plot_heatmap("##heat", filled[::-1].astype(np.float64), lo, hi if hi > lo else lo + 1, "", implot.Point(xs[0] - dx, ys[0] - dy),
                                implot.Point(xs[-1] + dx, ys[-1] + dy))
            vx, vy = app.ws.value(fx), app.ws.value(fy)
            if isinstance(vx, (int, float)) and isinstance(vy, (int, float)):
                spec = implot.Spec()
                spec.marker = implot.Marker_.cross
                spec.marker_size = 7
                spec.marker_line_color = theme.color("text")
                implot.plot_scatter("the gun now", np.array([vx / px]), np.array([vy / py]), spec)
            if implot.is_plot_hovered():
                m = implot.get_plot_mouse_pos()
                i = int(np.argmin(np.abs(xs - m.x)))
                j = int(np.argmin(np.abs(ys - m.y)))
                imgui.begin_tooltip()
                imgui.text_unformatted(f"{fx.short_label}: {widgets.nice(xs[i], 5)} {ux}")
                imgui.text_unformatted(f"{fy.short_label}: {widgets.nice(ys[j], 5)} {uy}")
                imgui.text_unformatted(self._answer_text(sweep, (i, j)))
                text_dim("Click to put these on the gun.")
                imgui.end_tooltip()
                if imgui.is_mouse_clicked(0):
                    self._apply(sweep, (i, j))
            implot.end_plot()
        imgui.same_line()
        implot.colormap_scale(unit or "##scale", lo, hi if hi > lo else lo + 1, (imgui.get_font_size() * 5, -1))
        implot.pop_colormap()

    def _apply(self, sweep: study.Sweep, key: tuple) -> None:
        ws = self.app.ws
        i, j = key
        ws.commit()
        for path, value in ((sweep.x_path, sweep.x[i]), (sweep.y_path, sweep.y[j] if sweep.y_path else None)):
            if path:
                f = fields.BY_PATH[path]
                ws.set(f, int(round(value)) if f.integer else value)
        ws.commit("Apply a sweep point")

    def wants_frames(self) -> bool:
        return False

