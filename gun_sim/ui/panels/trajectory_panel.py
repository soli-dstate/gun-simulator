"""The flight: drop and velocity downrange, and the range table."""

from __future__ import annotations

import numpy as np
from imgui_bundle import imgui, implot

from .. import readouts, units, widgets
from ..widgets import text_dim


class TrajectoryPanel:
    def __init__(self, app):
        self.app = app

    def _input(self, label: str, key: str, default: float, q: str, width: float) -> None:
        """An editable setting, shown in display units, kept in SI."""
        s = self.app.ws.settings.trajectory
        system = self.app.system
        name, per = units.unit(q, system)[:2]
        widgets.text_dim(label)
        imgui.same_line()
        imgui.set_next_item_width(width)
        changed, value = imgui.drag_float(f"##{key}", float(s.get(key, default)) / per, max(0.1, abs(float(s.get(key, default)) / per) * 0.01), 0, 0, f"%.4g {name}")
        if changed:
            s[key] = value * per
        if imgui.is_item_deactivated_after_edit():
            self.app.session.run_trajectory()
        imgui.same_line(0, 12)

    def gui(self) -> None:
        session = self.app.session
        system = self.app.system
        font = imgui.get_font_size()
        imperial = system == units.IMPERIAL
        self._input("Zero", "zero", 91.44 if imperial else 100.0, "length_m", font * 5.5)
        self._input("Range", "range", 914.4 if imperial else 1000.0, "length_m", font * 5.5)
        self._input("Sight height", "sight", 0.04, "length_mm", font * 5.5)
        self._input("Crosswind", "wind", 0.0, "wind", font * 5.5)
        imgui.new_line()

        d = session.trajectory
        if session.trajectory_error:
            widgets.text_wrapped_color("bad", session.trajectory_error)
            return
        if d is None:
            widgets.text_wrapped_dim("Fire to fly the projectile downrange from its muzzle velocity.")
            return
        widgets.text_wrapped_dim(readouts.trajectory_status(d, system))

        avail = imgui.get_content_region_avail()
        rl, rp = units.unit("length_m", system)[:2]
        dl, dp = units.unit("drop", system)[:2]
        vl, vp = units.unit("velocity", system)[:2]
        el, ep = units.unit("energy", system)[:2]
        x = np.asarray(d["range"]) / rp
        if implot.begin_plot("Drop", (avail.x * 0.27, -1), implot.Flags_.no_legend):
            implot.setup_axes(f"range ({rl})", f"drop ({dl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            implot.plot_line("drop", x, np.asarray(d["drop"]) / dp, widgets.line_spec(0, 2.0))
            implot.end_plot()
        imgui.same_line()
        if implot.begin_plot("Velocity", (avail.x * 0.27, -1), implot.Flags_.no_legend):
            implot.setup_axes(f"range ({rl})", f"velocity ({vl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            implot.plot_line("velocity", x, np.asarray(d["velocity"]) / vp, widgets.line_spec(1, 2.0))
            implot.end_plot()
        imgui.same_line(0, 14)
        flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y | imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.sizing_stretch_same
        if imgui.begin_table("range_table", 9, flags, (0, -1)):
            imgui.table_setup_scroll_freeze(0, 1)
            for name in (f"Range ({rl})", f"Drop ({dl})", "MOA", "mil", f"Wind ({dl})", f"Spin ({dl})", f"Vel ({vl})", f"E ({el})", "t (s)"):
                imgui.table_setup_column(name)
            imgui.table_headers_row()
            for r in d["table"]:
                imgui.table_next_row()
                for value, digits in ((r["range"] / rp, 0), (r["drop"] / dp, 1), (r["drop_moa"], 1), (r["drop_mil"], 2), (r["windage"] / dp, 1),
                                      (r["spin_drift"] / dp, 1), (r["velocity"] / vp, 0), (r["energy"] / ep, 0), (r["time"], 3)):
                    imgui.table_next_column()
                    text = f"{value:.{digits}f}"
                    imgui.text_unformatted(text[1:] if text.startswith("-") and float(text) == 0 else text)
            imgui.end_table()

    def wants_frames(self) -> bool:
        return False
