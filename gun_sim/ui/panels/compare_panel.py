"""Every shot fired this session: compare them, overlay them on the scope, see what changed, go back to one."""

from __future__ import annotations

import time

from imgui_bundle import imgui
from imgui_bundle import icons_fontawesome_6 as icons

from .. import fields, units, widgets
from ..widgets import text_dim, tooltip
from ..workspace import same


class ComparePanel:
    def __init__(self, app):
        self.app = app
        self.overlay: set[int] = set()
        self.a: int | None = None
        self.b: int | None = None

    def overlays(self) -> list:
        """Older runs ticked to be drawn behind the current one on the scope."""
        session = self.app.session
        current = session.current.id if session.current else None
        return [r for r in session.runs if r.id in self.overlay and r.id != current]

    def gui(self) -> None:
        session = self.app.session
        runs = session.runs
        if not runs:
            widgets.text_wrapped_dim("Each Fire is kept here. Change something, fire again, and the two sit side by side.")
            return
        system = self.app.system
        font = imgui.get_font_size()
        flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.sizing_fixed_fit | imgui.TableFlags_.scroll_y \
            | imgui.TableFlags_.resizable
        height = imgui.get_content_region_avail().y * (0.5 if self.a and self.b else 1.0)
        if imgui.begin_table("runs", 11, flags, (0, height)):
            imgui.table_setup_scroll_freeze(0, 1)
            for name, w in (("Show", font * 2.8), ("#", font * 1.8), ("Gun", font * 12), ("When", font * 3.8)):
                imgui.table_setup_column(name, imgui.TableColumnFlags_.width_fixed, w)
            for name in (f"Velocity ({units.unit('velocity', system)[0]})", f"Energy ({units.unit('energy', system)[0]})",
                         f"Peak ({units.unit('pressure', system)[0]})", f"Recoil ({units.unit('impulse', system)[0]})", "Action", "Sg"):
                imgui.table_setup_column(name)
            imgui.table_setup_column("", imgui.TableColumnFlags_.width_fixed, font * 8.5)
            imgui.table_headers_row()
            for run in reversed(runs):
                self._row(run, system)
            imgui.end_table()
        if self.a and self.b:
            self._diff()

    def _row(self, run, system: str) -> None:
        h = run.headline
        imgui.table_next_row()
        imgui.push_id(run.id)
        imgui.table_next_column()
        pressed, value = imgui.checkbox("##overlay", run.id in self.overlay)
        if pressed:
            (self.overlay.add if value else self.overlay.discard)(run.id)
        tooltip("Draw this shot behind the current one on the scope.")
        imgui.table_next_column()
        imgui.text_unformatted(str(run.id))
        imgui.table_next_column()
        imgui.text_unformatted(run.name)
        imgui.table_next_column()
        text_dim(time.strftime("%H:%M", time.localtime(run.when)))
        imgui.table_next_column()
        imgui.text_unformatted(f"{units.num(h['muzzle_velocity'], 'velocity', system):.0f}" if h["left_muzzle"] else "stuck")
        imgui.table_next_column()
        imgui.text_unformatted(f"{units.num(h['muzzle_energy'], 'energy', system):.0f}")
        imgui.table_next_column()
        imgui.text_unformatted(f"{units.num(h['peak_pressure'], 'pressure', system):.0f}")
        imgui.table_next_column()
        imgui.text_unformatted(f"{units.num(h['impulse'], 'impulse', system):.2f}" if h.get("impulse") is not None else "")
        imgui.table_next_column()
        rate = h.get("cyclic_rate")
        imgui.text_unformatted(f"{rate:.0f} rpm" if rate else (h.get("status") or ""))
        imgui.table_next_column()
        imgui.text_unformatted(f"{h['stability']:.2f}" if h.get("stability") else "")
        imgui.table_next_column()
        if imgui.small_button(icons.ICON_FA_ROTATE_LEFT):
            self.app.ws.replace(run.gun, origin=self.app.ws.origin, label=self.app.ws.origin_label, recipe=self.app.ws.recipe, what=f"Go back to run {run.id}")
        tooltip("Go back to this gun. Undo returns you here.")
        imgui.same_line(0, 3)
        if imgui.small_button(icons.ICON_FA_PLAY):
            self.app.range_panel.show_run(run)
        tooltip("Show this shot on the range again.")
        imgui.same_line(0, 3)
        is_a = self.a == run.id
        if imgui.small_button("A" if not is_a else "A*"):
            self.a = None if is_a else run.id
        tooltip("Compare this run's parameters. Pick A and B.")
        imgui.same_line(0, 3)
        is_b = self.b == run.id
        if imgui.small_button("B" if not is_b else "B*"):
            self.b = None if is_b else run.id
        imgui.pop_id()

    def _diff(self) -> None:
        session = self.app.session
        a = next((r for r in session.runs if r.id == self.a), None)
        b = next((r for r in session.runs if r.id == self.b), None)
        if a is None or b is None:
            return
        rows = self.app.rows
        changed = [f for f in fields.GUN_FIELDS if not same(fields.get(a.gun, f), fields.get(b.gun, f))]
        widgets.heading(f"Run {a.id} against run {b.id}")
        if not changed:
            text_dim("The same gun.")
            return
        if imgui.begin_table("diff", 3, imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y | imgui.TableFlags_.sizing_stretch_prop):
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_setup_column("Parameter")
            imgui.table_setup_column(f"Run {a.id}")
            imgui.table_setup_column(f"Run {b.id}")
            imgui.table_headers_row()
            for f in changed:
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.text_unformatted(f.label)
                imgui.table_next_column()
                text_dim(rows.format_value(f, fields.get(a.gun, f)))
                imgui.table_next_column()
                imgui.text_unformatted(rows.format_value(f, fields.get(b.gun, f)))
            imgui.end_table()
