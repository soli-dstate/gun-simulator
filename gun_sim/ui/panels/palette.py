"""Ctrl+K: type a few letters to reach any parameter, gun or action, wherever it is."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from imgui_bundle import imgui
from imgui_bundle import icons_fontawesome_6 as icons

from .. import fields, widgets
from ..fields import Field


@dataclass
class Entry:
    icon: str
    title: str
    detail: str
    run: Callable[[], None]
    field: Field | None = None


class CommandPalette:
    def __init__(self, app):
        self.app = app
        self.visible = False
        self.text = ""
        self.selected = 0
        self.focus = False
        self.editing_field: Field | None = None

    def open(self) -> None:
        self.visible = True
        self.text = ""
        self.selected = 0
        self.focus = True
        self.editing_field = None

    def _actions(self) -> list[Entry]:
        app = self.app
        s = app.ws.settings
        session = app.session
        out = [
            Entry(icons.ICON_FA_BOLT, "Fire", "Run the full simulation", session.fire),
            Entry(icons.ICON_FA_WAND_MAGIC_SPARKLES, "New gun from a recipe", "Cartridge, load, gun, barrel", app.new_recipe),
            Entry(icons.ICON_FA_FOLDER_OPEN, "Open a gun file", "", app.open_dialog),
            Entry(icons.ICON_FA_FLOPPY_DISK, "Save", "", app.save),
            Entry(icons.ICON_FA_FLOPPY_DISK, "Save to My guns", "", app.save_to_library),
            Entry(icons.ICON_FA_ROTATE_LEFT, "Undo", app.ws.undo_label or "", app.undo),
            Entry(icons.ICON_FA_ROTATE_RIGHT, "Redo", app.ws.redo_label or "", app.redo),
            Entry(icons.ICON_FA_ARROWS_ROTATE, "Put everything back to the original", "", app.ws.reset_all),
            Entry(icons.ICON_FA_GEARS, "Tune the action so it cycles", "Resizes the gas port, bolt or spring", session.tune_action),
            Entry(icons.ICON_FA_FIRE, "Tune the burn rate to a velocity", "", app.study_panel.prepare_burn_rate),
            Entry(icons.ICON_FA_RULER, "Set the chamber to the case's volume", "", app.results_panel.chamber_from_case),
            Entry(icons.ICON_FA_BULLSEYE, "Goal seek", "Find the value that gives an answer", lambda: app.study_panel.prepare_seek(None)),
            Entry(icons.ICON_FA_TABLE_CELLS, "Sweep", "Try a range of values", lambda: app.study_panel.prepare_sweep(None)),
            Entry(icons.ICON_FA_THUMBTACK, "Set the baseline to this gun", "", lambda: session.set_baseline(app.ws.title)),
            Entry(icons.ICON_FA_CIRCLE_HALF_STROKE, "Switch theme", "Dark or light", lambda: setattr(s, "theme", "light" if s.theme == "dark" else "dark")),
            Entry(icons.ICON_FA_RULER_COMBINED, "Switch units", "Metric or imperial", lambda: setattr(s, "system", "imperial" if s.system == "metric" else "metric")),
        ]
        for name in ("Range", "Cartridge", "Target", "Analysis", "Study", "Compare", "Sound", "Trajectory", "Log", "Gun", "Results"):
            out.append(Entry(icons.ICON_FA_WINDOW_RESTORE, f"Show {name}", "Panel", lambda n=name: app.focus_panel(n)))
        for name in ("Design", "Range", "Analysis", "Compare"):
            out.append(Entry(icons.ICON_FA_TABLE_COLUMNS, f"{name} layout", "Layout", lambda n=name: app.switch_layout(n)))
        return out

    def _guns(self) -> list[Entry]:
        out = []
        for category, guns in self.app.ws.library().items():
            for key, gun in guns:
                out.append(Entry(icons.ICON_FA_GUN, gun.get("name", key), category, lambda k=key: self.app.load_preset(k)))
        return out

    def _find(self) -> list[Entry]:
        words = self.text.lower().split()
        gun = self.app.ws.gun
        out: list[tuple[int, Entry]] = []
        if not words:
            return self._actions()[:14]
        for f in fields.search(self.text, gun, limit=14):
            out.append((0, Entry(icons.ICON_FA_SLIDERS, f.label, fields.SECTION_TITLE.get(f.section, f.section), lambda f_=f: self._edit(f_), f)))
        for rank, entries in ((1, self._actions()), (2, self._guns())):
            for e in entries:
                hay = f"{e.title} {e.detail}".lower()
                if all(w in hay for w in words):
                    score = rank - (0.5 if hay.startswith(words[0]) else 0)
                    out.append((score, e))
        out.sort(key=lambda t: t[0])
        return [e for _, e in out[:24]]

    def _edit(self, f: Field) -> None:
        self.editing_field = f
        self.app.rows.begin_typing(f, self.app.ws.value(f), here=False)

    def gui(self) -> None:
        if not self.visible:
            return
        io = imgui.get_io()
        font = imgui.get_font_size()
        width = min(io.display_size.x * 0.6, font * 40)
        imgui.set_next_window_pos((io.display_size.x / 2, io.display_size.y * 0.14), imgui.Cond_.always, (0.5, 0.0))
        imgui.set_next_window_size((width, 0))
        imgui.set_next_window_size_constraints((width, 0), (width, io.display_size.y * 0.7))
        flags = (imgui.WindowFlags_.no_title_bar | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_move | imgui.WindowFlags_.always_auto_resize
                 | imgui.WindowFlags_.no_docking | imgui.WindowFlags_.no_collapse)
        imgui.set_next_window_focus() if self.focus else None
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 10))
        opened = imgui.begin("##palette", None, flags)
        imgui.pop_style_var()
        if opened:
            if self.editing_field is not None:
                self._field_editor()
            else:
                self._search()
        hovered_elsewhere = not imgui.is_window_focused(imgui.FocusedFlags_.root_and_child_windows) and imgui.is_mouse_clicked(0)
        imgui.end()
        if hovered_elsewhere and not self.focus:
            self.visible = False

    def _field_editor(self) -> None:
        f = self.editing_field
        widgets.heading(f.label)
        if f.help:
            widgets.text_wrapped_dim(f.help)
        imgui.spacing()
        if self.app.rows.editing_id is None:
            self.app.rows.claim(f)
        self.app.rows.row(f, imgui.get_content_region_avail().x * 0.4)
        imgui.spacing()
        widgets.text_dim("Enter to set. Esc to close.")
        if imgui.is_key_pressed(imgui.Key.escape) or (self.app.rows.editing is None and imgui.is_key_pressed(imgui.Key.enter)):
            self.visible = False
        self.focus = False

    def _search(self) -> None:
        font = imgui.get_font_size()
        imgui.set_next_item_width(-1)
        if self.focus:
            imgui.set_keyboard_focus_here()
            self.focus = False
        changed, self.text = imgui.input_text_with_hint("##q", "Find a parameter, a gun or an action", self.text)
        if changed:
            self.selected = 0
        entries = self._find()
        if imgui.is_key_pressed(imgui.Key.escape):
            self.visible = False
            return
        if imgui.is_key_pressed(imgui.Key.down_arrow):
            self.selected = min(self.selected + 1, len(entries) - 1)
        if imgui.is_key_pressed(imgui.Key.up_arrow):
            self.selected = max(self.selected - 1, 0)
        chosen = None
        if imgui.is_key_pressed(imgui.Key.enter) and entries:
            chosen = entries[self.selected]
        for n, e in enumerate(entries):
            imgui.push_id(n)
            pressed = imgui.selectable(f"{e.icon}  {e.title}", n == self.selected, 0, (0, font * 1.25))[0]
            if e.detail:
                w = imgui.calc_text_size(e.detail).x
                imgui.same_line(max(imgui.get_content_region_avail().x + imgui.get_cursor_pos_x() - w - 4, font * 16))
                widgets.text_dim(e.detail)
            if pressed:
                chosen = e
            if n == self.selected and imgui.is_key_down(imgui.Key.down_arrow) or n == self.selected and imgui.is_key_down(imgui.Key.up_arrow):
                imgui.set_scroll_here_y()
            imgui.pop_id()
        if not entries:
            widgets.text_dim("Nothing matches that.")
        if chosen:
            if chosen.field is None:
                self.visible = False
            chosen.run()
