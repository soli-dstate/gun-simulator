"""The window's building blocks: a parameter row, a readout tile, a segmented control, charts' common setup."""

from __future__ import annotations

import math
from typing import Callable

from imgui_bundle import imgui, implot
from imgui_bundle import icons_fontawesome_6 as icons

from . import fields, theme, units
from .fields import Field
from .theme import Fonts, color, u32
from .workspace import same

ROW_RECT_MARGIN = 3


def text_dim(text: str) -> None:
    imgui.push_style_color(imgui.Col_.text, color("dim"))
    imgui.text_unformatted(text)
    imgui.pop_style_color()


def text_wrapped_dim(text: str) -> None:
    imgui.push_style_color(imgui.Col_.text, color("dim"))
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def text_color(name: str, text: str) -> None:
    imgui.push_style_color(imgui.Col_.text, color(name))
    imgui.text_unformatted(text)
    imgui.pop_style_color()


def text_wrapped_color(name: str, text: str) -> None:
    imgui.push_style_color(imgui.Col_.text, color(name))
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def heading(text: str) -> None:
    imgui.push_font(Fonts.bold, 0.0)
    imgui.text_unformatted(text)
    imgui.pop_font()


def tooltip(text: str, width: float = 26.0) -> None:
    """A wrapped tooltip for the last item."""
    if text and imgui.is_item_hovered(imgui.HoveredFlags_.delay_short | imgui.HoveredFlags_.allow_when_disabled):
        tooltip_now(text, width)


def tooltip_now(text: str, width: float = 26.0) -> None:
    imgui.begin_tooltip()
    imgui.push_text_wrap_pos(imgui.get_font_size() * width)
    imgui.text_unformatted(text)
    imgui.pop_text_wrap_pos()
    imgui.end_tooltip()


def help_mark(text: str) -> None:
    imgui.same_line()
    text_dim(icons.ICON_FA_CIRCLE_QUESTION)
    if imgui.is_item_hovered():
        tooltip_now(text)


def segmented(id_: str, options: list[tuple], current, size: float = 0.0):
    """A row of buttons, one lit. options are (value, label) or (value, label, tooltip). Returns the choice."""
    out = current
    imgui.push_id(id_)
    imgui.push_style_var(imgui.StyleVar_.item_spacing, (1, 0))
    for n, opt in enumerate(options):
        value, label = opt[0], opt[1]
        on = value == current
        if on:
            imgui.push_style_color(imgui.Col_.button, color("accent"))
            imgui.push_style_color(imgui.Col_.button_hovered, color("accent_hover"))
            imgui.push_style_color(imgui.Col_.button_active, color("accent_hover"))
            imgui.push_style_color(imgui.Col_.text, color("accent_text"))
        if n:
            imgui.same_line()
        if imgui.button(f"{label}##{n}", (size, 0)):
            out = value
        if on:
            imgui.pop_style_color(4)
        if len(opt) > 2:
            tooltip(opt[2])
    imgui.pop_style_var()
    imgui.pop_id()
    return out


def link(text: str) -> bool:
    """A quiet text button."""
    imgui.push_style_color(imgui.Col_.text, color("accent"))
    imgui.push_style_color(imgui.Col_.button, color("frame", 0.0))
    imgui.push_style_color(imgui.Col_.button_hovered, color("frame_hover", 0.6))
    imgui.push_style_color(imgui.Col_.button_active, color("frame_active", 0.6))
    imgui.push_style_var(imgui.StyleVar_.frame_padding, (3, 1))
    pressed = imgui.small_button(text)
    imgui.pop_style_var()
    imgui.pop_style_color(4)
    return pressed


def primary_button(label: str, size=(0, 0), kind: str = "accent") -> bool:
    hover = {"accent": "accent_hover", "fire": "fire_hover"}[kind]
    imgui.push_style_color(imgui.Col_.button, color(kind))
    imgui.push_style_color(imgui.Col_.button_hovered, color(hover))
    imgui.push_style_color(imgui.Col_.button_active, color(hover))
    imgui.push_style_color(imgui.Col_.text, color("accent_text") if kind == "accent" else theme.rgb("#ffffff"))
    pressed = imgui.button(label, size)
    imgui.pop_style_color(4)
    return pressed


def pill(text: str, name: str = "accent", x: float | None = None) -> None:
    """A small filled label on the current line of the window, at x if given."""
    dl = imgui.get_window_draw_list()
    size = imgui.calc_text_size(text)
    pos = imgui.get_cursor_screen_pos()
    if x is not None:
        pos = imgui.ImVec2(x, pos.y)
    r = (size.y + 2) / 2
    dl.add_rect_filled(pos, (pos.x + size.x + 10, pos.y + size.y + 2), u32(name, 0.22), r)
    dl.add_text((pos.x + 5, pos.y + 1), u32(name), text)
    imgui.dummy((size.x + 10, size.y + 2))


def nice(v: float, digits: int = 5) -> str:
    """A number as a person would write it: no trailing zeros, no float noise."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 10 ** digits or a < 1e-4:
        return f"{v:.{digits - 1}e}".replace("e+0", "e").replace("e-0", "e-")
    return f"{v:.{digits}g}"


def round_sig(v: float, digits: int = 6) -> float:
    if v == 0 or not math.isfinite(v):
        return v
    return round(v, digits - 1 - int(math.floor(math.log10(abs(v)))))


_fitted: dict = {}


def fit_text(text: str, width: float) -> str:
    """The text, shortened with dots if it is wider than this."""
    key = (text, int(width), imgui.get_font_size())
    out = _fitted.get(key)
    if out is None:
        out = text
        if imgui.calc_text_size(text).x > width:
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if imgui.calc_text_size(text[:mid].rstrip() + "...").x <= width:
                    lo = mid
                else:
                    hi = mid - 1
            out = text[:lo].rstrip() + "..."
        if len(_fitted) > 4000:
            _fitted.clear()
        _fitted[key] = out
    return out


def _window_name() -> str:
    return imgui.internal.get_current_window_read().name


class FieldRows:
    """Draws parameter rows, and remembers the one being typed into."""

    def __init__(self, app):
        self.app = app
        self.editing: str | None = None
        self.editing_id = None    # a field can be on screen twice: only the row it was started from shows the box
        self.text = ""
        self.start_text = ""
        self.error = ""
        self.focus = False
        self._press = None
        self.row_hovered = False
        self._order: dict[str, list[str]] = {}       # the typed rows of each window, this frame and last, for Tab
        self._order_last: dict[str, list[str]] = {}
        self._order_frame = -1
        self._tab_to: tuple[str, str] | None = None

    # ---- helpers ----

    def display_unit(self, f: Field) -> tuple[str, float]:
        return units.field_unit(f.unit, f.scale, self.app.ws.settings.system)

    def format_value(self, f: Field, si) -> str:
        """The field's value as text, with its unit."""
        if si is None:
            return "auto"
        if f.flag:
            return "yes" if si else "no"
        if f.choices is not None:
            return str(si).replace("_", " ") or "none"
        unit, per = self.display_unit(f)
        return f"{nice(si / per)} {unit}".strip()

    def begin_typing(self, f: Field, si, *, here: bool = True) -> None:
        """Open the typing box. Called from outside a row, pass here=False and have that row call claim()."""
        unit, per = self.display_unit(f)
        self.editing = f.path
        self.editing_id = imgui.get_id("##edit") if here else None
        self.text = "" if si is None else nice(si / per, 7)
        self.start_text = self.text
        self.error = ""
        self.focus = True

    def claim(self, f: Field) -> None:
        """The row about to be drawn is the one to type in."""
        if self.editing == f.path:
            imgui.push_id(f.path)
            self.editing_id = imgui.get_id("##edit")
            imgui.pop_id()

    def _commit_typed(self, f: Field, unit: str, per: float) -> bool:
        text = self.text.strip()
        ws = self.app.ws
        if text == self.start_text.strip():
            # Nothing typed: the box shows a rounded value, which must not replace the real one.
            self.editing = None
            return True
        if not text:
            if f.optional:
                ws.set(f, None)
                ws.commit(f"Set {f.short_label.lower()} to auto")
                self.editing = None
                return True
            self.editing = None
            return True
        try:
            value = units.parse(text, unit, per)
        except ValueError as e:
            self.error = str(e)
            return False
        ws.set(f, int(round(value)) if f.integer else value)
        ws.commit()
        self.editing = None
        return True

    # ---- one row ----

    def row(self, f: Field, label_w: float, *, label: str | None = None, disabled: bool = False) -> None:
        ws = self.app.ws
        value = ws.value(f)
        changed = ws.is_changed(f)
        wrong = f.path in self.app.problem_fields
        row_h = imgui.get_frame_height()
        start = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail().x

        frame = imgui.get_frame_count()
        if frame != self._order_frame:
            self._order_frame = frame
            self._order_last, self._order = self._order, {}
        window = _window_name()
        if not disabled and not f.flag and f.choices is None:
            self._order.setdefault(window, []).append(f.path)
        tabbed_here = self._tab_to == (window, f.path)

        visible = imgui.is_rect_visible((width, row_h))
        if not visible and not tabbed_here and self.editing != f.path:
            imgui.dummy((width, row_h))
            return
        if tabbed_here and not visible:
            imgui.set_scroll_here_y(0.5)

        imgui.push_id(f.path)
        if tabbed_here:
            self._tab_to = None
            self.begin_typing(f, value)
        self.row_hovered = (imgui.is_mouse_hovering_rect(start, (start.x + width, start.y + row_h))
                            and imgui.is_window_hovered(imgui.HoveredFlags_.allow_when_blocked_by_active_item))
        dl = imgui.get_window_draw_list()
        if changed:
            dl.add_rect_filled((start.x - 6, start.y + 2), (start.x - 3, start.y + row_h - 2), u32("accent"), 1.5)
        if wrong:
            dl.add_rect_filled((start.x - 6, start.y + 2), (start.x - 3, start.y + row_h - 2), u32("bad"), 1.5)

        imgui.align_text_to_frame_padding()
        text = fit_text(label or f.short_label, label_w - 8)
        imgui.push_style_color(imgui.Col_.text, color("bad") if wrong else color("text") if changed else color("dim"))
        imgui.text_unformatted(text)
        imgui.pop_style_color()
        if imgui.is_item_hovered(imgui.HoveredFlags_.delay_short):
            self._tooltip(f, value)

        imgui.same_line(label_w)
        if disabled:
            imgui.begin_disabled()
        self._value(f, value, width - label_w)
        if disabled:
            imgui.end_disabled()
        # Anywhere on the row: the label, the box, the unit.
        if self.row_hovered and imgui.is_mouse_released(imgui.MouseButton_.right):
            imgui.open_popup("row")
        self._menu(f, value)
        imgui.pop_id()

    def _tooltip(self, f: Field, value) -> None:
        ws = self.app.ws
        imgui.begin_tooltip()
        imgui.push_text_wrap_pos(imgui.get_font_size() * 26)
        heading(f.label)
        if f.help:
            imgui.text_unformatted(f.help)
        text_dim(f"Now {self.format_value(f, value)}")
        if ws.is_changed(f):
            text_dim(f"{ws.origin_label or 'Original'}: {self.format_value(f, ws.origin_value(f))}")
        if not f.applies(ws.gun):
            text_color("warn", "This does nothing on this gun at the moment.")
        text_dim("Click to type, with any unit. Drag to scrub. Right-click for more.")
        imgui.pop_text_wrap_pos()
        imgui.end_tooltip()

    def _value(self, f: Field, value, width: float) -> None:
        ws = self.app.ws
        wand = imgui.get_frame_height()
        if f.flag:
            on = bool(value)
            pressed, on = imgui.checkbox("##v", on)
            if pressed:
                ws.set(f, on)
                ws.commit(f"{'Turn on' if on else 'Turn off'} {f.short_label.lower()}")
            return
        if f.choices is not None:
            imgui.set_next_item_width(max(40.0, width - wand))
            current = "" if value is None else str(value)
            if imgui.begin_combo("##v", current.replace("_", " ") or "none"):
                for choice in f.choices:
                    if imgui.selectable((choice or "none").replace("_", " ") + f"##{choice}", choice == current)[0]:
                        ws.set(f, choice or None if f.optional else choice)
                        ws.commit(f"Set {f.short_label.lower()}")
                imgui.end_combo()
            return

        unit, per = self.display_unit(f)
        left = imgui.get_cursor_screen_pos().x
        unit_w = imgui.calc_text_size(unit).x + 6 if unit else 0
        box = max(40.0, width - max(imgui.get_font_size() * 2.6 + wand, unit_w))

        if self.editing == f.path and self.editing_id == imgui.get_id("##edit"):
            self._typing(f, unit, per, box)
        elif value is None:
            imgui.push_style_color(imgui.Col_.button, color("frame", 0.45))
            imgui.push_style_color(imgui.Col_.text, color("faint"))
            imgui.push_style_var(imgui.StyleVar_.button_text_align, (0.0, 0.5))
            if imgui.button("auto##v", (box, 0)):
                self.begin_typing(f, None)
            imgui.pop_style_var()
            imgui.pop_style_color(2)
            tooltip("Worked out by the simulator. Click to give it a value of your own.")
        else:
            self._drag(f, value, unit, per, box)
        if unit:
            imgui.same_line(0, 4)
            text_dim(unit)
        if f.optional and value is not None and self.row_hovered:
            imgui.same_line(0, 0)
            imgui.set_cursor_screen_pos((left + width - wand, imgui.get_cursor_screen_pos().y))
            imgui.push_style_color(imgui.Col_.button, color("frame", 0.0))
            imgui.push_style_color(imgui.Col_.text, color("faint"))
            if imgui.button(f"{icons.ICON_FA_WAND_MAGIC_SPARKLES}##auto", (wand, 0)):
                ws.set(f, None)
                ws.commit(f"Set {f.short_label.lower()} to auto")
            imgui.pop_style_color(2)
            tooltip("Let the simulator work this out.")

    def _drag(self, f: Field, value, unit: str, per: float, width: float) -> None:
        ws = self.app.ws
        display = float(value) / per
        lo, hi, _ = fields.range_for(f, display, per / f.scale)
        lo_clamp = 0.0 if lo >= 0 else lo
        imgui.set_next_item_width(width)
        flags = imgui.SliderFlags_.no_input.value | imgui.SliderFlags_.no_round_to_format.value
        if f.integer:
            speed = max(0.05, abs(display) * 0.004)
            changed, new = imgui.drag_int("##v", int(round(display)), speed, int(lo_clamp), 0x7fffffff, "%d", flags)
            new_si = int(new) if changed else None
        else:
            speed = abs(display) * 0.0025 if display else max((hi - lo) / 400.0, 1e-9)
            changed, new = imgui.drag_float("##v", display, speed, lo_clamp, 1e30, "%.6g", flags)
            new_si = round_sig(new, 5) * per if changed else None
        activated = imgui.is_item_activated()
        deactivated = imgui.is_item_deactivated()
        edited = imgui.is_item_deactivated_after_edit()
        if activated:
            self._press = imgui.get_mouse_pos()
        if changed:
            ws.set(f, new_si)
        if deactivated:
            press, self._press = self._press, None
            if edited:
                ws.commit()
            if press is not None and not edited:
                mouse = imgui.get_mouse_pos()
                if abs(mouse.x - press.x) < 3 and abs(mouse.y - press.y) < 3:
                    self.begin_typing(f, value)

    def _typing(self, f: Field, unit: str, per: float, width: float) -> None:
        imgui.set_next_item_width(width)
        if self.focus:
            imgui.set_keyboard_focus_here()
        if self.error:
            imgui.push_style_color(imgui.Col_.frame_bg, color("bad", 0.35))
        flags = imgui.InputTextFlags_.auto_select_all | imgui.InputTextFlags_.enter_returns_true
        entered, self.text = imgui.input_text("##edit", self.text, flags)
        if self.error:
            imgui.pop_style_color()
        first = self.focus
        self.focus = False
        if imgui.is_item_active():
            self._preview(f, unit, per)
        if imgui.is_key_pressed(imgui.Key.escape) and (imgui.is_item_active() or imgui.is_item_focused()):
            self.editing = None
            return
        if not first and imgui.is_key_pressed(imgui.Key.tab, False) and imgui.is_item_active():
            if self._commit_typed(f, unit, per):
                self._tab_to = self._next_row(f, imgui.get_io().key_shift)
            return
        if entered or (not first and imgui.is_item_deactivated()):
            ok = self._commit_typed(f, unit, per)
            if not ok and not entered:
                self.editing = None   # clicked away from something unreadable: keep the old value
                self.error = ""

    def _next_row(self, f: Field, back: bool) -> tuple[str, str] | None:
        window = _window_name()
        rows = self._order_last.get(window, [])
        if f.path not in rows or len(rows) < 2:
            return None
        at = rows.index(f.path)
        return window, rows[(at + (-1 if back else 1)) % len(rows)]

    def _preview(self, f: Field, unit: str, per: float) -> None:
        """What is being typed, read back in the field's own unit, once it isn't just a number in that unit."""
        text = self.text.strip()
        if not text:
            if f.optional:
                self._hint("Empty: the simulator works it out.")
            return
        try:
            value = units.parse(text, unit, per)
        except ValueError as e:
            if not text[-1:].isalpha() and not text.endswith(("+", "-", "*", "/", "(", " ", ".")):
                self._hint(str(e), "bad")
            return
        try:
            plain = float(text.replace(",", ""))
        except ValueError:
            plain = None
        if plain is None:
            self._hint(f"= {nice(value / per, 6)} {unit}")

    @staticmethod
    def _hint(text: str, kind: str = "text") -> None:
        imgui.set_next_window_pos((imgui.get_item_rect_min().x, imgui.get_item_rect_max().y + 3))
        imgui.begin_tooltip()
        text_color(kind, text)
        imgui.end_tooltip()

    def _menu(self, f: Field, value) -> None:
        if not imgui.begin_popup("row"):
            return
        ws = self.app.ws
        imgui.text_disabled(f.label)
        imgui.separator()
        if imgui.menu_item(f"Back to {self.format_value(f, ws.origin_value(f))}", "", False, ws.is_changed(f))[0]:
            ws.reset_field(f)
        if f.optional and imgui.menu_item("Set to auto", "", False, value is not None)[0]:
            ws.set(f, None)
            ws.commit(f"Set {f.short_label.lower()} to auto")
        pinned = f.path in ws.settings.pins
        if imgui.menu_item("Unpin from Results" if pinned else "Pin to Results", "", False)[0]:
            if pinned:
                ws.settings.pins.remove(f.path)
            else:
                ws.settings.pins.append(f.path)
        numeric = f.choices is None and not f.flag
        if numeric:
            imgui.separator()
            if imgui.menu_item("Sweep this parameter", "", False)[0]:
                self.app.study_panel.prepare_sweep(f)
            if imgui.menu_item("Goal seek with this parameter", "", False)[0]:
                self.app.study_panel.prepare_seek(f)
        imgui.separator()
        if imgui.menu_item("Copy value", "", False)[0]:
            imgui.set_clipboard_text(self.format_value(f, value))
        imgui.end_popup()


# ---- readout tiles ----

def tile(id_: str, width: float, title: str, value: str, sub: str = "", state: str = "", delta: str = "", delta_state: str = "",
         help_: str = "", height: float | None = None) -> None:
    """A headline number: its name, the number, what it means, and how it moved against the baseline."""
    font = imgui.get_font_size()
    h = height or font * 4.35
    pos = imgui.get_cursor_screen_pos()
    dl = imgui.get_window_draw_list()
    imgui.invisible_button(id_, (width, h))
    hovered = imgui.is_item_hovered()
    dl.add_rect_filled(pos, (pos.x + width, pos.y + h), u32("frame_hover" if hovered else "raised"), 5)
    if state:
        dl.add_rect_filled((pos.x, pos.y + 4), (pos.x + 3, pos.y + h - 4), u32(state), 1.5)
    x = pos.x + 9
    delta_w = imgui.calc_text_size(delta).x + 6 if delta else 0
    dl.add_text((x, pos.y + 4), u32("dim"), fit_text(title, width - 17 - delta_w))
    big = font * 1.45
    dl.add_text(Fonts.bold, big, (x, pos.y + 4 + font * 1.1), u32(state if state in ("bad", "warn") else "text"), value)
    if delta:
        dl.add_text((pos.x + width - delta_w - 2, pos.y + 4), u32(delta_state or "dim"), delta)
    if sub:
        dl.add_text((x, pos.y + h - font - 5), u32("dim"), fit_text(sub, width - 17))
    if help_ and imgui.is_item_hovered(imgui.HoveredFlags_.delay_short):
        tooltip_now(help_)


def key_values(rows: list[tuple], id_: str = "kv", width_ratio: float = 0.58) -> None:
    """A two-column table of readouts. Rows are (key, value) or (key, value, state)."""
    flags = imgui.TableFlags_.sizing_stretch_prop | imgui.TableFlags_.row_bg
    if imgui.begin_table(id_, 2, flags):
        imgui.table_setup_column("k", imgui.TableColumnFlags_.width_stretch, width_ratio)
        imgui.table_setup_column("v", imgui.TableColumnFlags_.width_stretch, 1 - width_ratio)
        for row in rows:
            imgui.table_next_row()
            imgui.table_next_column()
            text_dim(row[0])
            imgui.table_next_column()
            state = row[2] if len(row) > 2 else ""
            if state:
                text_color(state, str(row[1]))
            else:
                imgui.text_unformatted(str(row[1]))
        imgui.end_table()


# ---- charts ----

def line_spec(i: int, weight: float = 1.6, dashed: bool = False):
    spec = implot.Spec()
    spec.line_color = theme.series(i)
    spec.line_weight = weight
    if dashed:
        spec.line_color = theme.series(i, 0.6)
    return spec


_typing: dict[str, str] = {}


def typed_number(id_: str, si: float, q: str, system: str, lo: float | None = None, hi: float | None = None, digits: int | None = None,
                 width: float | None = None) -> float | None:
    """A number shown in its display unit, typed with units if wanted ("16 in"). The new SI value when it's entered, else None."""
    label, scale, decimals = units.unit(q, system)
    shown = f"{si / scale:.{decimals if digits is None else digits}f}"
    if width is not None:
        imgui.set_next_item_width(width)
    _, text = imgui.input_text(f"##{id_}", _typing.get(id_, shown))
    out = None
    if imgui.is_item_active():
        _typing[id_] = text
    elif id_ in _typing:
        typed = _typing.pop(id_)
        if typed != shown:
            try:
                out = units.parse(typed, label, scale)
            except ValueError:
                out = None
            if out is not None:
                out = out if lo is None else max(lo, out)
                out = out if hi is None else min(hi, out)
    imgui.same_line(0, 4)
    text_dim(label)
    return out


def combo(label: str, current, options: list[tuple], width: float | None = None):
    """A dropdown over (value, label) pairs. Returns the choice."""
    if width is not None:
        imgui.set_next_item_width(width)
    labels = dict(options)
    out = current
    if imgui.begin_combo(label, str(labels.get(current, current))):
        for value, text in options:
            if imgui.selectable(f"{text}##{value}", value == current)[0]:
                out = value
        imgui.end_combo()
    return out


def changed_value(a, b) -> bool:
    return not same(a, b)


Callback = Callable[[], None]
