"""Colours and fonts of the window."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import imgui_bundle
from imgui_bundle import ImVec4, hello_imgui, imgui, implot

ASSETS = Path(imgui_bundle.__file__).parent / "assets" / "fonts"
WINDOWS_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def rgb(hex_: str, a: float = 1.0) -> ImVec4:
    h = hex_.lstrip("#")
    return ImVec4(int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


@dataclass
class Palette:
    bg: str
    panel: str
    raised: str
    frame: str
    frame_hover: str
    frame_active: str
    border: str
    text: str
    dim: str
    faint: str
    accent: str
    accent_hover: str
    accent_text: str
    good: str
    warn: str
    bad: str
    fire: str
    fire_hover: str
    plot_bg: str


DARK = Palette(bg="#14161a", panel="#191c21", raised="#20242b", frame="#272c34", frame_hover="#303641", frame_active="#39404d",
               border="#2f343d", text="#e4e7ec", dim="#9aa2af", faint="#666e7b", accent="#5aa2f0", accent_hover="#74b3f5",
               accent_text="#0e1420", good="#54c28d", warn="#e6b23f", bad="#ef6a60", fire="#d9542b", fire_hover="#ec6a3f", plot_bg="#15181c")
LIGHT = Palette(bg="#eceef1", panel="#f6f7f9", raised="#ffffff", frame="#e5e8ec", frame_hover="#dbdfe5", frame_active="#ced4dc",
                border="#d0d4da", text="#1d2128", dim="#5b6370", faint="#969dab", accent="#1f6fd1", accent_hover="#2d7fe3",
                accent_text="#ffffff", good="#1c8a57", warn="#a97400", bad="#c93a30", fire="#cf4a22", fire_hover="#de5a30", plot_bg="#ffffff")

PALETTES = {"dark": DARK, "light": LIGHT}


class Fonts:
    body = None
    bold = None
    mono = None
    size = 15.0


current: Palette = DARK


def color(name: str, a: float = 1.0) -> ImVec4:
    return rgb(getattr(current, name), a)


def u32(name: str, a: float = 1.0) -> int:
    return imgui.get_color_u32(rgb(getattr(current, name), a))


def _font_file(*candidates: Path) -> Path | None:
    return next((p for p in candidates if p.exists()), None)


def _load(path: Path | None, size: float, icons: bool = True):
    if path is None:
        return None
    params = hello_imgui.FontLoadingParams()
    params.inside_assets = False
    font = hello_imgui.load_font(str(path), size, params)
    awesome = ASSETS / "Font_Awesome_6_Free-Solid-900.otf"
    if icons and awesome.exists():
        merge = hello_imgui.FontLoadingParams()
        merge.inside_assets = False
        merge.merge_to_last_font = True
        hello_imgui.load_font(str(awesome), size, merge)
    return font


def load_fonts() -> None:
    size = Fonts.size
    Fonts.body = _load(_font_file(WINDOWS_FONTS / "segoeui.ttf", ASSETS / "Roboto" / "Roboto-Regular.ttf", ASSETS / "DroidSans.ttf"), size)
    Fonts.bold = _load(_font_file(WINDOWS_FONTS / "seguisb.ttf", WINDOWS_FONTS / "segoeuib.ttf", ASSETS / "Roboto" / "Roboto-Bold.ttf"), size) or Fonts.body
    Fonts.mono = _load(_font_file(WINDOWS_FONTS / "consola.ttf", ASSETS / "Inconsolata-Medium.ttf"), size, icons=False) or Fonts.body


def apply(name: str, ui_scale: float = 1.0) -> None:
    global current
    current = PALETTES.get(name, DARK)
    p = current
    style = imgui.get_style()
    style.window_rounding = 0
    style.child_rounding = 5
    style.frame_rounding = 4
    style.popup_rounding = 6
    style.scrollbar_rounding = 4
    style.grab_rounding = 3
    style.tab_rounding = 4
    style.window_border_size = 1
    style.frame_border_size = 0
    style.child_border_size = 1
    style.popup_border_size = 1
    style.tab_bar_border_size = 1
    style.docking_separator_size = 2
    style.window_menu_button_position = imgui.Dir.none
    style.window_padding = (10, 8)
    style.frame_padding = (7, 3)
    style.item_spacing = (7, 5)
    style.item_inner_spacing = (5, 4)
    style.cell_padding = (5, 3)
    style.scrollbar_size = 11
    style.grab_min_size = 9
    style.indent_spacing = 14
    style.hover_stationary_delay = 0.25
    style.hover_delay_short = 0.2
    style.hover_delay_normal = 0.45
    style.font_scale_main = float(ui_scale)

    c = imgui.Col_
    table = {
        c.text: rgb(p.text), c.text_disabled: rgb(p.dim),
        c.window_bg: rgb(p.panel), c.child_bg: rgb(p.panel, 0.0), c.popup_bg: rgb(p.raised),
        c.border: rgb(p.border), c.border_shadow: rgb(p.border, 0.0),
        c.frame_bg: rgb(p.frame), c.frame_bg_hovered: rgb(p.frame_hover), c.frame_bg_active: rgb(p.frame_active),
        c.title_bg: rgb(p.bg), c.title_bg_active: rgb(p.bg), c.title_bg_collapsed: rgb(p.bg),
        c.menu_bar_bg: rgb(p.bg),
        c.scrollbar_bg: rgb(p.panel, 0.0), c.scrollbar_grab: rgb(p.frame_active), c.scrollbar_grab_hovered: rgb(p.faint),
        c.scrollbar_grab_active: rgb(p.dim),
        c.check_mark: rgb(p.accent), c.slider_grab: rgb(p.accent), c.slider_grab_active: rgb(p.accent_hover),
        c.button: rgb(p.frame), c.button_hovered: rgb(p.frame_hover), c.button_active: rgb(p.frame_active),
        c.header: rgb(p.raised), c.header_hovered: rgb(p.frame_hover), c.header_active: rgb(p.frame_active),
        c.separator: rgb(p.border), c.separator_hovered: rgb(p.accent), c.separator_active: rgb(p.accent),
        c.resize_grip: rgb(p.border, 0.0), c.resize_grip_hovered: rgb(p.accent, 0.5), c.resize_grip_active: rgb(p.accent),
        c.tab: rgb(p.bg), c.tab_hovered: rgb(p.frame_hover), c.tab_selected: rgb(p.panel), c.tab_selected_overline: rgb(p.accent),
        c.tab_dimmed: rgb(p.bg), c.tab_dimmed_selected: rgb(p.panel), c.tab_dimmed_selected_overline: rgb(p.border),
        c.docking_preview: rgb(p.accent, 0.5), c.docking_empty_bg: rgb(p.bg),
        c.plot_lines: rgb(p.accent), c.plot_lines_hovered: rgb(p.accent_hover), c.plot_histogram: rgb(p.accent),
        c.plot_histogram_hovered: rgb(p.accent_hover),
        c.table_header_bg: rgb(p.raised), c.table_border_strong: rgb(p.border), c.table_border_light: rgb(p.border),
        c.table_row_bg: rgb(p.panel, 0.0), c.table_row_bg_alt: rgb(p.raised, 0.5),
        c.text_selected_bg: rgb(p.accent, 0.35), c.drag_drop_target: rgb(p.accent), c.nav_cursor: rgb(p.accent),
        c.modal_window_dim_bg: rgb("#000000", 0.45), c.text_link: rgb(p.accent),
    }
    for idx, value in table.items():
        style.set_color_(idx, value)

    if implot.get_current_context() is not None:
        pstyle = implot.get_style()
        pc = implot.Col_
        pstyle.set_color_(pc.frame_bg, rgb(p.panel, 0.0))
        pstyle.set_color_(pc.plot_bg, rgb(p.plot_bg))
        pstyle.set_color_(pc.plot_border, rgb(p.border))
        pstyle.set_color_(pc.legend_bg, rgb(p.raised, 0.85))
        pstyle.set_color_(pc.legend_border, rgb(p.border))
        pstyle.set_color_(pc.legend_text, rgb(p.text))
        pstyle.set_color_(pc.title_text, rgb(p.text))
        pstyle.set_color_(pc.inlay_text, rgb(p.text))
        pstyle.set_color_(pc.axis_text, rgb(p.dim))
        pstyle.plot_padding = imgui.ImVec2(16, 10)
        pstyle.plot_min_size = imgui.ImVec2(120, 70)
        pstyle.set_color_(pc.axis_grid, rgb(p.border, 0.7))
        pstyle.plot_padding = (6, 6)
        pstyle.fit_padding = (0, 0.07)     # a fitted curve stays off the top and bottom of its plot
        pstyle.label_padding = (3, 3)
        pstyle.legend_padding = (6, 4)


# Series colours for charts, in a fixed order that stays distinct under colour blindness on each theme's plot background.
# A chart's channel keeps its slot, so a colour doesn't change when others are shown or hidden.
SERIES = {"dark": ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"),
          "light": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")}


def series(i: int, a: float = 1.0) -> ImVec4:
    slots = SERIES["light" if current is LIGHT else "dark"]
    return rgb(slots[i % len(slots)], a)
