"""A 3D view inside a panel: a picture the size of the space it's given, dragged to orbit, scrolled to zoom."""

from __future__ import annotations

from imgui_bundle import imgui

from ..gfx.renderer import Target


class Viewport:
    def __init__(self, app, samples: int = 4):
        self.app = app
        self.samples = samples
        self.target: Target | None = None
        self.dirty = True          # the picture no longer shows what it should
        self.pos = imgui.ImVec2(0, 0)
        self.size = imgui.ImVec2(1, 1)
        self.hovered = False
        self.active = False

    def place(self, id_: str, size) -> float:
        """Reserves the space and reads the mouse. Returns the picture's aspect ratio."""
        width, height = max(size[0], 1.0), max(size[1], 1.0)
        self.pos = imgui.get_cursor_screen_pos()
        self.size = imgui.ImVec2(width, height)
        imgui.invisible_button(id_, (width, height), imgui.ButtonFlags_.mouse_button_left | imgui.ButtonFlags_.mouse_button_right)
        self.hovered = imgui.is_item_hovered()
        self.active = imgui.is_item_active()
        if self.target is None:
            self.target = Target(self.app.gl, self.samples)
        io = imgui.get_io()
        scale = io.display_framebuffer_scale.x * self.app.ws.settings.render_scale
        pixels = (int(width * scale), int(height * scale))
        if self.target.size != pixels:
            self.target.ensure(*pixels)
            self.dirty = True
        return pixels[0] / max(pixels[1], 1)

    def drag(self) -> tuple[float, float] | None:
        """How far the mouse dragged this frame, in window pixels."""
        if self.active and imgui.is_mouse_dragging(0, 0.0):
            d = imgui.get_io().mouse_delta
            if d.x or d.y:
                return d.x, d.y
        return None

    def wheel(self) -> float:
        return imgui.get_io().mouse_wheel if self.hovered else 0.0

    def double_clicked(self) -> bool:
        return self.hovered and imgui.is_mouse_double_clicked(0)

    def show(self) -> None:
        """Puts the picture in the space. It's flipped, as GL's rows run bottom up."""
        p0, s = self.pos, self.size
        imgui.get_window_draw_list().add_image(imgui.ImTextureRef(self.target.glo), p0, imgui.ImVec2(p0.x + s.x, p0.y + s.y), (0, 1), (1, 0))

    def text_panel(self, x: float, y: float, lines: list[tuple[str, int]], pad: float = 7.0) -> float:
        """Lines of text on a dark backing at a place in the view. Returns the height it took."""
        dl = imgui.get_window_draw_list()
        p = imgui.ImVec2(self.pos.x + x, self.pos.y + y)
        height = imgui.get_text_line_height_with_spacing()
        width = max((imgui.calc_text_size(t).x for t, _ in lines), default=0.0)
        total = height * len(lines) + pad * 2
        dl.push_clip_rect(self.pos, imgui.ImVec2(self.pos.x + self.size.x, self.pos.y + self.size.y), True)    # a short view cuts it off, not whatever's below
        dl.add_rect_filled(p, imgui.ImVec2(p.x + width + pad * 2, p.y + total), imgui.IM_COL32(12, 14, 17, 170), 5.0)
        for i, (text, col) in enumerate(lines):
            dl.add_text(imgui.ImVec2(p.x + pad, p.y + pad + height * i), col, text)
        dl.pop_clip_rect()
        return total
