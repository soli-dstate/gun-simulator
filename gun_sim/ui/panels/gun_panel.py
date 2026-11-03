"""The gun: what it was built from, and its parameters at the level of detail asked for."""

from __future__ import annotations

from imgui_bundle import imgui
from imgui_bundle import icons_fontawesome_6 as icons

from ... import designer, parallel
from .. import api, fields, theme, units, widgets
from ..fields import EVERYTHING, LEVEL_NAMES
from ..theme import color, u32
from ..widgets import text_dim, tooltip

RECIPE_DELAY = 0.25


class GunPanel:
    def __init__(self, app):
        self.app = app
        self.filter = ""
        self.recipe_open = False
        self.draft: dict | None = None     # recipe being edited
        self._build_at = None
        self._time = 0.0
        self.changes_open = False
        self._built = None

    # ---- the recipe ----

    def open_recipe(self) -> None:
        self.recipe_open = True
        self.draft = dict(self.app.ws.recipe or self.app.ws.default_recipe())

    def _carts_by_kind(self):
        out: dict = {}
        for c in self.app.ws.schema["cartridges"]:
            out.setdefault(c["kind_label"], []).append(c)
        return out

    def _recipe_gui(self) -> None:
        ws = self.app.ws
        s = self.draft or dict(ws.recipe or ws.default_recipe())
        self.draft = s
        label_w = imgui.get_content_region_avail().x * 0.3
        cart = ws.cartridge_info(s["cartridge"]) or ws.schema["cartridges"][0]
        changed = False

        def row(label: str) -> None:
            imgui.align_text_to_frame_padding()
            text_dim(label)
            imgui.same_line(label_w)
            imgui.set_next_item_width(-1)

        row("Cartridge")
        if imgui.begin_combo("##cartridge", cart["label"], imgui.ComboFlags_.height_large):
            for kind, carts in self._carts_by_kind().items():
                imgui.separator_text(kind)
                for c in carts:
                    if imgui.selectable(f"{c['label']}##{c['id']}", c["id"] == cart["id"])[0] and c["id"] != cart["id"]:
                        s["cartridge"] = c["id"]
                        s["load"] = c["loads"][0]["id"]
                        s["platform"] = c["platforms"][0]["id"]
                        s["barrel_length"] = c["platforms"][0]["barrel"][2]
                        s["twist"], s["capacity"] = "auto", None
                        changed = True
                        cart = c
            imgui.end_combo()

        load = next((x for x in cart["loads"] if x["id"] == s["load"]), cart["loads"][0])
        row("Load")
        if imgui.begin_combo("##load", load["name"], imgui.ComboFlags_.height_large):
            for x in cart["loads"]:
                if imgui.selectable(f"{x['name']}##{x['id']}", x["id"] == load["id"])[0]:
                    s["load"] = x["id"]
                    changed = True
                if imgui.is_item_hovered():
                    bits = [units.bullet_mass(x["mass"], ws.settings.system)]
                    if x.get("velocity"):
                        bits.append(f"{units.fmt(x['velocity'], 'velocity', ws.settings.system)} from {units.fmt(x['barrel'], 'length_mm', ws.settings.system)}")
                    if x.get("core") and x["core"] != "lead":
                        bits.append(f"{x['core'].replace('_', ' ')} core")
                    widgets.tooltip_now(", ".join(bits))
            imgui.end_combo()

        platforms = ws.schema["platforms"]
        allowed = cart["platforms"]
        plat = next((p for p in allowed if p["id"] == s["platform"]), allowed[0])
        row("Gun")
        if imgui.begin_combo("##platform", platforms[plat["id"]]["label"], imgui.ComboFlags_.height_large):
            for p in allowed:
                info = platforms[p["id"]]
                if imgui.selectable(f"{info['label']}##{p['id']}", p["id"] == plat["id"])[0]:
                    s["platform"] = p["id"]
                    s["barrel_length"] = p["barrel"][2]
                    changed = True
                if imgui.is_item_hovered():
                    widgets.tooltip_now(info["blurb"])
            imgui.end_combo()

        lo, hi, _ = plat["barrel"]
        barrel = float(s.get("barrel_length") or plat["barrel"][2])
        barrel = min(max(barrel, lo), hi)
        unit_name, per = ("in", 0.0254) if ws.settings.system == units.IMPERIAL else ("mm", 1e-3)
        row("Barrel")
        moved, value = imgui.slider_float("##barrel", barrel / per, lo / per, hi / per, f"%.{1 if per > 0.01 else 0}f {unit_name}")
        if moved:
            s["barrel_length"] = value * per
        if imgui.is_item_deactivated_after_edit():
            changed = True

        row("Muzzle")
        device = widgets.combo("##device", s.get("device", "none"), list(ws.schema["devices"].items()))
        if device != s.get("device"):
            s["device"] = device
            changed = True

        row("Twist")
        is_auto = s.get("twist") in (None, "auto")
        pressed, is_auto = imgui.checkbox("Automatic##twist", is_auto)
        if pressed:
            s["twist"] = "auto" if is_auto else cart.get("twist") or 0.25
            changed = True
        if not is_auto:
            imgui.same_line()
            imgui.set_next_item_width(-1)
            inches = abs(float(s["twist"])) / 0.0254
            moved, inches = imgui.drag_float("##twistv", inches, 0.05, 1.0, 100.0, "1 in %.1f in")
            if moved:
                s["twist"] = inches * 0.0254
            if imgui.is_item_deactivated_after_edit():
                changed = True

        row("Capacity")
        pressed, is_auto = imgui.checkbox("Automatic##capacity", s.get("capacity") is None)
        if pressed:
            s["capacity"] = None if is_auto else 30
            changed = True
        if s.get("capacity") is not None:
            imgui.same_line()
            imgui.set_next_item_width(-1)
            moved, n = imgui.drag_int("##capacityv", int(s["capacity"]), 0.2, 1, 2000, "%d rounds")
            if moved:
                s["capacity"] = n
            if imgui.is_item_deactivated_after_edit():
                changed = True

        if changed:
            self._build_at = imgui.get_time() + RECIPE_DELAY
        if self._build_at is not None and imgui.get_time() >= self._build_at:
            self._build_at = None
            self.build()

        busy = self.app.session.jobs.busy("design")
        if ws.recipe is None:
            imgui.begin_disabled(busy)
            if widgets.primary_button("Build this gun", (-1, 0)):
                self.build()
            imgui.end_disabled()
        kept = ws.overrides()
        if busy:
            text_dim(f"{icons.ICON_FA_SPINNER} Building and tuning...")
        elif ws.recipe is not None:
            text_dim(f"Your {len(kept)} change{'' if len(kept) == 1 else 's'} stay on top of this recipe." if kept else "It rebuilds as you change this.")

        for note in ws.notes:
            kind = note.get("kind", "info")
            imgui.push_style_color(imgui.Col_.text, color({"bad": "bad", "warn": "warn"}.get(kind, "dim")))
            imgui.text_wrapped(f"{note.get('title', '')}. {note.get('text', '')}")
            imgui.pop_style_color()

    def build(self) -> None:
        app = self.app
        ws = app.ws
        recipe = dict(self.draft)
        cart = ws.cartridge_info(recipe["cartridge"])
        label = f"{cart['metric']} {ws.schema['platforms'][recipe['platform']]['label'].lower()}"
        keep = ws.kept_tweaks(ws.recipe, recipe) if ws.recipe else {}
        total = len(ws.overrides()) if ws.recipe else 0

        def done(result):
            dropped = ws.adopt_recipe(result, recipe, label, keep)
            lost = total - len(keep) + len(dropped)
            if lost > 0:
                ws.say(f"{lost} change{'' if lost == 1 else 's'} belonged to the old recipe and came off. Undo brings them back.", "warn")

        def failed(e):
            ws.say(f"Recipe: {api.error_message(e)}", "bad")

        app.session.jobs.start("design", parallel.run, "estimate", designer.design, recipe, done=done, failed=failed, label="Building the gun")

    # ---- the panel ----

    def gui(self) -> None:
        app = self.app
        ws = app.ws
        font = imgui.get_font_size()
        imgui.set_next_item_width(-1)
        changed, name = imgui.input_text_with_hint("##name", "Name this gun", ws.gun.get("name", ""))
        if changed:
            ws.set_name(name)
        if imgui.is_item_deactivated_after_edit():
            ws.commit()

        overrides = ws.overrides()
        origin = ws.origin_label or "the original"
        text_dim(f"From {origin}")
        if overrides:
            imgui.same_line()
            if widgets.link(f"{len(overrides)} change{'' if len(overrides) == 1 else 's'}"):
                imgui.open_popup("changes")
            self._changes_popup(overrides)

        imgui.spacing()
        if self.recipe_open:
            imgui.set_next_item_open(True)
            self.recipe_open = False
        opened = imgui.collapsing_header(f"{icons.ICON_FA_WAND_MAGIC_SPARKLES}  Recipe###recipe", imgui.TreeNodeFlags_.default_open if ws.recipe else 0)
        if opened:
            self._recipe_gui()

        imgui.spacing()
        imgui.set_next_item_width(-1)
        _, self.filter = imgui.input_text_with_hint("##filter", f"{icons.ICON_FA_MAGNIFYING_GLASS}  Filter parameters", self.filter)

        imgui.begin_child("fields")
        if self.filter.strip():
            self._filtered()
        else:
            for meta in fields.GUN_SECTIONS:
                self._section(meta["id"], font)
        imgui.end_child()

    def _changes_popup(self, overrides) -> None:
        if not imgui.begin_popup("changes"):
            return
        ws = self.app.ws
        rows = self.app.rows
        imgui.text_disabled(f"Different from {ws.origin_label or 'the original'}")
        imgui.separator()
        if imgui.begin_table("changes", 4, imgui.TableFlags_.sizing_fixed_fit):
            for f in overrides:
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.text_unformatted(f.label)
                imgui.table_next_column()
                text_dim(rows.format_value(f, ws.origin_value(f)))
                imgui.table_next_column()
                imgui.text_unformatted(rows.format_value(f, ws.value(f)))
                imgui.table_next_column()
                imgui.push_id(f.path)
                if imgui.small_button(icons.ICON_FA_XMARK):
                    ws.reset_field(f)
                tooltip("Put this one back")
                imgui.pop_id()
            imgui.end_table()
        imgui.separator()
        if imgui.button("Put them all back"):
            ws.reset_all()
            imgui.close_current_popup()
        imgui.end_popup()

    def _filtered(self) -> None:
        ws = self.app.ws
        found = fields.search(self.filter, ws.gun)
        if not found:
            text_dim("No parameter matches that.")
            return
        label_w = imgui.get_content_region_avail().x * 0.48
        last = None
        for f in found:
            if f.section != last:
                last = f.section
                imgui.separator_text(fields.SECTION_TITLE.get(f.section, f.section))
            self.app.rows.row(f, label_w)

    def _section(self, section: str, font: float) -> None:
        ws = self.app.ws
        s = ws.settings
        gun = ws.gun
        if not s.show_all and not fields.section_applies(section, gun):
            return
        rows = fields.SECTION_FIELDS.get(section, [])
        level = ws.section_level(section)
        relevant = [f for f in rows if s.show_all or f.applies(gun)]
        if not relevant:
            return
        shown = [f for f in relevant if f.tier <= level or ws.is_changed(f)]
        changed = sum(1 for f in rows if ws.is_changed(f))
        wrong = sum(1 for f in rows if f.path in self.app.problem_fields)
        if not shown and not changed and not wrong and level >= EVERYTHING:
            return

        title = fields.SECTION_TITLE.get(section, section)
        imgui.push_id(section)
        imgui.set_next_item_open(not s.collapsed.get(section, False), imgui.Cond_.once)
        opened = imgui.collapsing_header(f"{title}###head", imgui.TreeNodeFlags_.allow_overlap)
        if imgui.is_item_toggled_open():
            s.collapsed[section] = not opened
        if imgui.is_item_hovered(imgui.HoveredFlags_.delay_normal) and fields.SECTION_BLURB.get(section):
            widgets.tooltip_now(fields.SECTION_BLURB[section])

        # Counts on the header, right-aligned.
        rect_min, rect_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        dl = imgui.get_window_draw_list()
        x = rect_max.x - 6
        for count, name in ((wrong, "bad"), (changed, "accent")):
            if count:
                text = str(count)
                w = imgui.calc_text_size(text).x + 10
                x -= w
                dl.add_rect_filled((x, rect_min.y + 3), (x + w, rect_max.y - 3), u32(name, 0.25), 7)
                dl.add_text((x + 5, rect_min.y + 2), u32(name), text)
                x -= 4

        if opened:
            label_w = imgui.get_content_region_avail().x * 0.48
            imgui.indent(6)
            for f in shown:
                self.app.rows.row(f, label_w - 6)
            hidden = len(relevant) - len(shown)
            if hidden:
                if widgets.link(f"{icons.ICON_FA_ANGLE_DOWN}  {hidden} more"):
                    s.section_levels[section] = next(
                        (lv for lv in (level + 1, EVERYTHING) if any(f.tier <= lv and f not in shown for f in relevant)), EVERYTHING)
                tooltip(f"Show this section at {LEVEL_NAMES[min(level + 1, EVERYTHING)]} detail. The rest of the gun stays as it is.")
            elif section in s.section_levels:
                if widgets.link(f"{icons.ICON_FA_ANGLE_UP}  fewer"):
                    s.section_levels.pop(section)
            imgui.unindent(6)
            imgui.spacing()
        imgui.pop_id()

