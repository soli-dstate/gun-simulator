"""What the gun does, kept up to date as it's edited: headline tiles, problems, pinned parameters, every number."""

from __future__ import annotations

from imgui_bundle import imgui
from imgui_bundle import icons_fontawesome_6 as icons

from .. import fields, readouts, session as session_module, units, widgets
from ..scene.cartridge import build_cartridge
from ..scene.jsobj import wrap
from ..widgets import text_dim, text_wrapped_color, text_wrapped_dim, tooltip


class ResultsPanel:
    def __init__(self, app):
        self.app = app
        self._cart = None
        self._cart_revision = -1

    def cartridge(self):
        """The round as the 3D views build it, for its volumes. Rebuilt when the gun changes; it takes under a millisecond."""
        rev = self.app.ws.revision
        if rev != self._cart_revision:
            self._cart_revision = rev
            try:
                self._cart = build_cartridge(wrap(self.app.ws.gun))
            except Exception:
                self._cart = None
        return self._cart

    def chamber_from_case(self) -> None:
        cart = self.cartridge()
        ws = self.app.ws
        if cart is None:
            ws.say("The case can't be built from these dimensions.", "bad")
            return
        ws.commit()
        ws.set("barrel.chamber_volume", cart.stats.powderSpace * 1e-6)
        ws.commit("Set the chamber to the case's volume")

    # ---- the panel ----

    def gui(self) -> None:
        self._source_line()
        self._problems()
        self._tiles()
        imgui.spacing()
        imgui.begin_child("details")
        self._pinned()
        self._loading()
        self._cards()
        imgui.end_child()

    def _source_line(self) -> None:
        session = self.app.session
        full = self._full_run() is not None
        if full:
            widgets.text_color("good", f"{icons.ICON_FA_CIRCLE_CHECK} Full simulation")
        elif session.error:
            widgets.text_color("bad", f"{icons.ICON_FA_TRIANGLE_EXCLAMATION} Not simulated")
        elif session.fresh:
            text_dim(f"{icons.ICON_FA_GAUGE} Quick estimate")
        else:
            text_dim(f"{icons.ICON_FA_SPINNER} Estimating...")
        tooltip("The quick model follows every edit. Fire runs the full simulation." if not full else
                "These numbers are from the last Fire, of the gun as it stands now.")
        if session.baseline is not None:
            imgui.same_line()
            text_dim(f"vs {session.baseline_label}")
            imgui.same_line()
            if widgets.link(icons.ICON_FA_THUMBTACK):
                session.set_baseline(self.app.ws.title)
            tooltip("Compare from here on against the gun as it is now.")
            imgui.same_line(0, 2)
            if widgets.link(icons.ICON_FA_XMARK):
                session.clear_baseline()
            tooltip("Stop comparing.")
        elif session.estimate is not None:
            imgui.same_line()
            if widgets.link("Compare from here"):
                session.set_baseline(self.app.ws.title)

    def _full_run(self):
        session = self.app.session
        if session.current is not None and session.fired_revision == self.app.ws.revision:
            return session.current
        return None

    def _problems(self) -> None:
        session = self.app.session
        ws = self.app.ws
        if not session.error:
            if session.fired_error:
                text_wrapped_color("bad", session.fired_error)
            if session.estimate_error:
                text_wrapped_color("bad", session.estimate_error)
            return
        imgui.push_style_color(imgui.Col_.child_bg, widgets.color("bad", 0.10))
        imgui.begin_child("problems", (0, 0), imgui.ChildFlags_.auto_resize_y | imgui.ChildFlags_.borders)
        widgets.heading(f"{icons.ICON_FA_TRIANGLE_EXCLAMATION}  Problems")
        report = session.problems if session.problems_revision == ws.revision else None
        if report is None:
            text_wrapped_color("bad", session.error)
            text_dim("Looking for a fix...")
        else:
            for n, error in enumerate(report["errors"]):
                imgui.push_id(n)
                text_wrapped_color("bad", error["message"])
                if error["fix"]:
                    for change in error["fix"]:
                        text_wrapped_dim(self._describe_fix(change))
                    if n == 0 and imgui.small_button("Fix this"):
                        session.apply_fix(error["fix"])
                else:
                    text_dim("No fix found. Undo goes back to the last gun that worked.")
                imgui.pop_id()
            if report.get("fixed") and report.get("complete"):
                if widgets.primary_button("Fix all"):
                    session.fix_all()
                tooltip("Make every change listed. Undo takes them all back.")
        imgui.same_line()
        imgui.begin_disabled(not ws.undo_label)
        if imgui.button("Undo"):
            self.app.undo()
        imgui.end_disabled()
        imgui.end_child()
        imgui.pop_style_color()
        imgui.spacing()

    def _describe_fix(self, change: dict) -> str:
        path = f"{change['section']}.{change['key']}"
        f = fields.BY_PATH.get(path)
        name = f.label if f else path
        rows = self.app.rows
        if change.get("removed"):
            return f"Clear {name}."
        if f:
            return f"Set {name} from {rows.format_value(f, change['old'])} to {rows.format_value(f, change['new'])}."
        return f"Set {name} to {change['new']}."

    def _pressure_limit(self, pressure: float) -> tuple[str, str]:
        """The peak as a share of the maximum for the recipe's cartridge, and how that reads."""
        ws = self.app.ws
        cart = ws.cartridge_info(ws.recipe["cartridge"]) if ws.recipe else None
        if not cart or not cart["max_pressure"]:
            return "", ""
        share = pressure / cart["max_pressure"]
        body = cart["standard"].rsplit(" ", 2)[0]    # "NATO EPVAT 4,300 bar": the name is all a tile has room for
        return f"{share * 100:.0f} % of {body}", "bad" if share > 1.1 else "warn" if share > 1 else ""

    def _tiles(self) -> None:
        app = self.app
        session = app.session
        system = app.system
        est = session.estimate
        run = self._full_run()
        head = run.headline if run else est
        if head is None:
            text_dim("Working out the first estimate..." if not session.error else "")
            return
        base = session.baseline
        dim = not run and not session.fresh

        def delta(key: str) -> tuple[str, float]:
            if not base or not est:
                return "", 0.0
            return readouts.delta_text(est.get(key), base.get(key))

        w = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        if dim:
            imgui.push_style_var(imgui.StyleVar_.alpha, 0.65)

        cells = []
        if not head["left_muzzle"]:
            cells.append(("Projectile", "Stuck", "It doesn't leave the muzzle.", "bad", "", ""))
        else:
            v = head["muzzle_velocity"]
            d, _ = delta("muzzle_velocity")
            cells.append(("Muzzle velocity", units.fmt(v, "velocity", system), "", "", d, ""))
            d, _ = delta("muzzle_energy")
            cells.append(("Muzzle energy", units.fmt(head["muzzle_energy"], "energy", system), "", "", d, ""))
        d, _ = delta("peak_pressure")
        sub, state = self._pressure_limit(head["peak_pressure"])
        cells.append(("Peak pressure", units.fmt(head["peak_pressure"], "pressure", system), sub, state, d, ""))
        burnt = head["burnt"] * 100
        d, _ = delta("muzzle_time")
        cells.append(("Time in barrel", f"{head['muzzle_time'] * 1e3:.2f} ms", f"{burnt:.0f} % burnt", "warn" if burnt < 85 else "", d, ""))
        if head.get("impulse") is not None:
            d, _ = delta("impulse")
            cells.append(("Recoil", units.fmt(head["impulse"], "impulse", system), f"Free {units.fmt(head['free_recoil_energy'], 'energy', system, 1)}", "", d, ""))
        if head.get("status"):
            ok = session_module.action_ok(head["status"])
            rate = head.get("cyclic_rate")
            d, _ = delta("cyclic_rate")
            value = f"{rate:.0f} rpm" if rate else ("OK" if ok else "Fault")
            cells.append(("Action", value, head["status"], "" if ok else "bad", d, ""))
        if head.get("stability"):
            sg = head["stability"]
            d, _ = delta("stability")
            spin = head.get("spin_rate")
            sub = f"{abs(spin) * 60 / 6.283185 / 1e3:.0f}k rpm" if spin else ("unstable" if sg < 1 else "marginal" if sg < 1.4 else "stable")
            cells.append(("Stability", f"Sg {sg:.2f}", sub, "bad" if sg < 1 else "warn" if sg < 1.3 else "", d, ""))

        for n, (title, value, sub, state, d, ds) in enumerate(cells):
            if n % 2:
                imgui.same_line()
            widgets.tile(f"tile{n}", w, title, value, sub, state, d, ds)
        if dim:
            imgui.pop_style_var()

    def _pinned(self) -> None:
        ws = self.app.ws
        pins = [fields.BY_PATH[p] for p in ws.settings.pins if p in fields.BY_PATH]
        if imgui.collapsing_header(f"{icons.ICON_FA_THUMBTACK}  Pinned###pinned", imgui.TreeNodeFlags_.default_open):
            if not pins:
                text_wrapped_dim("Right-click any parameter and pin it here, to try things without hunting for it.")
            label_w = imgui.get_content_region_avail().x * 0.48
            imgui.indent(6)
            for f in pins:
                self.app.rows.row(f, label_w - 6)
            imgui.unindent(6)
            imgui.spacing()

    def _loading(self) -> None:
        ws = self.app.ws
        if not imgui.collapsing_header("Loading###loading"):
            return
        cart = self.cartridge()
        try:
            rows, mismatch = readouts.loading_rows(ws.gun, cart.stats if cart else None, self.app.range_panel.muzzle_x(), self.app.system)
        except (KeyError, TypeError, ZeroDivisionError):
            text_dim("Not available until the gun is complete.")
            return
        widgets.key_values(rows, "loading")
        if mismatch and imgui.button("Use the case's space as the chamber volume"):
            self.chamber_from_case()
        imgui.spacing()

    def _cards(self) -> None:
        app = self.app
        run = app.session.current
        if run is None:
            return
        stale = run.id and app.session.fired_revision != app.ws.revision
        for r in run.results:
            name = r["model"].capitalize()
            tail = "" if r["left_muzzle"] else "  (stuck)"
            if imgui.collapsing_header(f"{name} model: every number{tail}###card{r['model']}"):
                if stale:
                    text_dim("From the last Fire. The gun has changed since.")
                rows = readouts.model_rows(r, run.gun, app.system)
                widgets.key_values(rows, f"rows{r['model']}", 0.42)
                for warning in (r.get("action") or {}).get("warnings") or []:
                    text_wrapped_color("bad", warning)
                imgui.spacing()
