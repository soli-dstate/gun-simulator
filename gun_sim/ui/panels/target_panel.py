"""A plate, or a block of ballistic gelatin, downrange: what the shot does to it there and what the round carries.

terminal.py does the physics. This shows it: a verdict, the numbers, the hit replayed in 3D, a to-scale section and a
chart against range or depth.
"""

from __future__ import annotations

import math
import re
import time

import numpy as np
from imgui_bundle import imgui, implot
from imgui_bundle import icons_fontawesome_6 as icons

from .. import theme, units, widgets
from .. import api
from ..gfx.gel import GelVolume
from ..gfx.renderer import Target
from ..scene.terminal_view import TerminalView
from ..theme import Fonts
from ..widgets import text_dim, text_wrapped_dim, tooltip
from .viewport import Viewport

INCH = 0.0254
GEL = "gelatin"
SUB_CALIBRE = ("apfsds", "apds")
PLATES = [("1/4", 0.25), ("5/16", 0.3125), ("3/8", 0.375), ("1/2", 0.5), ("5/8", 0.625), ("3/4", 0.75), ("1", 1.0)]
VERDICTS = {
    "stopped": ("STOPPED", "The plate holds, marked no deeper than a scuff in the paint."),
    "cratered": ("CRATERED", "The plate stops it, but it is dented: a crater throws splash back and weakens the plate."),
    "perforated": ("PERFORATED", "It goes through the plate."),
    "ricochet": ("RICOCHET", "Too steep: the round glances off the face."),
    "breached": ("BREACHED", "It goes off on the face and the blast tears a hole through the plate."),
    "scabbed": ("SCABBED", "The squashed explosive's shock knocks a scab off the back face: it flies off inside at a few hundred m/s."),
    "spalled": ("SPALLED", "It doesn't get through, but the back face breaks away: steel flies off behind the plate."),
    "dusted": ("DUSTED", "Frangible: it turns to powder on the face, without a crater or splash back."),
    "airburst": ("AIRBURST", "The time fuze bursts it in the air before it gets there."),
    "self-destructed": ("SELF-DESTRUCTED", "It destroyed itself in flight before it got there."),
    "detonated": ("DETONATED", "Its fuze fires on contact: blast and fragments."),
}
GEL_VERDICTS = {
    "stopped": ("STOPPED", "It comes to rest in the block."),
    "through": ("THROUGH", "It goes through 1.5 m of gelatin."),
}
VERDICT_STATE = {"stopped": "good", "dusted": "good", "cratered": "warn", "ricochet": "warn", "airburst": "warn", "self-destructed": "warn",
                 "spalled": "bad", "scabbed": "bad", "perforated": "bad", "breached": "bad", "detonated": "bad", "through": "warn"}
REGIMES = {"rigid": "hard core, stays whole", "eroding": "core eroding as it goes", "splash": "splashes on the face",
           "jet": "the shaped charge's jet", "blast": "goes off on the face"}
FUZE_WHERE = {"face": "on the face", "behind": "behind the plate", "air": "in the air"}
SPALL_WHAT = {"debris": "Debris behind", "shock": "Spall (shock)", "bulge": "Spall (bulge)", "scab": "Scab"}
CORE_WHAT = {"insert": "penetrator", "rod": "rod", "body": "body", "core": "core"}
FBI = {"under": "short of the FBI's 12-18 in", "in": "inside the FBI's 12-18 in", "over": "past the FBI's 18 in"}


def quadratic(p0, p1, p2, steps: int = 12) -> list[tuple[float, float]]:
    """A quadratic curve as points, leaving out its first."""
    out = []
    for i in range(1, steps + 1):
        t = i / steps
        a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
        out.append((a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1]))
    return out


class TargetPanel:
    def __init__(self, app):
        self.app = app
        self.view3d = TerminalView(app.impact)
        self.viewport = Viewport(app)
        self.gel_volume: GelVolume | None = None
        self.inset_target: Target | None = None
        self.materials = api.target_schema()["materials"]
        s = app.ws.settings.target
        s.setdefault("distance", 91.44 if app.system == units.IMPERIAL else 100.0)
        s.setdefault("thickness", 0.375 * INCH)
        s.setdefault("angle", 0.0)
        s.setdefault("material", "ar500")
        s.setdefault("cut", False)
        s.setdefault("impact_sound", True)
        app.impact.enabled = s["impact_sound"]
        self.view3d.set_cut(s["cut"])
        self._timer: float | None = None
        self._digest_key = None
        self._facts: list = []
        self._payload: list = []
        self._parts: list = []
        self._notes: list = []
        self._auto_run = None
        self._wanting = False       # waiting for the shot it asked for, to shoot it at the target
        self._shown = None
        self._visible_frame = -1
        self._moving = False
        self._inset_hovered = False

    # ---- other panels' questions ----

    def wants_frames(self) -> bool:
        return self._visible_frame >= self.app.frame - 1 and (self._moving or self._timer is not None or self._wanting or self._inset_hovered)

    @property
    def gel(self) -> bool:
        return self.app.ws.settings.target["material"] == GEL

    # ---- shooting ----

    def _schedule(self, delay: float = 0.15) -> None:
        if self.app.session.target_result is not None:
            self._timer = time.monotonic() + delay

    def shoot(self, simulate: bool) -> None:
        session = self.app.session
        self._timer = None
        if session.current is None or (simulate and session.fired_revision != self.app.ws.revision):
            if not simulate:
                return
            self._wanting = session.fire()
            return
        session.run_target()

    def _tick(self) -> None:
        session = self.app.session
        if self._wanting and not session.jobs.busy("simulate") and session.current is not None and session.fired_revision == self.app.ws.revision:
            self._wanting = False
            session.run_target()
        if self._timer is not None and time.monotonic() >= self._timer:
            self.shoot(False)
        run = session.current
        if (run is not None and session.target_result is None and self._auto_run != run.id and not session.jobs.busy("target") and run.main["left_muzzle"]
                and session.fired_revision == self.app.ws.revision):
            self._auto_run = run.id
            session.run_target()
        r = session.target_result
        if r is not None and r is not self._shown:
            self._shown = r
            self.view3d.show({k: v for k, v in r.items() if not k.startswith("_")}, r["_gun"])
            self.viewport.dirty = True
        self._moving = self.view3d.tick(imgui.get_io().delta_time)
        if self._moving:
            self.viewport.dirty = True
        self.view3d.retired.clear()     # a mesh's buffers go when the last reference to it does

    # ---- the panel ----

    def gui(self) -> None:
        self._visible_frame = self.app.frame
        self._tick()
        font = imgui.get_font_size()
        imgui.begin_child("target side", (font * 25, 0), imgui.ChildFlags_.resize_x)
        self._controls()
        self._outcome()
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("target pictures")
        avail = imgui.get_content_region_avail()
        spacing = imgui.get_style().item_spacing
        head = imgui.get_frame_height() + spacing.y
        lower = max(avail.y * 0.36, font * 11)
        self._view_3d((avail.x, max(avail.y - lower - head - spacing.y, font * 8)))
        half = (avail.x - spacing.x) * 0.42
        title = "The wound track through the block" if self.gel else "Cross-section through the plate"
        imgui.begin_child("section", (half, lower))
        widgets.heading(title)
        self._section()
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("target chart", (0, lower))
        self._chart()
        imgui.end_child()
        imgui.end_child()

    def _controls(self) -> None:
        app = self.app
        s = app.ws.settings.target
        system = app.system
        font = imgui.get_font_size()
        material = widgets.combo("##material", s["material"], [(k, m["label"] + (f" ({m['hardness']} BHN)" if m.get("hardness") else "")) for k, m in self.materials.items()], -1)
        if material != s["material"]:
            s["material"] = material
            self._schedule()
        gel = self.gel
        if not gel:
            imgui.align_text_to_frame_padding()
            text_dim("Plate")
            imgui.same_line(font * 5)
            typed = widgets.typed_number("thick", s["thickness"], "length_mm", system, lo=1e-5, digits=3 if system == units.IMPERIAL else 2, width=font * 6)
            if typed is not None:
                s["thickness"] = typed
                self._schedule()
            imgui.spacing()
            imgui.push_style_var(imgui.StyleVar_.item_spacing, (2, 2))
            right = imgui.get_cursor_screen_pos().x + imgui.get_content_region_avail().x
            for i, (name, inches) in enumerate(PLATES):
                on = abs(inches * INCH - s["thickness"]) < 1e-6
                text = f"{name} in" if system == units.IMPERIAL else f"{inches * 25.4:.1f} mm"
                if on:
                    imgui.push_style_color(imgui.Col_.button, theme.color("accent"))
                    imgui.push_style_color(imgui.Col_.text, theme.color("accent_text"))
                if i and imgui.get_item_rect_max().x + imgui.calc_text_size(text).x + 14 < right:
                    imgui.same_line()
                if imgui.small_button(text):
                    s["thickness"] = inches * INCH
                    self._schedule()
                if on:
                    imgui.pop_style_color(2)
                tooltip(f"{name} in = {inches * 25.4:.1f} mm")
            imgui.pop_style_var()
        imgui.align_text_to_frame_padding()
        text_dim("Range")
        imgui.same_line(font * 5)
        typed = widgets.typed_number("dist", s["distance"], "length_m", system, lo=0.0, hi=5000.0, width=font * 6)
        if typed is not None:
            s["distance"] = typed
            self._schedule()
        imgui.set_next_item_width(-1)
        changed, v = imgui.slider_float("##range", math.sqrt(min(1.0, s["distance"] / 1000)), 0.0, 1.0, "")
        if changed:
            s["distance"] = float(round(1000 * v * v / 5) * 5)
            self._schedule(0.3)
        tooltip("Drag for 0 to 1000 m. Type further, up to 5 km.")
        if not gel:
            imgui.align_text_to_frame_padding()
            text_dim("Angle")
            imgui.same_line(font * 5)
            imgui.set_next_item_width(-1)
            changed, angle = imgui.slider_float("##angle", float(s["angle"]), 0.0, 80.0, "%.0f° off square")
            if changed:
                s["angle"] = float(round(angle))
                self._schedule(0.3)
        session = app.session
        imgui.begin_disabled(session.jobs.busy("target") or session.jobs.busy("simulate"))
        if widgets.primary_button("Shoot the block" if gel else "Shoot the plate", (-1, font * 1.9), "fire"):
            self.shoot(True)
        imgui.end_disabled()
        if session.jobs.busy("target"):
            text_dim("Working it out...")
        elif session.jobs.busy("simulate"):
            text_dim("Simulating the shot...")
        elif session.target_result is not None and session.target_stale:
            widgets.text_color("warn", "The gun has changed: shoot again.")
        elif session.target_result is None and session.current is None:
            text_wrapped_dim("Fire the gun first (Range tab), or press Shoot.")
        if session.target_error:
            widgets.text_wrapped_color("bad", f"Target: {session.target_error}")
        run = session.current
        if run is not None and not run.main["left_muzzle"] and session.fired_revision == app.ws.revision:
            widgets.text_wrapped_color("warn", "The last shot stuck in the bore, so nothing reaches the target.")
        imgui.separator()

    # ---- what happened ----

    def _digest(self, r: dict) -> None:
        """Works out the words for a result, once for each result and unit system."""
        key = (id(r), self.app.system)
        if key == self._digest_key:
            return
        self._digest_key = key
        if r.get("kind") == "gel":
            self._digest_gel(r)
        else:
            self._digest_plate(r)

    def _digest_plate(self, r: dict) -> None:
        system = self.app.system
        imperial = system == units.IMPERIAL
        fmt = lambda v, q, d=None: units.fmt(v, q, system, d)
        mm = lambda m: fmt(m, "length_mm", 2 if imperial else 1)
        rng = lambda m: fmt(m, "length_m")
        facts = [("Impact velocity", fmt(r["velocity"], "velocity"), f"{r['time'] * 1e3:.0f} ms after the shot", ""),
                 ("Impact energy", fmt(r["energy"], "energy"), "what arrives", ""),
                 (f"Into {r['target_label']}", mm(r["depth"]), REGIMES.get(r["regime"], str(r["regime"])), ""),
                 ("Round's penetration, RHAe", mm(r["rha_depth"]), "into rolled homogeneous armour", ""),
                 ("This plate in RHAe", mm(r["plate_rhae"]), f"{r['efficiency']:.2f}× its {'line-of-sight ' if r['angle'] else ''}thickness against this round", "")]
        if r["perforated"] and r["regime"] != "jet":
            limit = r.get("ballistic_limit")
            facts.append(("Exits at", fmt(r["residual_velocity"], "velocity"), f"it needs {fmt(limit, 'velocity')} to get through" if limit else "", "bad"))
        else:
            facts.append(("Gets through", mm(r["limit_thickness"]), "the thickest plate it would defeat here", ""))
        sp, spl = r.get("spall") or {}, r.get("splash")
        if sp.get("cause"):
            facts.append((SPALL_WHAT.get(sp["cause"], "Spall"), fmt(sp["mass"], "mass_g", 1),
                          f"{sp['count']} pieces at up to {fmt(sp['velocity'], 'velocity')}, in a {round(2 * sp['cone'])}° cone", "bad"))
        if spl:
            facts.append(("Splash back", fmt(spl["mass"], "mass_g", 2), f"about {spl['count']} pieces off the face at up to {fmt(spl['velocity'], 'velocity')}",
                          "warn" if spl["velocity"] > 150 else ""))
        self._facts = facts

        notes = []
        if sp.get("cause") == "shock":
            notes.append(("bad", "Spalls", f"The impact's shock reflects off the back face as tension ({sp['back_stress'] / 1e9:.1f} GPa against the plate's "
                                           f"{sp['strength'] / 1e9:.1f} GPa spall strength) and tears a layer {mm(sp['thickness'])} thick off it."))
        elif sp.get("cause") == "bulge":
            notes.append(("bad", "Spalls", f"It nearly gets through: the back face bulges and a dish {mm(sp['diameter'])} across cracks off it."))
        elif (sp.get("bulge") or 0) > 0:
            notes.append(("warn", "Bulges", "It nearly gets through: the back face bulges, though it holds."))
        if sp.get("cause") == "debris":
            notes.append(("bad", "Behind-armour debris", f"The plug and pieces of plate{' and rod' if r['regime'] == 'eroding' else ''} fly on in a {round(2 * sp['cone'])}° cone."))
        if spl and spl["velocity"] > 100:
            notes.append(("warn", "Splash", f"Bullet fragments spray off the face, within about {round(spl['off_face'])}° of it, at up to {fmt(spl['velocity'], 'velocity')}. "
                                            "Angle the plate down to throw them at the ground."))
        core = r["core"]
        gun = r["_gun"]
        jacket = (gun.get("projectile") or {}).get("jacket_thickness") or 0
        notes.append(("info", "Penetrator", f"{core['label']} {CORE_WHAT.get(core['what'], 'core')}, {fmt(core['mass'], 'mass_g')}, {mm(core['diameter'])} across"
                      + ("; the jacket strips off in the plate." if core["what"] == "insert" or (core["what"] == "core" and jacket > 0) else ".")
                      + (" A penetrating cap spreads the blow on its nose." if core.get("capped") else "")))
        if core.get("shatter_speed"):
            notes.append(("warn" if r.get("shattered") else "info", "Shatters" if r.get("shattered") else "Shatter speed",
                          f"A {core['label']} core breaks up on this plate above {fmt(core['shatter_speed'], 'velocity')}"
                          + (": this one does, and goes less deep than it would whole." if r.get("shattered") else ".")))
        if r["perforates_to"] is None:
            notes.append(("info", "Never gets through", "Not even at the muzzle does it defeat this plate."))
        elif r["perforates_to"] >= r["flown"] - 1:
            notes.append(("bad", "Gets through all the way", f"It defeats this plate at every range out to {rng(r['flown'])}."))
        else:
            notes.append(("bad", "Gets through", f"It defeats this plate out to {rng(r['perforates_to'])}. Beyond that the plate holds."))
        if r.get("craters_to") is not None and r["craters_to"] > 0 and r["verdict"] != "dusted":
            notes.append(("warn", "Craters the plate", f"It dents (craters) {r['target_label']} out to {rng(min(r['craters_to'], r['flown']))}. Shoot this plate with it from further away than that."))
        elif r["perforates_to"] is None:
            notes.append(("info", "Steel-safe", "It does not crater this plate even at the muzzle (keep the minimum safe distance for splash)."))
        if r.get("ricochet"):
            notes.append(("warn", "Ricochet", "At this angle it skips off the face instead of biting."))
        self._notes = notes + self._payload_notes(r)
        self._digest_payload(r)

    def _digest_gel(self, r: dict) -> None:
        system = self.app.system
        imperial = system == units.IMPERIAL
        fmt = lambda v, q, d=None: units.fmt(v, q, system, d)
        cm = lambda m: fmt(m, "drop")
        facts = [("Impact velocity", fmt(r["velocity"], "velocity"), f"{r['time'] * 1e3:.0f} ms after the shot", ""),
                 ("Impact energy", fmt(r["energy"], "energy"), "", "")]
        notes = []
        if r.get("series"):
            facts.append(("Penetration", cm(r["depth"]), FBI.get(r.get("fbi"), ""), "" if r.get("fbi") == "in" else "bad"))
            facts.append(("Expanded to", fmt(r["expanded_diameter"], "length_mm", 3 if imperial else 1), f"{r['expansion']:.2f}× its diameter", ""))
            facts.append(("Weight kept", f"{r['retained_share'] * 100:.0f} %", units.bullet_mass(r["retained_mass"], system), ""))
            facts.append(("Temporary cavity", cm(r["temporary_cavity"]), "widest stretch of the block", ""))
            facts.append(("Most energy", f"{fmt(r['peak_dedx'] * 0.01, 'energy')} per cm", f"at {cm(r['peak_depth'])}", ""))
            if r.get("yaw_depth") is not None:
                notes.append(("info", "Yaws", f"A slender bullet that doesn't open turns sideways after about {cm(r['yaw_depth'])} (its \"neck\"), tumbles and tears a wider track."))
            if r.get("fragmented"):
                notes.append(("warn", "Fragments", f"It breaks up at {cm(r['fragment_depth'])}; the fragments fly out from the track and leave much of the energy there."))
            if r["expansion"] > 1.05:
                notes.append(("info", "Expands", f"It opens to {r['expansion']:.1f}× its diameter over its first few centimetres."))
            elif re.search(r"jhp|hp|jsp|polymer_tip|bonded|monolithic", str(r.get("construction", ""))):
                notes.append(("warn", "Doesn't open", "Too slow here to expand: it goes on like a round nose."))
            rec = r.get("recovered")
            if rec and rec.get("yaw", 0) > 120:
                notes.append(("info", "Comes to rest base first", "It turned right round in the block: it is dug out with its base towards the face."))
            if rec and rec.get("petals") and rec.get("expansion", 0) > 1.05:
                notes.append(("info", "Petals", f"It opens into {rec['petals']} petals, folded back over its shank."))
        self._facts = facts
        notes += self._payload_notes(r)
        if r["verdict"] == "detonated":
            notes.append(("bad", "Detonates", "An explosive round's fuze fires on the block: see what it carries."))
        self._notes = notes
        self._digest_payload(r)

    def _digest_payload(self, r: dict) -> None:
        system = self.app.system
        fmt = lambda v, q, d=None: units.fmt(v, q, system, d)
        pay = r.get("payload") or {}
        ch = pay.get("charges") or {}
        fz = pay.get("fuze") or {}
        out = []
        if fz.get("type") and fz["type"] != "none":
            state = "not armed yet: it hits as a slug" if not fz.get("armed") else f"goes off {FUZE_WHERE[fz['where']]}" if fz.get("where") else "does not go off"
            behind = f", {fmt(fz['behind'], 'length_m', 2)} behind" if (fz.get("behind") or 0) > 0 else ""
            out.append(("Fuze", fz["type"], state + behind, "bad" if fz.get("fires") else ""))
        if (ch.get("explosive_mass") or 0) > 0:
            names = ", ".join(e[1] for e in ch.get("explosive", []))
            out.append(("Explosive", fmt(ch["explosive_mass"], "mass_g", 1), f"{names}; {fmt(ch['tnt'], 'mass_g', 1)} TNT equivalent", ""))
        if pay.get("blast"):
            b = pay["blast"]
            out.append(("Blast", fmt(b["eardrums"], "length_m", 1), f"eardrums at 35 kPa; lungs within {fmt(b['lungs'], 'length_m', 1)}, windows out to {fmt(b['windows'], 'length_m', 0)}", ""))
        f = pay.get("fragments")
        if f:
            out.append(("Fragments", f"{round(f['count']):,} × {units.bullet_mass(f['mean_mass'], system)}",
                        f"thrown at {fmt(f['velocity'], 'velocity')}; the heaviest carry 80 J to {fmt(f['lethal_radius'], 'length_m', 1)}, one per m² to {fmt(f['dense_radius'], 'length_m', 1)}", ""))
        j = pay.get("jet")
        if j:
            depth = j.get("depth") if j.get("depth") is not None else j["rha_depth"]
            lost = f"; spin costs {round((1 - j['spin_factor']) * 100)} %" if j.get("spin_factor", 1) < 0.99 else ""
            out.append(("Shaped-charge jet", fmt(depth, "length_mm", 0), f"{fmt(j['rha_depth'], 'length_mm', 0)} RHA; standoff {j['standoff_cd']:.1f} cone diameters{lost}", "bad" if j.get("works") else ""))
        if pay.get("scab") is not None:
            out.append(("Scabs plate up to", fmt(pay["scab"], "length_mm", 0), "squash head: the shock spalls the back face", ""))
        if pay.get("breach") is not None:
            out.append(("Blast breaches up to", fmt(pay["breach"], "length_mm", 1), "a contact burst on the face", ""))
        inc = pay.get("incendiary")
        if inc:
            lit = ("flashes, and follows it through" if inc.get("carried") else "flashes on the face") if inc.get("lights") else "does not light"
            out.append(("Incendiary", f"{inc['energy'] / 1e3:.1f} kJ", f"{fmt(ch.get('incendiary_mass'), 'mass_g', 2)}; {lit}", "bad" if inc.get("lights") else ""))
        tr = pay.get("tracer")
        if tr:
            out_at = f", out at {fmt(r['tracer_burnout'], 'length_m')}" if r.get("tracer_burnout") else ""
            out.append(("Tracer", tr["colour"], f"burns {tr['burn_time']:.1f} s{out_at}" + ("; still alight here" if tr.get("alight") else "; burnt out here"), ""))
        if pay.get("pyrophoric"):
            out.append(("Pyrophoric", "burns", "its fragments catch fire in the air behind the plate", "bad"))
        self._payload = out
        self._parts = r.get("parts") or []

    def _payload_notes(self, r: dict) -> list:
        system = self.app.system
        fmt = lambda v, q, d=None: units.fmt(v, q, system, d)
        rng = lambda m: fmt(m, "length_m")
        pay = r.get("payload") or {}
        fz = pay.get("fuze") or {}
        notes = []
        if fz.get("type") and fz["type"] != "none" and not fz.get("armed"):
            arming = (r["_gun"].get("projectile") or {}).get("arming_distance") or 0
            notes.append(("warn", "Fuze not armed", f"It arms {rng(arming)} from the muzzle: closer than that it is only a slug."))
        where = f", at {rng(r['fuze_burst'])}" if r.get("fuze_burst") is not None else ""
        if fz.get("airburst"):
            notes.append(("info", "Airburst", f"The time fuze bursts it {fz['airburst']:.2f} s out{where}."))
        if fz.get("self_destruct"):
            notes.append(("info", "Self-destruct", f"It destroys itself {fz['self_destruct']:.1f} s out{where}: it never gets here."))
        if fz.get("where") == "behind":
            notes.append(("bad", "Bursts behind the plate", f"The {'base fuze' if fz.get('type') == 'base' else 'delay'} sets it off {fmt(fz.get('behind'), 'length_m', 2)} past the back face."))
        j = pay.get("jet")
        if j and j.get("works"):
            left = f"; {fmt(j['residual'], 'length_mm', 0)} of it is left behind the plate." if (j.get("residual") or 0) > 0 else "."
            notes.append(("bad", "Shaped charge", f"The jet reaches {fmt(j.get('depth'), 'length_mm', 0)} into this plate, whatever the range{left}"))
        if pay.get("pyrophoric"):
            notes.append(("bad", "Depleted uranium", "The rod's fragments burn in the air behind the plate."))
        tr = pay.get("tracer")
        if tr and tr.get("alight") and r.get("perforated"):
            notes.append(("warn", "Tracer", "Still burning as it goes through: it can light fuel behind the plate."))
        return notes

    def _fact_grid(self, id_: str, facts: list) -> None:
        font = imgui.get_font_size()
        columns = max(1, int(imgui.get_content_region_avail().x / (font * 11)))
        if imgui.begin_table(id_, columns, imgui.TableFlags_.sizing_stretch_same):
            for title, value, sub, state in facts:
                imgui.table_next_column()
                text_dim(title)
                imgui.push_font(Fonts.bold, font * 1.25)
                if state in ("bad", "warn"):
                    widgets.text_color(state, value)
                else:
                    imgui.text_unformatted(value)
                imgui.pop_font()
                if sub:
                    text_wrapped_dim(sub)
                imgui.dummy((1, 3))
            imgui.end_table()

    def _outcome(self) -> None:
        r = self.app.session.target_result
        if r is None:
            return
        self._digest(r)
        system = self.app.system
        verdicts = GEL_VERDICTS if r.get("kind") == "gel" else {}
        word, why = verdicts.get(r["verdict"]) or VERDICTS.get(r["verdict"]) or (str(r["verdict"]).upper(), "")
        state = VERDICT_STATE.get(r["verdict"], "")
        font = imgui.get_font_size()
        imgui.push_font(Fonts.bold, font * 1.6)
        if state:
            widgets.text_color(state, word)
        else:
            imgui.text_unformatted(word)
        imgui.pop_font()
        if why:
            imgui.text_wrapped(why)
        at = f"at {units.fmt(r['distance'], 'length_m', system)}" if r["distance"] > 0 else "at the muzzle"
        if r.get("kind") == "gel":
            text_wrapped_dim(f"{r['target_label']} {at}, {r.get('construction_label', '')}")
        else:
            thick = units.fmt(self.app.ws.settings.target["thickness"], "length_mm", system, 3 if system == units.IMPERIAL else 1)
            text_wrapped_dim(f"{thick} {r['target_label']} {at}" + (f", {r['angle']:.0f}° off square" if r["angle"] else ""))
        imgui.spacing()
        self._fact_grid("facts", self._facts)
        if self._payload or len(self._parts) > 2:
            imgui.separator_text("What it carries")
            self._fact_grid("payload", self._payload)
            if self._parts and imgui.begin_table("parts", 3, imgui.TableFlags_.row_bg | imgui.TableFlags_.sizing_stretch_prop):
                imgui.table_setup_column("Part")
                imgui.table_setup_column("Material")
                imgui.table_setup_column("Mass")
                imgui.table_headers_row()
                for p in self._parts:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.text_unformatted(str(p["role"]))
                    imgui.table_next_column()
                    imgui.text_unformatted(str(p["label"]))
                    imgui.table_next_column()
                    imgui.text_unformatted(units.bullet_mass(p["mass"], system))
                imgui.end_table()
        if self._notes:
            imgui.separator_text("What it means")
            for kind, title, text in self._notes:
                if kind in ("bad", "warn"):
                    widgets.text_color(kind, title)
                else:
                    widgets.heading(title)
                imgui.text_wrapped(text)
                imgui.dummy((1, 2))

    # ---- the hit in 3D ----

    def _view_3d(self, size) -> None:
        view3d = self.view3d
        s = self.app.ws.settings.target
        imgui.begin_disabled(view3d.scene is None)
        if imgui.button(f"{icons.ICON_FA_ROTATE_RIGHT} Replay"):
            view3d.replay()
        imgui.end_disabled()
        tooltip("Show the hit again.")
        imgui.same_line(0, 10)
        pressed, cut = imgui.checkbox("Cut in half", s["cut"])
        if pressed:
            s["cut"] = cut
            view3d.set_cut(cut)
            self.viewport.dirty = True
        tooltip("See the crater, the hole or the wound track from the side.")
        imgui.same_line(0, 10)
        pressed, on = imgui.checkbox("Sound", s["impact_sound"])
        if pressed:
            s["impact_sound"] = on
            self.app.impact.enabled = on
        tooltip("Hear the plate ring, or the block take the hit.")
        view = self.viewport
        aspect = view.place("##target3d", size)
        d = view.drag()
        if d:
            view3d.orbit(*d)
            view.dirty = True
        wheel = view.wheel()
        if wheel:
            view3d.zoom_by(-wheel * 100)
            view.dirty = True
        if view.double_clicked():
            view3d.reset_view()
            view.dirty = True
        if view3d.scene is None:
            dl = imgui.get_window_draw_list()
            dl.add_rect_filled(view.pos, (view.pos.x + view.size.x, view.pos.y + view.size.y), theme.u32("plot_bg"), 4.0)
            message = "Shoot to see the hit here."
            w = imgui.calc_text_size(message).x
            dl.add_text((view.pos.x + (view.size.x - w) / 2, view.pos.y + view.size.y / 2 - 8), theme.u32("dim"), message)
            return
        if view.dirty:
            self._render(aspect)
        view.show()
        self._inset()

    def _render(self, aspect: float) -> None:
        app = self.app
        scene = self.view3d.draw_scene(aspect)
        if scene is None:
            return
        overlay = None
        if scene.gel is not None:
            if self.gel_volume is None:
                self.gel_volume = GelVolume(app.gl)

            def overlay(target, view_proj):
                self.gel_volume.draw(target, view_proj, scene.camera.eye, scene.gel)
        app.renderer.render(self.viewport.target, scene.camera, scene.items, scene.clipPlane, scene.pointLight, overlay)
        self.viewport.dirty = False

    def _inset(self) -> None:
        """The projectile as it was beside what's left of it, in a corner of the view."""
        view3d = self.view3d
        view = self.viewport
        self._inset_hovered = False
        if view3d.insetItems is None:
            return
        font = imgui.get_font_size()
        side = min(font * 12, view.size.y * 0.42, view.size.x * 0.3)
        if side < font * 4:
            return
        p0 = imgui.ImVec2(view.pos.x + view.size.x - side - 8, view.pos.y + 8)
        p1 = imgui.ImVec2(p0.x + side, p0.y + side)
        mouse = imgui.get_mouse_pos()
        self._inset_hovered = p0.x <= mouse.x <= p1.x and p0.y <= mouse.y <= p1.y and imgui.is_window_hovered(imgui.HoveredFlags_.child_windows)
        if self.inset_target is None:
            self.inset_target = Target(self.app.gl, 4)
        pixels = int(side * imgui.get_io().display_framebuffer_scale.x)
        fresh = self.inset_target.size != (pixels, pixels)
        if fresh:
            self.inset_target.ensure(pixels, pixels)
        if fresh or self._inset_hovered or self._moving:
            scene = view3d.inset_scene(1.0, time.monotonic())
            if scene is not None:
                self.app.renderer.render(self.inset_target, scene.camera, scene.items, scene.clipPlane, scene.pointLight)
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled(p0, p1, theme.u32("bg", 0.75), 5.0)
        dl.add_image(imgui.ImTextureRef(self.inset_target.glo), p0, p1, (0, 1), (1, 0))
        if view3d.insetCaption:
            dl.add_text((p0.x + 6, p1.y - font - 4), theme.u32("dim"), str(view3d.insetCaption))

    # ---- the to-scale drawing ----

    def _section(self) -> None:
        r = self.app.session.target_result
        avail = imgui.get_content_region_avail()
        w, h = max(avail.x, 40.0), max(avail.y, 40.0)
        origin = imgui.get_cursor_screen_pos()
        imgui.dummy((w, h))
        dl = imgui.get_window_draw_list()
        dl.push_clip_rect(origin, (origin.x + w, origin.y + h), True)
        if r is None:
            text = "Nothing shot yet."
            dl.add_text((origin.x + (w - imgui.calc_text_size(text).x) / 2, origin.y + h / 2 - 8), theme.u32("dim"), text)
        elif r.get("kind") == "gel":
            self._draw_gel(dl, r, origin, w, h)
        else:
            self._draw_plate(dl, r, origin, w, h)
        dl.pop_clip_rect()

    def _draw_gel(self, dl, r: dict, o, W: float, H: float) -> None:
        system = self.app.system
        depth = r.get("depth") or 0
        block = max(0.6, min(1.5, depth * 1.15 + 0.05))
        k = (W - 40) / block
        cy = o.y + H / 2
        x0 = o.x + 20
        span = min(0.15 * k, H / 2 - 24)
        dl.add_rect_filled((x0, cy - span), (x0 + block * k, cy + span), imgui.get_color_u32(imgui.ImVec4(214 / 255, 170 / 255, 110 / 255, 0.28)))
        s = r.get("series")
        if s and len(s["depth"]) > 1:
            d = np.asarray(s["depth"])
            for values, color in ((s["cavity"], imgui.ImVec4(220 / 255, 90 / 255, 70 / 255, 0.25)), (s["width"], imgui.ImVec4(140 / 255, 30 / 255, 25 / 255, 0.85))):
                half = np.minimum(np.maximum(np.asarray(values) * 0.5 * k, 0.6), span)
                col = imgui.get_color_u32(color)
                # Strips rather than one outline: a track can pinch to almost nothing.
                xs = x0 + d * k
                for i in range(0, len(xs) - 1, max(1, len(xs) // 300)):
                    dl.add_quad_filled((xs[i], cy - half[i]), (xs[i + 1], cy - half[i + 1]), (xs[i + 1], cy + half[i + 1]), (xs[i], cy + half[i]), col)
            for mark in (0.305, 0.457):
                x = x0 + mark * k
                self._dashed(dl, (x, cy - span - 6), (x, cy + span + 6), theme.u32("dim"))
            text = units.fmt(depth, "drop", system)
            dl.add_text((x0 + depth * k - imgui.calc_text_size(text).x / 2, cy + span + 6), theme.u32("text"), text)
        else:
            text = "It goes off on the face of the block." if r["verdict"] == "detonated" else "It never reaches the block."
            dl.add_text((o.x + (W - imgui.calc_text_size(text).x) / 2, cy - 8), theme.u32("dim"), text)
        dl.add_text((o.x + 8, o.y + 2), theme.u32("dim"), "to scale, dashed: the FBI's 12-18 in")

    @staticmethod
    def _dashed(dl, a, b, col, on: float = 4.0, off: float = 4.0) -> None:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length <= 0:
            return
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        t = 0.0
        while t < length:
            e = min(t + on, length)
            dl.add_line((a[0] + ux * t, a[1] + uy * t), (a[0] + ux * e, a[1] + uy * e), col, 1.0)
            t += on + off

    def _draw_plate(self, dl, r: dict, o, W: float, H: float) -> None:
        """The plate cut along the line of flight, at true scale, with the bullet beside it."""
        system = self.app.system
        digits = 3 if system == units.IMPERIAL else 1
        text_col, muted, accent, bad = theme.u32("text"), theme.u32("dim"), theme.u32("accent"), theme.u32("bad")
        hole = theme.u32("panel")
        gun = r["_gun"]
        p = gun["projectile"]
        rod = p.get("type") in SUB_CALIBRE
        bullet_d = p.get("penetrator_diameter") if rod else gun["barrel"]["bore_diameter"]
        bullet_l = p["length"]
        T = r["line_of_sight"]
        theta = math.radians(r["angle"])
        tan = math.tan(theta)
        depth = r.get("depth") or 0
        span_x = bullet_l * 1.6 + max(T, min(depth, 3 * T + 0.05)) * 1.5 + T * tan + 0.01
        span_y = max(bullet_d * 4, T * 1.4, 0.02)
        k = min((W - 40) / span_x, (H - 50) / span_y)
        cy = o.y + H / 2 - 6
        px0 = o.x + 20 + bullet_l * 1.4 * k
        half = (H - 40) / 2
        lean = tan * half

        def face(y):
            return px0 + (cy - y) * tan

        steel = theme.rgb("#9aa1aa") if r.get("target") == "aluminium" else theme.rgb("#6b7078")
        plate_col = imgui.get_color_u32(steel)
        Tk = T * k
        dl.add_quad_filled((px0 + lean, cy - half), (px0 + lean + Tk, cy - half), (px0 - lean + Tk, cy + half), (px0 - lean, cy + half), plate_col)
        # Hatching on the cut face, clipped by working out where each line enters and leaves the slab.
        hatch = imgui.get_color_u32(imgui.ImVec4(1, 1, 1, 0.12))
        top = cy - half
        for i in range(int(o.x - H), int(o.x + W + H), 7):
            # x = i + (y - top); x - face(y) = a + b y
            b = 1 + tan
            a = i - top - px0 - cy * tan
            y0, y1 = max(top, -a / b), min(cy + half, (Tk - a) / b)
            if y1 > y0:
                dl.add_line((i + y0 - top, y0), (i + y1 - top, y1), hatch, 1.0)

        # The hole, crater, channel or jet along the line of flight.
        r0 = bullet_d / 2 * k
        depth_px = min(depth, T) * k
        regime = r.get("regime")
        points = None
        if regime == "jet":
            rj = max(1.5, r0 * 0.25)
            points = [(face(cy - rj * 3) - 1, cy - rj * 3), (px0 + depth_px, cy - rj * 0.6), (px0 + depth_px, cy + rj * 0.6), (face(cy + rj * 3) - 1, cy + rj * 3)]
        elif r.get("perforated") or r["verdict"] == "breached":
            w = 2.2 if r["verdict"] == "breached" else 1
            points = [(face(cy - r0 * w) - 1, cy - r0 * 1.15 * w), (px0 + Tk + 2, cy - r0 * 1.6 * w), (px0 + Tk + 2, cy + r0 * 1.6 * w), (face(cy + r0 * w) - 1, cy + r0 * 1.15 * w)]
        elif depth > 0:
            w = max(r0 * 1.8, depth_px * 1.6) if regime in ("splash", "blast") else r0 * 1.1
            start = (face(cy - w) - 1, cy - w)
            end = (face(cy + w) - 1, cy + w)
            if regime in ("splash", "blast"):
                points = [start] + quadratic(start, (px0 + depth_px * 2, cy), end)
            else:
                a = (px0 + depth_px - r0, cy - r0 * 0.9)
                c = (px0 + depth_px - r0, cy + r0 * 0.9)
                points = [start, a] + quadratic(a, (px0 + depth_px + r0 * 0.6, cy), c) + [end]
        if points:
            dl.add_concave_poly_filled([imgui.ImVec2(*q) for q in points], hole)
        if r["verdict"] == "scabbed":
            sw = min(Tk * 1.2, half * 0.8)
            bx = px0 + Tk
            dl.add_ellipse_filled((bx + 18, cy), (6, sw / 2), plate_col)
            dl.add_ellipse_filled((bx, cy), (min(Tk * 0.3, 10), sw / 2), hole)

        # The bullet coming in.
        tip = face(cy) - 3
        L, R = bullet_l * k, bullet_d / 2 * k
        nose = min(L * 0.5, (3 if rod else 1.3) * R * 2)
        metal = "#8b8f96" if rod else "#545b3a" if p.get("jacket_material") == "steel" else "#c48a52"
        shape = [(tip, cy)] + quadratic((tip, cy), (tip - nose * 0.35, cy - R), (tip - nose, cy - R)) + [(tip - L, cy - R), (tip - L, cy + R), (tip - nose, cy + R)]
        shape += quadratic((tip - nose, cy + R), (tip - nose * 0.35, cy + R), (tip, cy))
        dl.add_concave_poly_filled([imgui.ImVec2(*q) for q in shape[:-1]], imgui.get_color_u32(theme.rgb(metal)))
        self._dashed(dl, (o.x + 8, cy), (tip - L - 3, cy), muted)

        def burst(x, size, col):
            for n in range(12):
                a = n / 12 * 2 * math.pi
                dl.add_line((x + math.cos(a) * size * 0.3, cy + math.sin(a) * size * 0.3), (x + math.cos(a) * size, cy + math.sin(a) * size), col, 1.5)

        fz = (r.get("payload") or {}).get("fuze") or {}
        if r.get("perforated"):
            exit_x = px0 + Tk + 10
            right = o.x + W - 10
            end_x = min(right, exit_x + 60)
            dl.add_line((exit_x, cy), (end_x, cy), bad, 2.0)
            dl.add_triangle_filled((end_x, cy), (end_x - 8, cy - 5), (end_x - 8, cy + 5), bad)
            if regime != "jet":
                dl.add_text((exit_x + 4, cy - 22), bad, units.fmt(r["residual_velocity"], "velocity", system))
            if fz.get("where") == "behind":
                burst(min(o.x + W - 30, exit_x + 70), 20, bad)
        elif fz.get("fires") and fz.get("where") == "face":
            burst(face(cy) - 6, 26, accent)
        elif regime == "splash":
            for a in (-60, -35, -15, 15, 35, 60):
                rad = math.radians(a)
                x0 = face(cy) - 4
                dl.add_line((x0, cy), (x0 - math.cos(rad) * 26, cy + math.sin(rad) * 26), accent, 1.5)

        # Dimensions.
        y_dim = cy + half + 6
        dl.add_line((px0 - lean, y_dim), (px0 - lean + Tk, y_dim), text_col, 1.0)
        text = units.fmt(T, "length_mm", system, digits) + (" line of sight" if r["angle"] else "")
        dl.add_text((px0 - lean + Tk / 2 - imgui.calc_text_size(text).x / 2, y_dim + 3), text_col, text)
        if depth > 0 and not r.get("perforated"):
            text = f"{units.fmt(depth, 'length_mm', system, digits)} deep"
            dl.add_text((face(cy - r0 * 2 - 20) - imgui.calc_text_size(text).x - 8, cy - r0 * 2 - 20), text_col, text)
        dl.add_text((o.x + 8, o.y + 2), muted, "to scale")

    # ---- the chart ----

    def _chart(self) -> None:
        r = self.app.session.target_result
        system = self.app.system
        gel = r.get("kind") == "gel" if r is not None else self.gel
        title = "Energy it leaves in the block, by depth" if gel else "Penetration against range"
        widgets.heading(title)
        if r is None or not r.get("series"):
            text_dim("Nothing to chart yet." if r is None else "It didn't enter the block.")
            return
        s = r["series"]
        size = imgui.get_content_region_avail()
        flags = implot.Flags_.no_title.value | (implot.Flags_.no_legend.value if gel else 0)
        if not implot.begin_plot("##penetration", (size.x, size.y), flags):
            return
        implot.setup_legend(implot.Location_.east, implot.LegendFlags_.outside)
        if gel:
            lab, scale, _ = units.unit("drop", system)
            elab, escale, _ = units.unit("energy", system)
            implot.setup_axes(f"depth ({lab})", f"energy left per cm ({elab})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            x = np.asarray(s["depth"], dtype=float) / scale
            y = np.asarray(s["dedx"], dtype=float) * 0.01 / escale
            implot.plot_line("energy per cm of track", x, y, spec=widgets.line_spec(1, 2.0))
        else:
            xl, xs, _ = units.unit("length_m", system)
            yl, ys, _ = units.unit("length_mm", system)
            implot.setup_axes(f"range ({xl})", f"penetration ({yl})", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            x = np.asarray(s["range"], dtype=float) / xs
            implot.plot_line(f"into {r['target_label']}", x, np.asarray(s["depth"], dtype=float) / ys, spec=widgets.line_spec(1, 2.0))
            implot.plot_line("into RHA", x, np.asarray(s["rha_depth"], dtype=float) / ys, spec=widgets.line_spec(0, 2.0))
            implot.plot_line("plate it defeats", x, np.asarray(s["limit_thickness"], dtype=float) / ys, spec=widgets.line_spec(3, 2.0, True))
            spec = implot.Spec()
            spec.line_color = theme.color("dim")
            spec.line_weight = 1.5
            los = r["line_of_sight"] / ys
            implot.plot_line("this plate", np.array([x[0], x[-1]]), np.array([los, los]), spec=spec)
        implot.end_plot()

