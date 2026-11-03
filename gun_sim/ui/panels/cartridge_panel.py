"""The round on its own: turn it, cut it in half, draw the projectile out, and read its volumes."""

from __future__ import annotations

import math

from imgui_bundle import imgui

from .. import widgets
from ..scene.cartridge import round_meshes
from ..scene.jsobj import Obj
from ..scene.mat4 import look_at, perspective, translation
from ..scene.materials import CORE_MATERIALS, ROUND_MATERIALS, m as make_material, part_material, projectile_material, sabot_material
from ..scene.meshops import item
from ..widgets import tooltip
from .viewport import Viewport


MATERIALS = {
    "case": make_material([0.86, 0.66, 0.34], 1, 0.32, [0.62, 0.45, 0.2]),
    "primer": make_material([0.78, 0.78, 0.76], 1, 0.38, [0.5, 0.5, 0.5]),
    "projectile": make_material([0.80, 0.47, 0.30], 1, 0.28, [0.55, 0.3, 0.18]),
}
DEFAULT_VIEW = (-0.35, 0.25)


class CartridgePanel:
    def __init__(self, app):
        self.app = app
        self.view = Viewport(app)
        self.yaw, self.pitch = DEFAULT_VIEW
        self.zoom = 1.0
        self.pulled = 0.0
        self.pull_target = 0.0
        self.cut = False
        self.meshes = None
        self.cart = None
        self._source = None

    def _reset(self) -> None:
        self.yaw, self.pitch = DEFAULT_VIEW
        self.zoom = 1.0
        self.view.dirty = True

    def _sync(self) -> None:
        cart = self.app.results_panel.cartridge()
        if cart is not self._source:
            self._source = cart
            self.cart = cart
            self.meshes = round_meshes(cart) if cart is not None else None
            self.view.dirty = True

    def wants_frames(self) -> bool:
        return self.pulled != self.pull_target

    def gui(self) -> None:
        self._sync()
        cart = self.cart
        pressed, self.cut = imgui.checkbox("Cut in half", self.cut)
        if pressed:
            self.view.dirty = True
        tooltip("See the powder space, the seating depth and what's inside the projectile.")
        imgui.same_line(0, 10)
        pulled = self.pull_target > 0
        pressed, pulled = imgui.checkbox("Pull the projectile", pulled)
        if pressed:
            self.pull_target = 1.0 if pulled else 0.0
        tooltip("Draw the projectile out of the case to see how deep it's seated.")
        if cart is None:
            widgets.text_wrapped_color("bad", "The case can't be built from these dimensions.")
            return
        st = cart.stats
        imgui.same_line(0, 18)
        charge = self.app.ws.gun["propellant"]["charge_mass"] * 1e3
        widgets.text_dim(f"Case {st.capacity:.2f} cm³    Powder space {st.powderSpace:.2f} cm³    Projectile {st.projVolume:.2f} cm³"
                         + (f"    Loading density {charge / st.powderSpace:.2f} g/cm³" if st.powderSpace else "")
                         + (f"    Projectile density {st.density:.1f} g/cm³" if st.density else ""))
        for w in cart.warnings or []:
            widgets.text_wrapped_color("warn", str(w))

        avail = imgui.get_content_region_avail()
        view = self.view
        aspect = view.place("##round", (avail.x, avail.y))
        d = view.drag()
        if d:
            self.yaw -= d[0] * 0.008
            self.pitch = max(-1.45, min(1.45, self.pitch + d[1] * 0.008))
            view.dirty = True
        wheel = view.wheel()
        if wheel:
            self.zoom = max(0.15, min(4.0, self.zoom * math.exp(-wheel * 0.1)))
            view.dirty = True
        if view.double_clicked():
            self._reset()
        if self.pulled != self.pull_target:
            step = 0.08
            self.pulled += math.copysign(min(step, abs(self.pull_target - self.pulled)), self.pull_target - self.pulled)
            view.dirty = True
        if view.dirty:
            self._draw(aspect)
        view.show()

    def _draw(self, aspect: float) -> None:
        cart = self.cart
        ease = self.pulled * self.pulled * (3 - 2 * self.pulled)
        pull = ease * (cart.length - cart.seat) * 0.9
        total = cart.length + pull
        fov = 30 * math.pi / 180
        half = total / 2
        fov_x = 2 * math.atan(math.tan(fov / 2) * aspect)
        # Fit the length across the view and a few radii top to bottom; back off a little when looking along the axis,
        # where the near end grows in perspective.
        fit = max(half * 1.3 / math.tan(fov_x / 2), cart.radius * 3 / math.tan(fov / 2))
        dist = (fit + half * abs(math.sin(self.yaw)) + cart.radius) * self.zoom
        eye = [dist * math.cos(self.pitch) * math.sin(self.yaw), dist * math.sin(self.pitch), dist * math.cos(self.pitch) * math.cos(self.yaw)]
        camera = Obj(eye=eye, view=look_at(eye, [0, 0, 0], [0, 1, 0]), proj=perspective(fov, aspect, dist * 0.05, dist * 4))
        x0 = -total / 2
        m = self.meshes
        head = translation(x0, 0, 0)
        proj = translation(x0 + cart.seat + pull, 0, 0)
        items = [item(m["case"], head, ROUND_MATERIALS["steelCase"] if cart.caseMetal == "steel" else MATERIALS["case"]),
                 item(m["primer"], head, MATERIALS["primer"]),
                 item(m["projectile"], proj, projectile_material(cart, MATERIALS["projectile"]))]
        if m.get("caseBody"):
            items.append(item(m["caseBody"], head, ROUND_MATERIALS["felt"]))
        if m.get("core"):
            items.append(item(m["core"], proj, CORE_MATERIALS[cart.coreMaterial]))
        for f in cart.fills or []:
            items.append(item(m[f.mesh], proj, part_material(f.material)))
        if m.get("fins"):
            items.append(item(m["fins"], proj, ROUND_MATERIALS["fins"]))
        sabot = sabot_material(cart.sabotMaterial, ROUND_MATERIALS["sabot"])
        k = 0
        while m.get(f"sabot{k}"):
            items.append(item(m[f"sabot{k}"], proj, sabot))
            k += 1
        # Cut away the half facing the camera with a plane through the axis (x), so its normal is the camera direction
        # with the x part removed.
        n = math.hypot(eye[1], eye[2]) or 1.0
        clip = [0, eye[1] / n, eye[2] / n, 0] if self.cut else None
        self.app.renderer.render(self.view.target, camera, items, clip)
        self.view.dirty = False
