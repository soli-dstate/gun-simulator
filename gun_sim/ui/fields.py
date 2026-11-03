"""The editor's model of a gun's fields: which ones exist, how they read, how much detail each is, when each applies.

Three levels of detail replace the old choice between a wizard and a wall of everything:

  ESSENTIALS  what most what-if questions change: barrel length, bullet, charge, action, device, capacity.
  STANDARD    what a designer or handloader works with: case dimensions, burn rate, gas system, springs.
  EVERYTHING  the rest, down to hammer friction and solver limits.

Independently of the level, a field that does nothing for this gun is hidden: chain gun settings on a rifle, a
suppressor's baffles with no suppressor. "Show all" lifts that, and a field with a value of its own at a deeper level
still shows up in the section's "changed" count, so nothing is ever hidden and forgotten.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Callable

from .. import config
from ..config import Gun
from . import api
from .fieldmeta import META, SECTIONS

ESSENTIALS, STANDARD, EVERYTHING = 1, 2, 3
LEVEL_NAMES = {ESSENTIALS: "Essentials", STANDARD: "Standard", EVERYTHING: "Everything"}

_ESSENTIAL = """
barrel: bore_diameter travel twist
projectile: type mass
propellant: charge_mass composition grain
action: type gun_mass
feed: type capacity
muzzle_device: type
trigger: mode
appearance: style
shooter: stance
"""

_STANDARD = """
barrel: chamber_volume chamber_shape freebore groove_depth leade_angle breech_diameter muzzle_diameter evacuator_position
        evacuator_volume evacuator_nozzles evacuator_nozzle_diameter cylinder_gap cylinder_length
case: length overall_length rim_diameter base_diameter shoulder_diameter shoulder_position shoulder_angle neck_wall body_wall
      head_thickness material combustible stub_length
projectile: construction length ogive_length meplat_diameter boat_tail_length boat_tail_angle drag_model ballistic_coefficient
            jacket_thickness jacket_material core_material hollow_point_diameter hollow_point_depth exposed_core_length
            insert_material insert_length filler filler_length tip_filler tracer liner_material liner_angle cap fuze fuze_delay
            fuze_time penetrator_mass penetrator_diameter sabot_material fin_span
propellant: burn_rate_coeff burn_rate_exp web grain_length grain_diameter perforation_diameter flash_suppressant suppressant_fraction
ignition: pressure strike_energy
action: bolt_mass bolt_travel spring_rate spring_preload unlock_travel delay_ratio locking barrel_mass hammer gas_port_position
        gas_port_diameter piston_diameter gas_volume gas_stroke gas_tube_diameter chain_rate motor_power rotary_layout rotary_drive
        barrels chambers rotary_rate dwell_angle cam_travel
muzzle_device: length outer_diameter baffles blast_chamber baffle_angle vent_fraction flare_angle mass
feed: feed_angle spring_empty spring_full select loading drive ammunition load_angle
trigger: type pull travel pull_time split
mount: stroke spring_rate recuperator_pressure recuperator_volume buffer_area buffer_orifice friction
shooter: body_mass shoulder_stiffness shoulder_damping hold_stiffness hold_damping
solver: cells wall_losses two_phase plume_resolution
listener: distance angle
atmosphere: temperature humidity pressure
"""


def _table(text: str) -> dict:
    """ "section: a b c" lines (continued by indentation) as {(section, key)}."""
    out = set()
    section = None
    for token in text.split():
        if token.endswith(":"):
            section = token[:-1]
        else:
            out.add((section, token))
    return out


_ESSENTIAL_KEYS = _table(_ESSENTIAL)
_STANDARD_KEYS = _table(_STANDARD)

# ---- when a field does something ----

GAS = {"gas", "direct_impingement", "gas_delayed"}
SELF_LOADING = GAS | {"blowback", "short_recoil", "roller_delayed", "lever_delayed"}
DELAYED = {"roller_delayed", "lever_delayed"}
MAGAZINES = {"single_stack", "double_stack", "quad_stack", "drum"}
BELTS = {"belt", "dual_belt"}
AUTOLOADERS = {"az", "mz", "bustle", "oscillating"}
SUB_CALIBRE = {"apfsds", "apds"}


def _action(g) -> str:
    return g["action"]["type"]


def _rotary_gas(g) -> bool:
    return _action(g) == "rotary" and g["action"].get("rotary_drive") == "gas"


def _hammer(g) -> bool:
    return _action(g) in SELF_LOADING and bool(g["action"].get("hammer"))


def _device(g) -> str:
    return g["muzzle_device"]["type"]


def _on(section: str, key: str) -> Callable:
    """The other field has a value: not blank, not zero, not off."""
    return lambda g: bool(g[section].get(key))


def _is(section: str, key: str, *values) -> Callable:
    return lambda g: g[section].get(key) in values


_when: dict[tuple, Callable] = {}


def _rule(section: str, keys: str, test: Callable) -> None:
    for key in keys.split():
        _when[(section, key)] = test


_rule("barrel", "evacuator_volume evacuator_nozzles evacuator_nozzle_diameter evacuator_angle", _on("barrel", "evacuator_position"))
_rule("barrel", "cylinder_gap cylinder_length", lambda g: _action(g) == "revolver")
_rule("case", "stub_length", _on("case", "combustible"))
_rule("projectile", "penetrator_mass penetrator_diameter sabot_material sabot_length sabot_offset",
      lambda g: g["projectile"]["type"] in SUB_CALIBRE)
_rule("projectile", "fin_span fin_length", _is("projectile", "type", "apfsds", "finned"))
_rule("projectile", "boom_length", _is("projectile", "type", "finned"))
_rule("projectile", "boat_tail_angle", _on("projectile", "boat_tail_length"))
_rule("projectile", "hollow_point_depth", _on("projectile", "hollow_point_diameter"))
_rule("projectile", "cannelure_position cannelure_depth", _on("projectile", "cannelure_width"))
_rule("projectile", "jacket_material exposed_core_length", _on("projectile", "jacket_thickness"))
_rule("projectile", "insert_length insert_diameter insert_position", _on("projectile", "insert_material"))
_rule("projectile", "filler_length filler_position", _on("projectile", "filler"))
_rule("projectile", "tip_filler_length", _on("projectile", "tip_filler"))
_rule("projectile", "tracer_length", _on("projectile", "tracer"))
_rule("projectile", "liner_angle liner_thickness", _on("projectile", "liner_material"))
_rule("projectile", "fuze_delay fuze_time arming_distance", _on("projectile", "fuze"))
_rule("propellant", "grain_length grain_diameter perforation_diameter", _on("propellant", "grain"))
_rule("propellant", "form_chi form_lambda form_mu form_chi_s form_lambda_s form_z_k", lambda g: not g["propellant"].get("grain"))
_rule("propellant", "suppressant_fraction", _on("propellant", "flash_suppressant"))
_rule("ignition", "duration grain_ignition_temperature", _on("solver", "two_phase"))
_rule("action", "bolt_mass bolt_travel spring_rate spring_preload", lambda g: _action(g) not in ("revolver", "rotary"))
_rule("action", "unlock_travel", lambda g: _action(g) in GAS | DELAYED | {"short_recoil"})
_rule("action", "delay_ratio bolt_head_mass", lambda g: _action(g) in DELAYED)
_rule("action", "barrel_mass locking", lambda g: _action(g) == "short_recoil")
_rule("action", "feed_force friction rear_restitution battery_restitution", lambda g: _action(g) not in ("revolver", "bolt"))
_rule("action", "hammer", lambda g: _action(g) in SELF_LOADING)
_rule("action", "hammer_inertia hammer_spring_torque hammer_spring_rate hammer_angle hammer_cock_travel hammer_trip_travel "
      "hammer_friction rate_reducer_inertia", _hammer)
_rule("action", "rate_reducer_angle", _on("action", "rate_reducer_inertia"))
_rule("action", "striker_mass striker_spring_preload striker_spring_rate striker_travel striker_precock",
      _is("trigger", "type", "striker"))
_rule("action", "cylinder_mass cylinder_radius", lambda g: _action(g) == "revolver")
_rule("action", "gas_port_position gas_port_diameter piston_diameter gas_volume gas_stroke",
      lambda g: _action(g) in GAS or _rotary_gas(g))
_rule("action", "gas_tube_length gas_tube_diameter", lambda g: _action(g) == "direct_impingement")
_rule("action", "chain_rate motor_power drive_mass chain_width sprocket_radius motor_rpm pinion_teeth drive_chain_pitch",
      lambda g: _action(g) == "chain")
_rule("action", "rotary_layout rotary_drive rotary_rate rotor_inertia cluster_radius dwell_angle rotor_damping",
      lambda g: _action(g) == "rotary")
_rule("action", "barrels", lambda g: _action(g) == "rotary" and g["action"].get("rotary_layout") == "gatling")
_rule("action", "chambers", lambda g: _action(g) == "rotary" and g["action"].get("rotary_layout") == "revolver")
_rule("action", "cam_lever starter_energy", lambda g: _action(g) == "rotary" and g["action"].get("rotary_drive") in ("gas", "recoil"))
_rule("action", "recoil_stroke", lambda g: _action(g) == "rotary" and g["action"].get("rotary_drive") == "recoil")
_rule("action", "valve_time", lambda g: _action(g) == "rotary" and g["action"].get("rotary_drive") == "hydraulic")
_rule("action", "cam_travel extractor_ratio", lambda g: _action(g) == "sliding_wedge")
_rule("muzzle_device", "length outer_diameter wall mass", lambda g: _device(g) != "none")
_rule("muzzle_device", "baffles", lambda g: _device(g) != "none")
_rule("muzzle_device", "bore_clearance blast_chamber baffle_angle", lambda g: _device(g) in ("suppressor", "brake"))
_rule("muzzle_device", "vent_fraction", lambda g: _device(g) in ("brake", "flash_hider"))
_rule("muzzle_device", "flare_angle", lambda g: _device(g) == "flash_hider")
_rule("feed", "spring_empty spring_full follower_mass friction hold_open ramp_angle", lambda g: g["feed"]["type"] in MAGAZINES)
_rule("feed", "feed_angle", lambda g: g["feed"]["type"] in MAGAZINES | BELTS)
_rule("feed", "link_mass belt_hang belt_cam_start belt_cam", lambda g: g["feed"]["type"] in BELTS)
_rule("feed", "select", _is("feed", "type", "dual_belt"))
_rule("feed", "loading", _is("feed", "type", "cylinder"))
_rule("feed", "drive ammunition load_angle gun_elevation elevation_rate index_steps drive_power ram_speed",
      lambda g: g["feed"]["type"] in AUTOLOADERS)
_rule("trigger", "da_pull da_travel", _is("trigger", "type", "double_action", "double_action_only"))
_rule("trigger", "split", _is("trigger", "mode", "semi"))
_rule("shooter", "shoulder_stiffness shoulder_damping", _is("shooter", "stance", "shoulder"))
_rule("shooter", "hold_stiffness hold_damping", _is("shooter", "stance", "hands"))
_rule("shooter", "body_mass", _is("shooter", "stance", "shoulder", "hands"))
_rule("solver", "device_resolution device_time", lambda g: _device(g) != "none")
_rule("solver", "gas_port_2d", lambda g: _action(g) in GAS)

SECTION_WHEN = {"mount": _is("shooter", "stance", "mount")}

_PREFIX = re.compile(r"^(Chain gun|Rotary|Revolver|Autoloader|Sliding wedge|Sabot round|APFSDS / finned|Finned|Dual belt|"
                     r"Cylinder|Short recoil|Rate reducer|Fuze time|Combustible case|Flash and smoke): ?", re.I)


@dataclass
class Field:
    section: str
    key: str
    label: str
    short_label: str         # without the "Chain gun:" prefix, which the rule makes redundant
    unit: str                # metric display unit, "" for none
    scale: float             # SI per metric display unit
    choices: list | None     # options of a choice ("" = none)
    flag: bool
    tier: int
    optional: bool           # None is a value: worked out by the simulator ("auto")
    integer: bool
    lo: float | None
    hi: float | None
    log: bool
    step: float | None
    help: str
    when: Callable | None = None
    soundfield: bool = False
    search_text: str = field(default="", repr=False)

    @property
    def path(self) -> str:
        return f"{self.section}.{self.key}"

    def applies(self, gun: dict) -> bool:
        try:
            return self.when is None or bool(self.when(gun))
        except (KeyError, TypeError):
            return True


def _optional_and_integer(section: str, key: str) -> tuple[bool, bool]:
    gun_fields = {f.name: f for f in dataclasses.fields(Gun)}
    if section not in gun_fields:
        return False, False
    cls = getattr(config, str(gun_fields[section].type), None)
    if cls is None or not dataclasses.is_dataclass(cls):
        return False, False
    for f in dataclasses.fields(cls):
        if f.name == key:
            text = str(f.type)
            return "None" in text, text.startswith("int")
    return False, False


def _build() -> list[Field]:
    out = []
    for section, rows in api.FIELDS.items():
        for key, label, unit, scale in rows:
            meta = META.get(f"{section}.{key}", {})
            choices = list(scale) if unit == "choice" else None
            flag = unit == "flag"
            optional, integer = _optional_and_integer(section, key)
            tier = ESSENTIALS if (section, key) in _ESSENTIAL_KEYS else STANDARD if (section, key) in _STANDARD_KEYS else EVERYTHING
            short = _PREFIX.sub("", label).split(" (")[0]   # the rest of the label is in the tooltip
            short = short[0].upper() + short[1:] if short else label
            out.append(Field(section, key, label, short, "" if choices is not None or flag else unit,
                             1.0 if choices is not None or flag else float(scale), choices, flag, tier,
                             optional or bool(meta.get("optional")), integer, meta.get("min"), meta.get("max"),
                             bool(meta.get("log")), meta.get("step"), meta.get("help", ""), _when.get((section, key)),
                             search_text=f"{section} {key.replace('_', ' ')} {label} {meta.get('help', '')}".lower()))
    for group, rows in api.SOUND_FIELDS.items():
        for key, label, unit, scale in rows:
            meta = META.get(f"sound.{key}", {})
            tier = STANDARD if (group, key) in _STANDARD_KEYS else EVERYTHING
            out.append(Field(f"sound:{group}", key, label, label, unit, float(scale), None, False, tier, False,
                             key in ("blast_cells", "sample_rate"), meta.get("min"), meta.get("max"), bool(meta.get("log")),
                             meta.get("step"), meta.get("help", ""), soundfield=True,
                             search_text=f"sound {key.replace('_', ' ')} {label} {meta.get('help', '')}".lower()))
    return out


ALL = _build()
BY_PATH = {f.path: f for f in ALL}
GUN_FIELDS = [f for f in ALL if not f.soundfield]
SECTION_FIELDS: dict[str, list[Field]] = {}
for _f in ALL:
    SECTION_FIELDS.setdefault(_f.section, []).append(_f)

GUN_SECTIONS = [s for s in SECTIONS if s["group"] == "Gun" or s["id"] == "solver"]
SECTION_TITLE = {s["id"]: s["title"] for s in SECTIONS}
SECTION_BLURB = {s["id"]: s["blurb"] for s in SECTIONS}

# Form functions a named grain works out for itself; dropped from the gun when a grain is chosen.
GRAIN_FORM = ("form_chi", "form_lambda", "form_mu", "form_chi_s", "form_lambda_s", "form_z_k")


def section_applies(section: str, gun: dict) -> bool:
    test = SECTION_WHEN.get(section)
    try:
        return test is None or bool(test(gun))
    except (KeyError, TypeError):
        return True


def get(gun: dict, f: Field):
    return (gun.get(f.section) or {}).get(f.key)


def search(text: str, gun: dict | None = None, limit: int = 40) -> list[Field]:
    """Fields matching every word typed, best first: a hit in the label beats a hit in the help."""
    words = text.lower().split()
    if not words:
        return []
    scored = []
    for f in GUN_FIELDS:
        if not all(w in f.search_text for w in words):
            continue
        label = f.label.lower()
        score = sum(2 if label.startswith(w) else 1 if w in label else 0 for w in words)
        if gun is not None and f.applies(gun):
            score += 1
        scored.append((-score, f.tier, f.label, f))
    scored.sort(key=lambda t: t[:3])
    return [t[3] for t in scored[:limit]]


def range_for(f: Field, display_value: float | None, factor: float = 1.0) -> tuple[float, float, bool]:
    """Slider range of a field in display units: past either end it grows round the value, with room to go on."""
    lo = 0.0 if f.lo is None else f.lo / factor
    hi = f.hi / factor if f.hi is not None else ((display_value or 0) * 3 if display_value and display_value > 0 else 1.0)
    v = display_value
    if v is not None:
        if v < lo:
            lo = v / 4 if v > 0 and f.log else v
        if v > hi:
            hi = v * 4
    if f.log:
        lo = max(lo, hi * 1e-6)
    return lo, hi, f.log
