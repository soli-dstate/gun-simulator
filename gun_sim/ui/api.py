"""Backend calls behind the UI.

Importing this module loads no compiled solver, so the window and the light workers stay small. The solvers load on
first use, and only ever in the worker lanes that run them (parallel.COMPILED).
"""

from __future__ import annotations

import importlib
import math
import tomllib
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .. import (action, autoloader, designer, doctor, evacuator, exterior, lumped, parallel, projectiles, rifling,
                rotary, shots, terminal)
from ..config import (ACTION_TYPES, CASE_MATERIALS, CORE_MATERIALS, CYLINDER_LOADING, DEVICE_TYPES, FEED_TYPES,
                      FIRE_MODES, LOCKINGS, PROJECTILE_TYPES, STANCES, STYLES, TRIGGER_TYPES, Gun)
from ..designer import CONFIG_DIR
from ..propellants import COMPOSITIONS, GRAINS, SUPPRESSANTS
from ..results import ShotResult
from ..sound import GROUNDS, PRESET_LABELS, PRESETS, SoundSettings

class _OnFirstUse:
    """A module that imports when something is first read from it."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(self._name), attr)


devices = _OnFirstUse("gun_sim.devices")
fluid = _OnFirstUse("gun_sim.fluid")
plume = _OnFirstUse("gun_sim.plume")
sound = _OnFirstUse("gun_sim.sound")

MODELS = ("fluid", "lumped")
ATMOSPHERE = lumped.ATMOSPHERE
MAX_POINTS = 600
BLOWDOWN = 0.025  # s after exit the bore is solved on (the sound's default), so recoil includes the gas jet

# Form layout: section -> [(field, label, display unit, SI value per display unit)].
# A "choice" field lists its options in place of the scale ("" = none); a "flag" is on/off.
FIELDS = {
    "barrel": [
        ("bore_diameter", "Bore diameter", "mm", 1e-3),
        ("travel", "Projectile travel", "mm", 1e-3),
        ("chamber_volume", "Chamber volume", "cm³", 1e-6),
        ("chamber_shape", "Chamber shape (fluid model)", "choice", ["cylinder", "case"]),
        ("twist", "Rifling twist (1 turn in; − = left-hand, 0 = smooth)", "in", 0.0254),
        ("groove_depth", "Groove depth", "mm", 1e-3),
        ("freebore", "Freebore (travel before the lands)", "mm", 1e-3),
        ("leade_angle", "Leade angle", "°", 1),
        ("breech_diameter", "Outside diameter at breech", "mm", 1e-3),
        ("muzzle_diameter", "Outside diameter at muzzle", "mm", 1e-3),
        ("evacuator_position", "Bore evacuator (travel from seat; 0 = none)", "mm", 1e-3),
        ("evacuator_volume", "Evacuator reservoir", "L", 1e-3),
        ("evacuator_nozzles", "Evacuator nozzles", "", 1),
        ("evacuator_nozzle_diameter", "Evacuator nozzle diameter", "mm", 1e-3),
        ("evacuator_angle", "Evacuator nozzle lean towards the muzzle", "°", 1),
        ("cylinder_gap", "Revolver: gap from the cylinder to the barrel (0 = none)", "mm", 1e-3),
        ("cylinder_length", "Revolver: cylinder length (blank = overall length + 1 mm)", "mm", 1e-3),
    ],
    "case": [
        ("length", "Case length", "mm", 1e-3),
        ("overall_length", "Overall length", "mm", 1e-3),
        ("rim_diameter", "Rim diameter", "mm", 1e-3),
        ("rim_thickness", "Rim thickness", "mm", 1e-3),
        ("groove_diameter", "Groove diameter", "mm", 1e-3),
        ("groove_width", "Groove width", "mm", 1e-3),
        ("base_diameter", "Base diameter", "mm", 1e-3),
        ("shoulder_diameter", "Shoulder diameter", "mm", 1e-3),
        ("shoulder_position", "Shoulder position", "mm", 1e-3),
        ("shoulder_angle", "Shoulder angle", "°", 1),
        ("neck_wall", "Neck wall", "mm", 1e-3),
        ("body_wall", "Body wall", "mm", 1e-3),
        ("head_thickness", "Head thickness", "mm", 1e-3),
        ("primer_diameter", "Primer diameter", "mm", 1e-3),
        ("primer_depth", "Primer pocket depth", "mm", 1e-3),
        ("material", "Case metal", "choice", list(CASE_MATERIALS)),
        ("combustible", "Combustible case (only a stub base is left)", "flag", None),
        ("stub_length", "Stub base length (combustible; blank = from the head)", "mm", 1e-3),
    ],
    "projectile": [
        ("type", "Projectile", "choice", list(PROJECTILE_TYPES)),
        ("construction", "Construction (blank = from the shape)", "choice", ["", *projectiles.CONSTRUCTIONS]),
        ("mass", "Mass (a sabot round's rod and sabot)", "g", 1e-3),
        ("shot_start_pressure", "Shot-start pressure", "MPa", 1e6),
        ("bore_resistance", "Bore resistance", "MPa", 1e6),
        ("engraving_pressure", "Peak engraving resistance", "MPa", 1e6),
        ("length", "Length", "mm", 1e-3),
        ("ogive_length", "Ogive length", "mm", 1e-3),
        ("meplat_diameter", "Meplat diameter", "mm", 1e-3),
        ("boat_tail_length", "Boat-tail length", "mm", 1e-3),
        ("boat_tail_angle", "Boat-tail angle", "°", 1),
        ("drag_model", "Drag model", "choice", ["G7", "G1", "LR"]),
        ("ballistic_coefficient", "Ballistic coefficient (blank = estimate)", "kg/m²", 1),
        ("ogive_radius_ratio", "Ogive radius ratio", "", 1),
        ("hollow_point_diameter", "Hollow-point diameter", "mm", 1e-3),
        ("hollow_point_depth", "Hollow-point depth", "mm", 1e-3),
        ("cannelure_position", "Cannelure position", "mm", 1e-3),
        ("cannelure_width", "Cannelure width", "mm", 1e-3),
        ("cannelure_depth", "Cannelure depth", "mm", 1e-3),
        ("jacket_thickness", "Jacket thickness (a shell's wall)", "mm", 1e-3),
        ("jacket_material", "Jacket (or body) metal", "choice", list(projectiles.JACKETS)),
        ("core_material", "Core material", "choice", list(CORE_MATERIALS)),
        ("exposed_core_length", "Exposed core length", "mm", 1e-3),
        ("insert_material", "Penetrator insert", "choice", ["", *CORE_MATERIALS]),
        ("insert_length", "Penetrator length (0 = 60 % of the room)", "mm", 1e-3),
        ("insert_diameter", "Penetrator diameter (0 = 72 % of the cavity)", "mm", 1e-3),
        ("insert_position", "Penetrator rear from the cavity floor (0 = up front)", "mm", 1e-3),
        ("filler", "Filler", "choice", ["", *projectiles.FILLS]),
        ("filler_length", "Filler length (0 = all the room left)", "mm", 1e-3),
        ("filler_position", "Filler rear from the cavity floor (0 = up front)", "mm", 1e-3),
        ("tip_filler", "Tip filler (polymer = a polymer tip)", "choice", ["", *projectiles.FILLS]),
        ("tip_filler_length", "Tip filler length (0 = 0.6 bores)", "mm", 1e-3),
        ("tracer", "Tracer", "choice", ["", *projectiles.TRACERS]),
        ("tracer_length", "Tracer length (0 = 1.5 bores)", "mm", 1e-3),
        ("liner_material", "Shaped-charge liner (HEAT)", "choice", ["", *projectiles.LINERS]),
        ("liner_angle", "Liner cone half-angle", "°", 1),
        ("liner_thickness", "Liner thickness (0 = 2.5 % of its diameter)", "mm", 1e-3),
        ("cap", "Caps (APC / APBC / APCBC)", "choice", list(projectiles.CAPS)),
        ("fuze", "Fuze", "choice", list(projectiles.FUZES)),
        ("fuze_delay", "Fuze delay after impact", "ms", 1e-3),
        ("fuze_time", "Fuze time: airburst, or self-destruct (0 = none)", "s", 1),
        ("arming_distance", "Fuze arming distance", "m", 1),
        ("penetrator_mass", "Sabot round: rod mass (blank = 60 %)", "g", 1e-3),
        ("penetrator_diameter", "Sabot round: rod diameter (blank = a fifth of the bore; APDS 0.45)", "mm", 1e-3),
        ("sabot_material", "Sabot round: sabot material", "choice", ["aluminium", "steel", "polymer"]),
        ("fin_span", "APFSDS / finned: fin span", "mm", 1e-3),
        ("fin_length", "APFSDS / finned: fin length", "mm", 1e-3),
        ("sabot_length", "Sabot round: sabot length", "mm", 1e-3),
        ("sabot_offset", "Sabot round: rod tail to the sabot's rear", "mm", 1e-3),
        ("boom_length", "Finned: tail boom length", "mm", 1e-3),
    ],
    "propellant": [
        ("charge_mass", "Charge mass", "g", 1e-3),
        ("composition", "Composition", "choice", ["", *COMPOSITIONS]),
        ("grain", "Grain shape", "choice", ["", *(g for g in GRAINS if g != "ball")]),
        ("force", "Force (impetus)", "kJ/kg", 1e3),
        ("covolume", "Covolume", "cm³/g", 1e-3),
        ("gamma", "Gamma (γ)", "", 1),
        ("density", "Solid density", "kg/m³", 1),
        ("web", "Web thickness", "mm", 1e-3),
        ("burn_rate_coeff", "Burn-rate coeff. a", "(m/s)/Paⁿ", 1),
        ("burn_rate_exp", "Burn-rate exponent n", "", 1),
        ("form_chi", "Form function χ", "", 1),
        ("form_lambda", "Form function λ", "", 1),
        ("form_mu", "Form function μ", "", 1),
        ("grain_length", "Grain length", "mm", 1e-3),
        ("grain_diameter", "Grain outer diameter", "mm", 1e-3),
        ("perforation_diameter", "Perforation diameter", "mm", 1e-3),
        ("molar_mass", "Gas molar mass", "g/mol", 1e-3),
        ("flash_suppressant", "Flash suppressant", "choice", ["", *SUPPRESSANTS]),
        ("suppressant_fraction", "Suppressant share of charge", "%", 1e-2),
    ],
    "ignition": [
        ("pressure", "Igniter pressure", "MPa", 1e6),
        ("strike_energy", "Firing pin strike the primer needs", "mJ", 1e-3),
        ("duration", "Primer flash duration (two-phase)", "ms", 1e-3),
        ("grain_ignition_temperature", "Grain ignition temperature (two-phase)", "K", 1),
    ],
    "action": [
        ("type", "Action", "choice", list(ACTION_TYPES)),
        ("gun_mass", "Gun mass (unloaded)", "kg", 1),
        ("bolt_mass", "Bolt / carrier / slide mass", "g", 1e-3),
        ("bolt_travel", "Bolt stroke (blank = enough to feed + 8 mm)", "mm", 1e-3),
        ("spring_rate", "Return spring rate", "N/mm", 1e3),
        ("spring_preload", "Return spring preload", "N", 1),
        ("unlock_travel", "Unlock travel (blank = 6 mm gas, 7 mm direct impingement, 3 mm short recoil, 5/6 mm roller/lever)", "mm", 1e-3),
        ("delay_ratio", "Delay ratio, carrier : head (roller/lever; blank = 4 / 6)", "", 1),
        ("bolt_head_mass", "Bolt head mass (roller/lever; blank = a fifth)", "g", 1e-3),
        ("barrel_mass", "Barrel mass (short recoil; blank = from its steel)", "g", 1e-3),
        ("locking", "Short recoil: how the barrel unlocks (3D view)", "choice", list(LOCKINGS)),
        ("feed_force", "Feeding drag", "N", 1),
        ("friction", "Sliding friction on the bolt group", "N", 1),
        ("hammer", "Hammer (cocked by the carrier, tripped in a burst)", "flag", None),
        ("hammer_inertia", "Hammer inertia about its pivot", "g·cm²", 1e-7),
        ("hammer_spring_torque", "Hammer spring torque, hammer down", "N·m", 1),
        ("hammer_spring_rate", "Hammer spring rate", "N·m/rad", 1),
        ("hammer_angle", "Hammer swing to the sear", "°", 1),
        ("hammer_cock_travel", "Carrier travel to cock the hammer", "mm", 1e-3),
        ("hammer_trip_travel", "Auto sear trip, from battery", "mm", 1e-3),
        ("hammer_friction", "Hammer friction on the carrier", "", 1),
        ("rate_reducer_inertia", "Rate reducer inertia (0 = none)", "g·cm²", 1e-7),
        ("rate_reducer_angle", "Rate reducer: hammer fall it drags", "°", 1),
        ("striker_mass", "Striker mass (trigger type striker)", "g", 1e-3),
        ("striker_spring_preload", "Striker spring, striker forward", "N", 1),
        ("striker_spring_rate", "Striker spring rate", "N/mm", 1e3),
        ("striker_travel", "Striker travel, forward to fully cocked", "mm", 1e-3),
        ("striker_precock", "Share of it the slide cocks", "", 1),
        ("cylinder_mass", "Revolver: cylinder mass, empty", "g", 1e-3),
        ("cylinder_radius", "Revolver: cylinder axis to the chambers (blank = room for the rims)", "mm", 1e-3),
        ("rear_restitution", "Bounce off the rear stop", "", 1),
        ("battery_restitution", "Bounce into battery", "", 1),
        ("gas_port_position", "Gas port (travel from seat; blank = 75 %, gas-delayed 10 %)", "mm", 1e-3),
        ("gas_port_diameter", "Gas port diameter", "mm", 1e-3),
        ("piston_diameter", "Piston diameter", "mm", 1e-3),
        ("gas_volume", "Gas cylinder volume", "cm³", 1e-6),
        ("gas_stroke", "Piston stroke before it vents", "mm", 1e-3),
        ("gas_tube_length", "Gas tube length (direct impingement; blank = from the port)", "mm", 1e-3),
        ("gas_tube_diameter", "Gas tube bore (direct impingement)", "mm", 1e-3),
        ("chain_rate", "Chain gun: rate with no load on the motor", "rounds/min", 1),
        ("motor_power", "Chain gun: motor's peak power", "W", 1),
        ("drive_mass", "Chain gun: drive mass at the master link", "kg", 1),
        ("chain_width", "Chain gun: track width (blank = 0.35 × overall length)", "mm", 1e-3),
        ("sprocket_radius", "Chain gun: sprocket radius (blank = width / 4)", "mm", 1e-3),
        ("motor_rpm", "Chain gun: motor speed with no load", "rpm", 1),
        ("pinion_teeth", "Chain gun: teeth on the gearbox's first pinion", "", 1),
        ("drive_chain_pitch", "Chain gun: drive chain pitch", "mm", 1e-3),
        ("rotary_layout", "Rotary: barrel cluster or revolver drum", "choice", list(rotary.LAYOUTS)),
        ("rotary_drive", "Rotary: what turns it", "choice", list(rotary.DRIVES)),
        ("barrels", "Rotary: barrels (Gatling)", "", 1),
        ("chambers", "Rotary: chambers in the drum (revolver)", "", 1),
        ("rotary_rate", "Rotary: rated rate (motor's free speed, flow limit, or design)", "rounds/min", 1),
        ("rotor_inertia", "Rotary: rotor inertia, empty (blank = from the barrels)", "kg·m²", 1),
        ("cluster_radius", "Rotary: rotor axis to each bore (blank = barrels side by side)", "mm", 1e-3),
        ("dwell_angle", "Rotary: bolt locked after the shot", "°", 1),
        ("cam_lever", "Rotary: gas piston (or barrel recoil) travel per radian", "mm/rad", 1e-3),
        ("recoil_stroke", "Rotary: barrels' recoil in the receiver (recoil drive)", "mm", 1e-3),
        ("starter_energy", "Rotary: starter cartridge's work (gas, recoil)", "J", 1),
        ("rotor_damping", "Rotary: drag growing with speed", "N·m·s/rad", 1),
        ("valve_time", "Rotary: hydraulic valve opening", "ms", 1e-3),
        ("cam_travel", "Sliding wedge: run-out over which the cam opens it", "mm", 1e-3),
        ("extractor_ratio", "Sliding wedge: extractor lever ratio", "", 1),
        ("bore_height", "Bore above the shoulder (or trunnions)", "mm", 1e-3),
        ("cg_distance", "Butt (or trunnions) to centre of mass", "mm", 1e-3),
        ("radius_of_gyration", "Radius of gyration (pitch)", "mm", 1e-3),
    ],
    "muzzle_device": [
        ("type", "Muzzle device", "choice", list(DEVICE_TYPES)),
        ("length", "Length (blank = from the bore)", "mm", 1e-3),
        ("outer_diameter", "Outer diameter (blank = from the bore)", "mm", 1e-3),
        ("baffles", "Baffles, or prongs (blank = 3 brake, 8 suppressor, 4 flash hider)", "", 1),
        ("bore_clearance", "Baffle hole over the bore", "mm", 1e-3),
        ("wall", "Wall and baffle thickness", "mm", 1e-3),
        ("blast_chamber", "Blast chamber (suppressor; blank = 5 bores)", "mm", 1e-3),
        ("baffle_angle", "Baffle cone angle (0 = flat)", "°", 1),
        ("vent_fraction", "Vent opening round the circumference (brake, flash hider)", "", 1),
        ("flare_angle", "Bore flare half-angle (flash hider)", "°", 1),
        ("mass", "Mass (blank = from its steel)", "g", 1e-3),
    ],
    "feed": [
        ("type", "Feed", "choice", list(FEED_TYPES)),
        ("capacity", "Capacity (blank = 10 / 30 / 60 / 75 / 100)", "rounds", 1),
        ("feed_angle", "Feed angle, nose towards the bore (blank = aimed at it)", "°", 1),
        ("ramp_angle", "Feed ramp angle", "°", 1),
        ("spring_empty", "Magazine spring, empty (blank = by type and round)", "N", 1),
        ("spring_full", "Magazine spring, full (blank = by type and round)", "N", 1),
        ("follower_mass", "Follower / drum rotor mass (blank = by type)", "g", 1e-3),
        ("friction", "Friction of the top round on the bolt and lips", "", 1),
        ("hold_open", "Bolt held open on an empty magazine", "flag", None),
        ("link_mass", "Belt link mass", "g", 1e-3),
        ("belt_hang", "Belt hanging from the feed tray", "mm", 1e-3),
        ("belt_cam_start", "Feed cam starts (carrier travel; blank = 20 % of stroke)", "mm", 1e-3),
        ("belt_cam", "Feed cam travel per link (blank = 35 % of stroke)", "mm", 1e-3),
        ("select", "Dual belt: the belt that feeds", "choice", ["left", "right"]),
        ("loading", "Cylinder: how it is reloaded", "choice", list(CYLINDER_LOADING)),
        ("drive", "Autoloader: drive (blank = the type's)", "choice", ["", *autoloader.DRIVES]),
        ("ammunition", "Autoloader: rounds (blank = two-piece in a carousel, else unitary)", "choice",
         ["", *autoloader.AMMUNITION]),
        ("load_angle", "Autoloader: loading angle (blank = the type's; none for an oscillating turret)", "°", 1),
        ("gun_elevation", "Autoloader: the gun's elevation when it fires", "°", 1),
        ("elevation_rate", "Autoloader: elevation drive's speed", "°/s", 1),
        ("index_steps", "Autoloader: positions turned to the chosen round", "", 1),
        ("drive_power", "Autoloader: each drive's power (blank = the type's)", "kW", 1e3),
        ("ram_speed", "Autoloader: rammer's top speed (blank = the type's)", "m/s", 1),
    ],
    "trigger": [
        ("type", "Trigger", "choice", list(TRIGGER_TYPES)),
        ("mode", "Fire", "choice", list(FIRE_MODES)),
        ("pull", "Single-action (or striker) pull", "N", 1),
        ("travel", "Single-action travel", "mm", 1e-3),
        ("da_pull", "Double-action pull", "N", 1),
        ("da_travel", "Double-action travel", "mm", 1e-3),
        ("pull_time", "Time over a double-action pull, or to thumb-cock", "ms", 1e-3),
        ("split", "Time between shots (semi, revolver)", "ms", 1e-3),
    ],
    "mount": [
        ("stroke", "Recoil stroke to the stop", "mm", 1e-3),
        ("spring_rate", "Recoil spring rate", "kN/mm", 1e6),
        ("spring_preload", "Recoil spring preload", "kN", 1e3),
        ("damping", "Linear damping", "kN·s/m", 1e3),
        ("friction", "Cradle friction", "kN", 1e3),
        ("recuperator_pressure", "Recuperator pressure in battery (0 = none)", "MPa", 1e6),
        ("recuperator_volume", "Recuperator gas volume", "L", 1e-3),
        ("recuperator_area", "Recuperator piston area", "cm²", 1e-4),
        ("buffer_area", "Buffer piston area (0 = no buffer)", "cm²", 1e-4),
        ("buffer_orifice", "Buffer orifice at the start of recoil", "mm²", 1e-6),
        ("buffer_orifice_end", "Buffer orifice at full stroke (blank = the same)", "mm²", 1e-6),
        ("counter_orifice", "Run-out orifice (blank = the buffer's)", "mm²", 1e-6),
        ("counter_buffer", "Counter-recoil buffer length", "mm", 1e-3),
        ("oil_density", "Buffer oil density", "kg/m³", 1),
        ("stop_restitution", "Bounce off the recoil stop", "", 1),
        ("elevation_stiffness", "Elevation gear stiffness", "MN·m/rad", 1e6),
        ("elevation_damping", "Elevation gear damping", "kN·m·s/rad", 1e3),
    ],
    "appearance": [
        ("style", "3D model", "choice", list(STYLES)),
    ],
    "shooter": [
        ("stance", "Hold", "choice", list(STANCES)),
        ("body_mass", "Body mass moving with the gun", "kg", 1),
        ("shoulder_stiffness", "Shoulder stiffness", "N/mm", 1e3),
        ("shoulder_damping", "Shoulder damping", "N·s/m", 1),
        ("hold_stiffness", "Hold against muzzle rise", "N·m/rad", 1),
        ("hold_damping", "Hold damping", "N·m·s/rad", 1),
    ],
    "solver": [
        ("cells", "Fluid cells", "", 1),
        ("cfl", "CFL number", "", 1),
        ("max_time", "Time limit", "ms", 1e-3),
        ("record_every", "Record every N steps", "", 1),
        ("lumped_dt", "Lumped time step", "µs", 1e-6),
        ("wall_losses", "Wall friction and heat loss in the bore", "flag", None),
        ("two_phase", "Two-phase grain bed (grains move, flame spreads)", "flag", None),
        ("device_resolution", "2D cells across the bore", "", 1),
        ("device_time", "2D muzzle device window after exit", "ms", 1e-3),
        ("gas_port_2d", "Gas port discharge coefficient from 2D", "flag", None),
        ("plume_resolution", "Flash and smoke: 2D cells across the bore", "", 1),
        ("plume_time", "Flash and smoke: 2D window after exit", "ms", 1e-3),
    ],
}


# Sound panel layout, same format as FIELDS. "ground" is a choice, not a number.
SOUND_FIELDS = {
    "listener": [
        ("distance", "Distance from muzzle (0 = shooter's ear)", "m", 1),
        ("angle", "Angle from line of fire (+ right)", "°", 1),
        ("facing", "Facing (0 = downrange, + right)", "°", 1),
        ("listener_height", "Ear height", "m", 1),
        ("muzzle_height", "Muzzle height", "m", 1),
    ],
    "atmosphere": [
        ("temperature", "Temperature", "°C", 1),
        ("humidity", "Relative humidity", "%", 1),
        ("pressure", "Air pressure", "kPa", 1e3),
    ],
    "model": [
        ("blast_cells", "Blast solver cells", "", 1),
        ("blast_radius", "Blast solver radius", "m", 1),
        ("blast_time", "Blast time after exit", "ms", 1e-3),
        ("convection_mach", "Blast convection Mach", "", 1),
        ("sample_rate", "Sample rate", "Hz", 1),
    ],
}


def sound_schema() -> dict:
    return {
        "fields": SOUND_FIELDS,
        "defaults": asdict(SoundSettings()),
        "presets": {k: {**v, "label": PRESET_LABELS[k]} for k, v in PRESETS.items()},
        "grounds": list(GROUNDS),
    }


def _f4(a: np.ndarray) -> np.ndarray:
    """A sound channel, as the audio engine plays it."""
    return np.asarray(a, dtype="<f4")


def _envelope(t: np.ndarray, y: np.ndarray, points: int = 1500) -> tuple[list, list]:
    """Min/max pairs per bucket, so a downsampled plot keeps every peak."""
    if len(y) <= 2 * points:
        return t.tolist(), y.tolist()
    edges = np.linspace(0, len(y), points + 1).astype(int)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = y[a:b]
        i, j = a + int(np.argmin(seg)), a + int(np.argmax(seg))
        for k in sorted((i, j)):
            xs.append(float(t[k]))
            ys.append(float(y[k]))
    return xs, ys


def _shot(gun: Gun, blowdown: float, ambient: float) -> tuple:
    """The fluid shot everything else builds on, solved once in its own worker.

    Returns it as a seed for parallel.submit(), so the jobs built on it don't solve it again.
    """
    shot = shots.cached(gun, blowdown, ambient, lambda: parallel.run("bore", _solve_shot, gun, blowdown, ambient))
    return gun, blowdown, ambient, shot


def _solve_shot(gun: Gun, blowdown: float, ambient: float) -> ShotResult:
    return fluid.simulate(gun, blowdown_time=blowdown, ambient_pressure=ambient)


def synthesize(payload: dict) -> dict:
    gun = Gun.from_dict(payload["gun"])
    gun.solver.cells = int(gun.solver.cells)
    gun.solver.record_every = int(gun.solver.record_every)
    settings_in = dict(payload.get("sound") or {})
    for key in ("blast_cells", "sample_rate"):
        if key in settings_in:
            settings_in[key] = int(settings_in[key])
    s = SoundSettings.from_dict(settings_in)
    # A rotary gun's drive is heard over the whole burst.
    burst = _burst_rounds(payload, gun)[0] if gun.action.type == "rotary" else 1
    return parallel.run("sound", _sound_json, gun, s, burst, seed=_shot(gun, s.blast_time, s.pressure))


def _sound_json(gun: Gun, s: SoundSettings, burst: int = 1) -> dict:
    snd = sound.synthesize(gun, s, burst)
    t = snd.start_time + np.arange(len(snd.pressure)) / snd.sample_rate
    wt, wp = _envelope(t, snd.pressure)
    nf = snd.near_field
    nt = nf["time"]
    stride = max(1, len(nt) // 800)
    return {
        "sample_rate": snd.sample_rate,
        "start_time": snd.start_time,
        "left": _f4(snd.left),
        "right": _f4(snd.right),
        "reference": _f4(snd.reference),
        "references": {k: _f4(v) for k, v in snd.references.items()},
        "crack_source": snd.crack_source,
        "events": snd.events,
        "stems": [{"name": m["name"], "kind": m["kind"], "time": m["time"], "peak": m["peak"],
                   "left": _f4(m["left"]), "right": _f4(m["right"]),
                   "reference": None if m["reference"] is None else _f4(m["reference"]),
                   "references": None if m["references"] is None
                   else {k: _f4(v) for k, v in m["references"].items()}}
                  for m in snd.stems],
        "stats": snd.stats,
        "waveform": {"time": wt, "pressure": wp},
        "near_field": {
            "radii": nf["radii"],
            "time": nt[::stride].tolist(),
            "pressure": [p[::stride].tolist() for p in nf["pressure"]],
        },
    }


def list_presets() -> dict[str, dict]:
    presets = {}
    for path in sorted(CONFIG_DIR.glob("*.toml")):
        try:
            presets[path.stem] = asdict(Gun.load(path))
        except (OSError, ValueError, tomllib.TOMLDecodeError):
            traceback.print_exc()
    return presets


def schema() -> dict:
    return {"fields": FIELDS, "presets": list_presets(), "models": list(MODELS), "sound": sound_schema(),
            "compositions": COMPOSITIONS, "grains": GRAINS, "easy": designer.schema(), "targets": target_schema(),
            "projectiles": {"designs": projectiles.designs_schema(), **projectiles.catalogue()}}


def target_schema() -> dict:
    materials = {k: {"label": a.label, "hardness": a.hardness} for k, a in terminal.ARMOURS.items()
                 if k in terminal.TARGETS}
    materials[terminal.GELATIN] = {"label": "10 % ballistic gelatin", "hardness": None}
    return {
        "materials": materials,
        "reference": {"label": terminal.ARMOURS["rha"].label, "hardness": terminal.ARMOURS["rha"].hardness},
        "cores": {k: v.label for k, v in terminal.PENETRATORS.items()},
    }


def design(payload: dict) -> dict:
    """A recipe: a whole gun from a cartridge, a load, a kind of gun and a barrel length (see designer.py)."""
    return designer.design(payload)


def projectile_design(payload: dict) -> dict:
    """A projectile design (projectiles.DESIGNS) put on the gun in payload["gun"]: the gun comes back with its
    new projectile and the case's overall length moved so the projectile's base stays where it was seated."""
    gun = Gun.from_dict(payload["gun"])
    data = asdict(gun)
    p = data["projectile"] = projectiles.fit_design(payload["design"], gun)
    if p["type"] in ("apfsds", "apds"):
        offset = p["sabot_offset"] or 0.0
    else:
        offset = p["boom_length"] if p["type"] == "finned" else 0.0
    data["case"]["overall_length"] = gun.seat + p["length"] - offset
    return {"gun": asdict(Gun.from_dict(data)), "label": projectiles.DESIGNS[payload["design"]].label}


def target(payload: dict) -> dict:
    """A steel target downrange: what the shot does to it there, and how that changes with range.

    payload: gun, muzzle_velocity (m/s), distance (m), thickness (m), angle (degrees off the plate's normal),
    target (material), max_range (m) and atmosphere as for trajectory().
    """
    gun = Gun.from_dict(payload["gun"])
    v0 = float(payload["muzzle_velocity"])
    distance = float(payload.get("distance", 100.0))
    thickness = float(payload.get("thickness", 9.525e-3))
    angle = float(payload.get("angle", 0.0))
    material = payload.get("target", "ar500")
    if material not in terminal.TARGETS:
        raise ValueError(f"unknown target {material!r}")
    if not 0 <= distance <= 5000:
        raise ValueError("the target must be between 0 and 5000 m away")
    max_range = min(5000.0, max(float(payload.get("max_range", 1000.0)), distance * 1.25, 50.0))
    atm = payload.get("atmosphere") or {}
    traj = exterior.trajectory(
        gun, v0, zero_range=min(100.0, max_range), max_range=max_range,
        atmosphere=exterior.Atmosphere(**{k: float(v) for k, v in atm.items()}) if atm else None)
    flown = float(traj.x[-1])
    if distance > flown + 1e-6:
        raise ValueError(f"the projectile comes down {flown:.0f} m out ({traj.stop_reason}), short of the target")
    at = traj.at(distance) if distance > 0 else {"velocity": v0, "time": 0.0, "drop": 0.0}
    hit = terminal.impact(gun, at["velocity"], thickness, angle, material, distance=distance, time=at["time"],
                          muzzle_velocity=v0)
    hit.update(distance=distance, time=at["time"], drop=at["drop"], muzzle_velocity=v0, flown=flown,
               tracer_burnout=traj.range_at_time(traj.tracer_burnout),
               fuze_burst=traj.range_at_time(traj.fuze_time))
    hit["parts"] = _parts_json(gun)
    if material == terminal.GELATIN:
        return hit
    # The same plate at every range out to the end of the flight.
    los = thickness / math.cos(math.radians(angle))
    armour, rha = terminal.ARMOURS[material], terminal.ARMOURS["rha"]
    core = terminal.core_of(gun)
    jet = terminal.shaped_charge(gun, projectiles.parts(gun), v0)
    ranges = np.linspace(0.0, flown, 41)
    speeds = np.interp(ranges, traj.x, traj.velocity)
    depth, depth_rha, limit = [], [], []
    for r, v in zip(ranges, speeds):
        d, lim = terminal.plate_at(gun, core, armour, float(v), float(r), jet)
        depth.append(d)
        limit.append(lim)
        depth_rha.append(terminal.plate_at(gun, core, rha, float(v), float(r), jet)[0])
    through = [float(r) for r, lim in zip(ranges, limit) if lim >= los]
    dented = [float(r) for r, d in zip(ranges, depth) if d >= terminal.CRATER]
    hit["series"] = {"range": ranges.tolist(), "velocity": speeds.tolist(), "depth": depth,
                     "rha_depth": depth_rha, "limit_thickness": limit}
    hit["perforates_to"] = max(through) if through else None
    hit["craters_to"] = max(dented) if dented else None
    return hit


def _parts_json(gun: Gun) -> list[dict]:
    """What the projectile is made of, heaviest first: [{material, label, role, mass}] (the jacket included)."""
    parts = projectiles.parts(gun)
    out: dict[tuple[str, str], float] = {}
    for pc in parts.pieces:
        if pc.mass > 0:
            out[(pc.material, pc.role)] = out.get((pc.material, pc.role), 0.0) + pc.mass
    rows = [{"material": m, "role": r, "label": projectiles.material_label(m), "mass": v} for (m, r), v in out.items()]
    if parts.jacket > 0:
        p = gun.projectile
        rows.append({"material": p.jacket_material, "role": "jacket", "mass": parts.jacket,
                     "label": projectiles.JACKETS[p.jacket_material][0]})
    return sorted(rows, key=lambda r: -r["mass"])


def _downsample(*arrays: np.ndarray) -> list[list[float]]:
    n = len(arrays[0])
    idx = np.unique(np.linspace(0, n - 1, min(n, MAX_POINTS)).astype(int)) if n else []
    return [np.asarray(a)[idx].tolist() for a in arrays]


def action_to_json(a: action.ActionResult) -> dict:
    """Recoil and action cycle. The series are already sampled finely enough to animate."""
    def floats(arr):
        return [float(f"{v:.6g}") for v in arr]
    return {
        "kind": a.kind,
        "stance": a.stance,
        "time": floats(a.time),
        "recoil": floats(a.recoil),
        "recoil_velocity": floats(a.recoil_velocity),
        "pitch": floats(a.pitch),
        "bolt": floats(a.bolt),
        "bolt_velocity": floats(a.bolt_velocity),
        "force": floats(a.force),
        "shoulder_force": floats(a.shoulder_force),
        "gas_pressure": floats(a.gas_pressure),
        "hammer": None if a.hammer is None else floats(a.hammer),
        "events": a.events,
        "warnings": a.warnings,
        "status": a.status,
        "strokes": a.strokes,
        **{k: (None if getattr(a, k) is None else float(getattr(a, k))) for k in (
            "impulse", "free_recoil_velocity", "free_recoil_energy", "max_recoil", "peak_recoil_velocity",
            "peak_shoulder_force", "max_pitch", "bolt_max_travel", "rear_speed", "cycle_time", "cyclic_rate",
            "unlock_pressure", "gas_peak_pressure", "port_cd", "gun_mass", "lock_time", "hammer_energy",
            "battery_time", "battery_speed", "stop_speed", "motor_peak_power", "open_time", "case_speed",
            "cylinder_lock_speed", "cylinder_lock_energy", "trigger_work", "follow_up_work", "striker_energy",
            "strike_energy")},
        "drive": None if a.drive is None else floats(a.drive),
        "cylinder": None if a.cylinder is None else floats(a.cylinder),
        "trigger": a.trigger,
        "semi": bool(a.semi),
        "port_cd_2d": a.port_cd_2d,
        "shot_times": [float(t) for t in a.shot_times],
        "feed": None if a.feed is None else [round(float(v), 4) for v in a.feed],
        "rounds": [int(n) for n in a.rounds],
        "rounds_left": int(a.rounds_left),
        "capacity": int(a.capacity),
        "chambered": bool(a.chambered),
        "held_open": bool(a.held_open),
        "jam": None if a.jam is None else {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                                           for k, v in a.jam.items()},
        "feed_angle": float(a.feed_angle),
        "autoloader": autoloader.to_json(a.autoloader),
        "rotary": rotary.to_json(a.rotary),
    }


def result_to_json(r: ShotResult, gun: Gun | None = None, burst: int = 1, rounds: int | None = None) -> dict:
    t, x, v, pb, pbase = _downsample(r.time, r.travel, r.velocity, r.breech_pressure, r.base_pressure)
    spin = {k: float(v) for k, v in rifling.spin_report(gun, r).items()} if gun else None
    recoil = evac = None
    if gun and r.left_muzzle and r.loads is not None:
        cycle = action.simulate(gun, r, shots=burst, rounds=rounds)
        recoil = action_to_json(cycle)
        evac = evacuator.to_json(evacuator.simulate(gun, r, cycle.open_time))
    return {
        "model": r.model,
        "left_muzzle": bool(r.left_muzzle),
        "muzzle_velocity": float(r.muzzle_velocity),
        "muzzle_time": float(r.muzzle_time),
        "peak_breech_pressure": float(r.peak_breech_pressure),
        "burnt_at_muzzle": float(r.burnt_at_muzzle),
        "time": t,
        "travel": x,
        "velocity": v,
        "breech_pressure": pb,
        "base_pressure": pbase,
        "profiles": [{"time": float(pt), "x": px.tolist(), "p": pp.tolist()} for pt, px, pp in r.profiles],
        "spin": spin,
        "action": recoil,
        "recoil_impulse": None if r.recoil_impulse is None else float(r.recoil_impulse),
        "device": devices.to_json(r.device) if r.device is not None else None,
        "grain_bed": _bed_to_json(r.grain_bed) if r.grain_bed else None,
        "evacuator": evac,
        "gap": _gap_to_json(r.gap_flow) if r.gap_flow else None,
    }


def _gap_to_json(gap: dict) -> dict:
    t, mdot = _downsample(gap["t"], gap["mdot"])
    return {"t": t, "mdot": mdot, "mass": float(gap["mass"]), "energy": float(gap["energy"]),
            "position": float(gap["position"]), "area": float(gap["area"])}


def _bed_to_json(bed: dict) -> dict:
    t, lit, burnt = _downsample(bed["t"], bed["lit"], bed["burnt"])
    return {"t": t, "lit": lit, "burnt": burnt, "flame_spread_time": bed["flame_spread_time"],
            "ejected": float(bed["ejected"]), "primer_mass": float(bed["primer_mass"])}


def simulate(payload: dict) -> dict:
    gun = Gun.from_dict(payload["gun"])
    gun.solver.cells = int(gun.solver.cells)
    gun.solver.record_every = int(gun.solver.record_every)
    if not 2 <= gun.solver.cells <= 5000:
        raise ValueError("fluid cells must be between 2 and 5000")
    models = payload.get("models") or list(MODELS)
    # The UI passes the sound's air and blowdown time, so this run is the one the sound uses too.
    blowdown = float(payload.get("blowdown", BLOWDOWN))
    ambient = float(payload.get("ambient_pressure", ATMOSPHERE))
    burst, rounds = _burst_rounds(payload, gun)
    for name in models:
        if name not in MODELS:
            raise ValueError(f"unknown model {name!r}")
    # Each model (and its recoil) runs in its own worker, alongside the sound and the flash.
    # Only the lumped model without a muzzle device can start before the fluid shot is in.
    fitted = gun.muzzle_device.type != "none"
    jobs = {}
    if "lumped" in models and not fitted:
        jobs["lumped"] = parallel.submit("lumped", _model_json, "lumped", gun, blowdown, ambient, burst, rounds)
    rest = [name for name in models if name not in jobs]
    if rest:
        seed = _shot(gun, blowdown, ambient)
        for name in rest:
            jobs[name] = parallel.submit(name, _model_json, name, gun, blowdown, ambient, burst, rounds, seed=seed)
    return {"results": [jobs[name].result() for name in models], "travel": gun.barrel.travel}


def max_burst(gun: Gun) -> int:
    return rotary.MAX_BURST if gun.action.type == "rotary" else action.MAX_BURST


def _burst_rounds(payload: dict, gun: Gun) -> tuple[int, int | None]:
    """Shots per trigger pull, and rounds in the magazine besides the chambered one (None = full)."""
    burst = int(payload.get("burst", 1))
    if not 1 <= burst <= max_burst(gun):
        raise ValueError(f"burst must be between 1 and {max_burst(gun)} shots")
    rounds = payload.get("rounds")
    if rounds is not None:
        rounds = int(rounds)
        if rounds < 0:
            raise ValueError("rounds in the magazine cannot be negative")
    return burst, rounds


def cycle(payload: dict) -> dict:
    """The action cycle (and recoil) of a shot already simulated, fired with `rounds` in the magazine.

    payload: gun, model, burst, rounds, and the blowdown and ambient_pressure the shot was simulated with.
    The firing range replays a shot this way, so its feed follows the rounds it has left.
    """
    gun = Gun.from_dict(payload["gun"])
    gun.solver.cells = int(gun.solver.cells)
    gun.solver.record_every = int(gun.solver.record_every)
    name = payload.get("model", "fluid")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}")
    blowdown = float(payload.get("blowdown", BLOWDOWN))
    ambient = float(payload.get("ambient_pressure", ATMOSPHERE))
    burst, rounds = _burst_rounds(payload, gun)
    seed = _shot(gun, blowdown, ambient) if name == "fluid" or gun.muzzle_device.type != "none" else None
    return parallel.run(name, _action_json, name, gun, blowdown, ambient, burst, rounds, seed=seed)


def _action_json(name: str, gun: Gun, blowdown: float, ambient: float, burst: int, rounds: int | None) -> dict:
    r = _model_result(name, gun, blowdown, ambient)
    if not r.left_muzzle or r.loads is None:
        raise ValueError("the projectile did not leave the muzzle, so the action did not cycle")
    return action_to_json(action.simulate(gun, r, shots=burst, rounds=rounds))


def _model_json(name: str, gun: Gun, blowdown: float, ambient: float, burst: int, rounds: int | None = None) -> dict:
    return result_to_json(_model_result(name, gun, blowdown, ambient), gun, burst, rounds)


def _model_result(name: str, gun: Gun, blowdown: float, ambient: float) -> ShotResult:
    if name == "fluid":
        r = shots.cached(gun, blowdown, ambient, lambda: _solve_shot(gun, blowdown, ambient))
    else:
        r = lumped.simulate(gun, blowdown_time=blowdown)
        if gun.muzzle_device.type != "none" and r.left_muzzle:
            # The lumped model has no 2D device of its own: borrow the fluid model's, lined up on its exit.
            f = shots.cached(gun, blowdown, ambient, lambda: _solve_shot(gun, blowdown, ambient))
            if f.device is not None:
                r.loads = devices.with_device(r.loads, f.device, r.muzzle_time - f.muzzle_time,
                                              source=f.loads, exit_time=r.muzzle_time)
                r.recoil_impulse = r.loads.impulse
    if not math.isfinite(r.muzzle_velocity) or not math.isfinite(r.peak_breech_pressure):
        raise ValueError(f"the {name} model went unstable (non-finite values); check the inputs")
    return r


def plume_field(payload: dict) -> dict:
    """Muzzle flash and smoke for the firing range: the gas leaving the muzzle, solved in 2D.

    payload: gun, and the blowdown and ambient_pressure the shot was simulated with (so the fluid run is shared).
    """
    gun = Gun.from_dict(payload["gun"])
    blowdown = float(payload.get("blowdown", BLOWDOWN))
    ambient = float(payload.get("ambient_pressure", ATMOSPHERE))
    return parallel.run("plume", _plume_json, gun, blowdown, ambient, seed=_shot(gun, blowdown, ambient))


def _plume_json(gun: Gun, blowdown: float, ambient: float) -> dict:
    return plume.to_json(*plume.simulate_cached(gun, blowdown, ambient))


def warm() -> None:
    """Boot the workers in the background while the window opens."""
    parallel.warm("bore", "sound", "plume", *MODELS)


def estimate(gun_data: dict, model: str = "lumped") -> dict:
    """The headline answers for a gun: the shot and the recoil it implies.

    The lumped model takes a fraction of a second for a small arm, so it can follow every edit, in a light lane. The
    fluid model is the full answer, for a study that wants it, and needs a lane that has the compiled solvers.
    """
    gun = Gun.from_dict(gun_data)
    r = _solve_shot(gun, BLOWDOWN, ATMOSPHERE) if model == "fluid" else lumped.simulate(gun, blowdown_time=BLOWDOWN)
    out = {"left_muzzle": bool(r.left_muzzle), "muzzle_velocity": float(r.muzzle_velocity),
           "peak_pressure": float(r.peak_breech_pressure), "burnt": float(r.burnt_at_muzzle),
           "muzzle_time": float(r.muzzle_time),
           "muzzle_energy": 0.5 * gun.flight_mass * float(r.muzzle_velocity) ** 2,
           "stability": None, "impulse": None, "free_recoil_energy": None, "status": None, "cyclic_rate": None}
    if not r.left_muzzle or not math.isfinite(r.muzzle_velocity):
        return out
    if gun.barrel.twist:
        out["stability"] = float(rifling.stability(gun, r.muzzle_velocity))
    if r.loads is not None:
        a = action.simulate(gun, r)
        out.update(impulse=float(a.impulse), free_recoil_energy=float(a.free_recoil_energy), status=a.status,
                   cyclic_rate=None if a.cyclic_rate is None else float(a.cyclic_rate))
    return out


def trajectory(payload: dict) -> dict:
    """External ballistics for a gun at a given muzzle velocity: curves plus a range table.

    payload: gun, muzzle_velocity (m/s), and optionally zero_range, max_range, sight_height (m),
    crosswind (m/s), headwind (m/s), atmosphere {temperature (C), pressure (Pa), humidity (%)}.
    """
    gun = Gun.from_dict(payload["gun"])
    v0 = float(payload["muzzle_velocity"])
    zero = float(payload.get("zero_range", 100.0))
    max_range = float(payload.get("max_range", 1000.0))
    if not 1 <= max_range <= 5000:
        raise ValueError("max range must be between 1 and 5000 m")
    if not 1 <= zero <= max_range:
        raise ValueError("zero range must be between 1 m and the max range")
    atm = payload.get("atmosphere") or {}
    traj = exterior.trajectory(
        gun, v0, zero_range=zero, max_range=max_range,
        sight_height=float(payload.get("sight_height", 0.04)),
        crosswind=float(payload.get("crosswind", 0.0)), headwind=float(payload.get("headwind", 0.0)),
        atmosphere=exterior.Atmosphere(**{k: float(v) for k, v in atm.items()}) if atm else None)
    if not np.all(np.isfinite(traj.y)):
        raise ValueError("the trajectory went unstable; check the inputs")
    x, y, v = _downsample(traj.x, traj.y, traj.velocity)
    return {
        "range": x, "drop": y, "velocity": v,
        "drag_model": traj.drag_model,
        "ballistic_coefficient": traj.ballistic_coefficient,
        "launch_angle": traj.launch_angle,
        "stop_reason": traj.stop_reason,
        "max_range": float(traj.x[-1]),
        "stability": float(traj.stability),
        "tracer_burnout": None if traj.tracer_burnout is None else
        {"time": traj.tracer_burnout, "range": traj.range_at_time(traj.tracer_burnout)},
        "fuze": None if traj.fuze_time is None else
        {"type": gun.projectile.fuze, "time": traj.fuze_time, "range": traj.range_at_time(traj.fuze_time)},
        "table": traj.table(exterior.nice_step(max_range)),
    }


def check(payload: dict) -> dict:
    """The Problems list and its assistant: every error in payload["gun"] with a fix (see doctor.py).

    payload["reference"] is the last config that passed, so a bad edit can be undone.
    """
    return doctor.check(payload["gun"], payload.get("reference"))


def parse_toml(text: str) -> dict:
    return asdict(Gun.from_dict(tomllib.loads(text)))


USER_ERRORS = (ValueError, TypeError, KeyError, tomllib.TOMLDecodeError)


def error_message(e: Exception) -> str:
    """Message for the UI; unexpected errors also get a traceback on stderr."""
    if isinstance(e, USER_ERRORS):
        return str(e)
    traceback.print_exc()
    return f"{type(e).__name__}: {e}"
