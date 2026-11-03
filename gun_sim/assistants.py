"""One-click helpers that change a gun for you. Each takes a gun as plain data and returns the changed gun, and what it did.

These run whole simulations, so they go to a worker process.
"""

from __future__ import annotations

from dataclasses import asdict

from . import designer, lumped
from .config import Gun

HANDGUN_STYLES = ("1911", "beretta", "polymer")


def _speed_for(gun: Gun) -> float:
    """How fast a healthy bolt reaches its stop, m/s: the designer's rule of thumb for each kind of gun."""
    if gun.appearance.style in HANDGUN_STYLES:
        return 6.0
    return 3.5 if gun.action.type == "blowback" else 5.0


def tune_action(data: dict, target_speed: float | None = None) -> dict:
    """Resize the action's main knob (gas port, bolt or spring) until it cycles cleanly."""
    gun = Gun.from_dict(data)
    if gun.action.type not in designer.KNOBS:
        return {"gun": None, "text": "This action has nothing to tune: it doesn't cycle itself."}
    shot = lumped.simulate(gun, blowdown_time=designer.BLOWDOWN)
    if not shot.left_muzzle:
        return {"gun": None, "text": "The projectile doesn't leave the barrel, so there's no recoil to tune against."}
    factor, res, knob = designer._tune_action(gun, shot, target_speed or _speed_for(gun))
    if res is None or res.status != "cycled":
        return {"gun": None, "text": "No setting of the " + designer.KNOB_LABELS.get(knob, "action") + " makes this gun cycle."}
    label = designer.KNOB_LABELS.get(knob, knob)
    speed = res.rear_speed or 0.0
    if factor == 1.0:
        return {"gun": None, "text": f"It already cycles: the bolt reaches its stop at {speed:.1f} m/s."}
    return {"gun": asdict(gun), "text": f"Resized the {label} by {factor:.2f} times. The bolt now reaches its stop at {speed:.1f} m/s."}


def tune_burn_rate(data: dict, velocity: float) -> dict:
    """The powder's burn rate that gives this muzzle velocity."""
    gun = Gun.from_dict(data)
    trial = Gun.from_dict(data)
    coeff = designer._tune_burn_rate(trial, velocity)
    gun.propellant.burn_rate_coeff = coeff
    out = lumped.simulate(gun, blowdown_time=designer.BLOWDOWN)
    if not out.left_muzzle:
        return {"gun": None, "text": "No burn rate makes that velocity from this barrel and charge."}
    return {"gun": asdict(gun), "text": f"Set the burn rate so the quick model makes {out.muzzle_velocity:.0f} m/s."}
