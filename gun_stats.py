"""Writes everything a game needs to know about a simulated gun to a JSON file.

python gun_stats.py ak74                     a built-in gun
python gun_stats.py my_gun.toml              a gun of your own (saved from the app, or by make_gun.py)
python gun_stats.py ak74 m4a1 my_gun.toml    several
python gun_stats.py --list                   the built-in guns

Each goes to stats/<name>.json. Units are in the names: _mps is m/s, _j joules, _g grams, _mm, _m, _ms, _deg, _db.
"""
import json
import math
import sys
from pathlib import Path

from gun_sim.config import Gun
from gun_sim.ui import api

RANGES = (0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 600, 800, 1000)     # m
ZERO = 100.0                # m the sights are set for
STEEL = ("rha", "ar500", "mild_steel", "aluminium")
LISTENERS = {"shooter": {}, "10m_to_the_side": {"distance": 10.0, "angle": 90.0}, "100m_behind": {"distance": 100.0, "angle": 135.0}}


def num(x, digits: int = 4):
    """Rounded to so many significant figures, or None."""
    return None if x is None or not math.isfinite(x) else float(f"{float(x):.{digits}g}")


def downrange(gun: dict, v0: float) -> tuple[dict, list]:
    path = api.trajectory({"gun": gun, "muzzle_velocity": v0, "zero_range": ZERO, "max_range": float(RANGES[-1])})
    rows = []
    for d in RANGES:
        if d > path["max_range"]:
            break
        shot = {"gun": gun, "muzzle_velocity": v0, "distance": float(d), "max_range": float(RANGES[-1])}
        gel = api.target({**shot, "target": "gelatin"})
        steel = {m: api.target({**shot, "target": m}) for m in STEEL}
        rows.append({
            "distance_m": d, "time_s": num(gel["time"]), "velocity_mps": num(gel["velocity"]), "energy_j": num(gel["energy"]),
            "drop_cm": round(gel["drop"] * 100, 1) + 0.0 if d else None,
            "penetration_mm": {m: num(h["limit_thickness"] * 1e3, 3) for m, h in steel.items()},
            "gelatin": {"outcome": gel["verdict"], "depth_mm": num(gel["depth"] * 1e3, 3),
                        "temporary_cavity_mm": num(gel.get("temporary_cavity", math.nan) * 1e3, 3),
                        "permanent_cavity_mm": num(gel.get("permanent_cavity", math.nan) * 1e3, 3),
                        "expansion": num(gel.get("expansion", math.nan), 3), "fragments": gel.get("fragmented")},
        })
    return path, rows


def stats(gun: dict) -> dict:
    g = Gun.from_dict(gun)
    shot = api.simulate({"gun": gun, "models": ["fluid"], "burst": 60 if g.action.type == "rotary" else 1})["results"][0]
    if not shot["left_muzzle"] or not shot["action"]:
        raise ValueError("the bullet doesn't leave the barrel")
    a, v0 = shot["action"], shot["muzzle_velocity"]
    rate = a["cyclic_rate"]
    times = a["shot_times"]
    if rate is None and g.action.type == "rotary" and len(times) > 20:
        rate = 60 * 10 / (times[-1] - times[-11])       # up to speed, over the last ten shots
    path, rows = downrange(gun, v0)
    sound = {name: api.synthesize({"gun": gun, "sound": where})["stats"] for name, where in LISTENERS.items()}
    return {
        "name": g.name,
        "gun": {"action": a["kind"], "trigger": a["trigger"], "automatic": not a["semi"] and a["kind"] != "manual",
                "empty_mass_kg": num(a["gun_mass"]), "barrel_travel_mm": num(g.barrel.travel * 1e3), "bore_mm": num(g.barrel.bore_diameter * 1e3),
                "magazine": a["capacity"], "feed": g.feed.type, "muzzle_device": g.muzzle_device.type,
                "trigger_pull_n": num(g.trigger.pull)},
        "fire": {"cycles": a["status"], "rounds_per_minute": num(rate), "cycle_time_ms": num((a["cycle_time"] or math.nan) * 1e3),
                 "lock_time_ms": num((a["lock_time"] or math.nan) * 1e3), "warnings": a["warnings"]},
        "round": {"bullet_mass_g": num(g.flight_mass * 1e3), "powder_mass_g": num(g.propellant.charge_mass * 1e3),
                  "ballistic_coefficient_kgm2": num(path["ballistic_coefficient"]), "drag_model": path["drag_model"]},
        "muzzle": {"velocity_mps": num(v0), "energy_j": num(0.5 * g.flight_mass * v0 * v0), "time_in_barrel_ms": num(shot["muzzle_time"] * 1e3),
                   "peak_pressure_mpa": num(shot["peak_breech_pressure"] / 1e6), "spin_rpm": num(shot["spin"]["spin_rpm"]),
                   "stability": num(path["stability"])},
        "recoil": {"held": a["stance"], "impulse_ns": num(a["impulse"]), "free_recoil_energy_j": num(a["free_recoil_energy"]),
                   "free_recoil_velocity_mps": num(a["free_recoil_velocity"]), "push_back_mm": num(a["max_recoil"] * 1e3),
                   "muzzle_rise_deg": num(math.degrees(a["max_pitch"])), "peak_force_n": num(a["peak_shoulder_force"])},
        "sound_peak_db": {name: num(s["peak_db"]) for name, s in sound.items()},
        "zero_m": ZERO,
        "downrange": rows,
    }


def main(names: list[str]) -> int:
    presets = api.list_presets()
    if names == ["--list"]:
        for key, gun in presets.items():
            print(f"{key:24}{gun['name']}")
        return 0
    if not names or any(n.startswith("-") for n in names):
        print(__doc__)
        return 1
    failed = 0
    Path("stats").mkdir(exist_ok=True)
    for name in names:
        try:
            if name in presets:
                gun = presets[name]
            elif Path(name).is_file():
                gun = api.parse_toml(Path(name).read_text(encoding="utf-8"))
            else:
                raise ValueError("no such file or built-in gun (see --list)")
            out = Path("stats") / f"{Path(name).stem if name not in presets else name}.json"
            s = stats(gun)
            out.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{s['name']}: {s['muzzle']['velocity_mps']:.0f} m/s, {s['muzzle']['energy_j']:.0f} J, "
                  f"{s['fire']['rounds_per_minute'] or 0:.0f} rounds/min -> {out}")
        except Exception as e:
            failed += 1
            print(f"{name}: {api.error_message(e)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":      # the simulator's worker processes import this file too
    sys.exit(main(sys.argv[1:]))
