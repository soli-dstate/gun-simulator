"""The numbers a shot is read out in, as text. Rows are (name, value) or (name, value, "bad"/"warn"). Nothing here draws."""

from __future__ import annotations

import math

from . import units

SUB_CALIBRE = ("apfsds", "apds")


def flight_mass(gun: dict) -> float:
    """What flies on from the muzzle: the projectile, or a sabot round's rod."""
    p = gun["projectile"]
    return p["penetrator_mass"] if p["type"] in SUB_CALIBRE else p["mass"]


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def gap_rows(g: dict | None, gun: dict) -> list:
    if not g:
        return []
    share = g["mass"] / gun["propellant"]["charge_mass"] * 100
    return [("Out of the cylinder gap", f"{g['mass'] * 1e3:.0f} mg of gas ({share:.1f} % of the charge), {g['energy']:.0f} J")]


def bed_rows(b: dict | None) -> list:
    if not b:
        return []
    if b["flame_spread_time"] is not None:
        rows = [("Whole charge alight", f"{b['flame_spread_time'] * 1e3:.3f} ms after the primer")]
    else:
        rows = [("Whole charge alight", f"only {b['lit'][-1] * 100:.0f} % by exit", "bad")]
    if b["ejected"] > 1e-7:
        rows.append(("Blown out unburnt", f"{b['ejected'] * 1e6:.1f} mg"))
    return rows


def spin_rows(s: dict | None) -> list:
    if not s or not s.get("spin_rpm"):
        return []
    sg = s["stability"]
    verdict = "unstable" if sg < 1 else "marginal" if sg < 1.4 else "stable"
    return [("Spin at the muzzle", f"{s['spin_rpm'] / 1e3:.0f}k rpm"),
            ("Stability Sg", f"{sg:.2f} ({verdict})", "bad" if sg < 1 else ""),
            ("Peak rifling torque", f"{s['peak_torque']:.2f} N·m")]


def trigger_rows(a: dict) -> list:
    if a.get("trigger_work") is None:
        return []
    kind = _cap(a["trigger"].replace("_", " "))
    then = ""
    if a.get("follow_up_work") is not None and abs(a["follow_up_work"] - a["trigger_work"]) > 1e-6:
        then = f", then {a['follow_up_work'] * 1e3:.0f} mJ"
    return [("Trigger", f"{kind}{', a pull a shot' if a['semi'] else ''}: {a['trigger_work'] * 1e3:.0f} mJ to fire{then}")]


def action_rows(a: dict | None, system: str) -> list:
    if not a:
        return []

    def deg(rad: float) -> str:
        return f"{rad * 180 / math.pi:.2f}"

    def mm(m: float) -> str:
        return units.fmt(m, "length_mm", system, 2 if system == units.IMPERIAL else 1)

    def fmt(v, q, d=None) -> str:
        return units.fmt(v, q, system, d)

    shots = len(a["shot_times"])
    rows = [("Recoil impulse (incl. gas jet)", fmt(a["impulse"], "impulse")),
            ("Free recoil", f"{fmt(a['free_recoil_velocity'], 'velocity', 2)}, {fmt(a['free_recoil_energy'], 'energy', 1)}")]
    stance = a["stance"]
    if stance in ("shoulder", "hands"):
        into = "hands" if stance == "hands" else "shoulder"
        rows += [(f"Into the {into}", f"{mm(a['max_recoil'])}, up to {fmt(a['peak_recoil_velocity'], 'velocity', 2)}"),
                 (f"Peak force on the {into}", fmt(a["peak_shoulder_force"], "force"))]
    elif stance == "mount":
        if a["battery_time"] is not None:
            rows.append(("Recoil on the mount", f"{mm(a['max_recoil'])}, up to {a['peak_recoil_velocity']:.2f} m/s; back in battery after "
                         f"{a['battery_time'] * 1e3:.0f} ms at {a['battery_speed']:.2f} m/s"))
        else:
            rows.append(("Recoil on the mount", f"{mm(a['max_recoil'])}, up to {a['peak_recoil_velocity']:.2f} m/s; not back in battery", "bad"))
        rows.append(("Peak force on the mount", f"{a['peak_shoulder_force'] / 1e3:.1f} kN"))
        if a["stop_speed"] is not None:
            rows.append(("Recoil stop", f"hit at {a['stop_speed']:.2f} m/s", "bad"))
    if stance == "mount":
        rows.append(("Jump", f"{a['max_pitch'] * 1e3:.2f} mrad"))
    else:
        rows.append(("Muzzle flip" if stance == "hands" else "Muzzle rise", f"{deg(a['max_pitch'])}°"))

    if a["kind"] == "revolver":
        rows.append(("Cylinder", f"{a['rounds'][0] + 1} of {a['capacity'] + 1} chambers loaded, {a['rounds_left']} live to come"))
    elif a.get("rounds"):
        rows.append(("Feed", f"{a['rounds'][0]} of {a['capacity']} rounds in, {a['rounds_left']} left, fed at {deg(abs(a['feed_angle']))}°"))
    rows += trigger_rows(a)

    if a["kind"] == "bolt":
        return rows
    if a["kind"] == "revolver":
        ok = a["status"] in ("fired", "empty")
        text = f"{a['status']}, {shots} shot{'s' if shots > 1 else ''}"
        if shots > 1:
            text += f" ({a['cyclic_rate']:.0f} rounds/min), muzzle climbs to {deg(a['max_pitch'])}°"
        rows.append(("Revolver", text, "" if ok else "bad"))
        if a["cylinder_lock_speed"] is not None:
            rows.append(("Cylinder onto its stop", f"{a['cylinder_lock_speed']:.0f} rad/s, {a['cylinder_lock_energy'] * 1e3:.1f} mJ"))
        if a["hammer_energy"] is not None:
            rows.append(("Hammer", f"{a['lock_time'] * 1e3:.1f} ms from the sear to ignition, hits the pin with {a['hammer_energy']:.2f} J"))
        return rows
    if a["kind"] == "rotary":
        r = a["rotary"]
        ok = a["status"] in ("fired", "empty")
        what = f"{r['stations']}-chamber revolver" if r["layout"] == "revolver" else f"{r['stations']}-barrel Gatling"
        text = f"{what}, {r['drive']}: {a['status']}, {shots} shot{'s' if shots > 1 else ''}"
        if r.get("steady_rate"):
            text += f" at {r['steady_rate']:.0f} rounds/min"
        rows.append(("Rotary", text, "" if ok else "bad"))
        if r.get("first_shot") is not None:
            text = f"{r['first_shot'] * 1e3:.0f} ms"
            if r.get("spin_up") is not None:
                text += f"; up to speed in {r['spin_up'] * 1e3:.0f} ms"
            rows.append(("Trigger to first shot", text))
        if shots > 1:
            rows.append(("Burst", f"{(a['shot_times'][-1] - a['shot_times'][0]) * 1e3:.0f} ms, the gun jumps {a['max_pitch'] * 1e3:.2f} mrad"))
        if a["motor_peak_power"] is not None:
            rows.append(("Drive", f"peaking at {a['motor_peak_power'] / 1e3:.1f} kW"))
        if a["unlock_pressure"] is not None:
            rows.append(("Chamber pressure at unlock", fmt(a["unlock_pressure"], "pressure", 1)))
        if a["gas_peak_pressure"] is not None:
            rows.append(("Peak gas cylinder pressure", fmt(a["gas_peak_pressure"], "pressure", 1)))
        return rows
    if a["kind"] == "sliding_wedge":
        ok = a["status"] == "breech opened"
        when = f" {a['open_time'] * 1e3:.0f} ms after the shot" if a["open_time"] is not None else ""
        rows.append(("Sliding wedge", f"{a['status']}{when}", "" if ok else "bad"))
        if a["case_speed"] is not None:
            rows.append(("Case thrown out", f"{a['case_speed']:.1f} m/s"))
        al = a.get("autoloader")
        if al:
            if al["loaded"]:
                text = f"{al['label']}, {al['drive']}: loaded, ready to fire {al['ready_time']:.1f} s after the shot ({al['rate']:.1f} rounds/min); {al['rounds_after']} left"
                rows.append(("Autoloader", text))
            else:
                rows.append(("Autoloader", f"{al['label']}, {al['drive']}: {al['status']}", "bad"))
            if al.get("seat_speed") is not None:
                text = f"the {'projectile' if al['two_piece'] else 'round'} seats at {fmt(al['seat_speed'], 'velocity', 2)}"
                if al.get("block_speed") is not None:
                    text += f"; the block springs shut at {al['block_speed']:.2f} m/s"
                rows.append(("Rammed home", text, "bad" if al["seat_speed"] < 1.2 else ""))
            steps = "\n".join(f"{s['start']:.2f} to {s['end']:.2f} s, {s['name']}" for s in al["stages"])
            if steps:
                rows.append(("Its cycle", steps))
        return rows

    if shots > 1:
        rows.append(("String" if a["semi"] else "Burst", f"{shots} shots in {(a['shot_times'][-1] - a['shot_times'][0]) * 1e3:.0f} ms, muzzle climbs to {deg(a['max_pitch'])}°"))
    ok = a["status"] == "cycled" or a["status"].startswith("empty")
    text = a["status"]
    if a.get("cycle_time"):
        text += f" in {a['cycle_time'] * 1e3:.1f} ms"
        if a.get("cyclic_rate"):
            text += f" ({a['cyclic_rate']:.0f} rounds/min)"
    rows.append((f"{_cap(a['kind'].replace('_', ' '))} action", text, "" if ok else "bad"))
    if a["rear_speed"] is not None:
        rows.append(("Bolt into the rear stop", fmt(a["rear_speed"], "velocity", 1)))
    else:
        rows.append(("Bolt travel", f"{mm(a['bolt_max_travel'])} of {mm(a['strokes']['stroke'])}"))
    if a["unlock_pressure"] is not None:
        rows.append(("Chamber pressure at unlock", fmt(a["unlock_pressure"], "pressure", 1)))
    if a["gas_peak_pressure"] is not None:
        rows.append(("Peak gas cylinder pressure", fmt(a["gas_peak_pressure"], "pressure", 1)))
    if a["port_cd"] is not None:
        rows.append(("Gas port discharge coefficient", f"{a['port_cd']:.2f}{' (2D)' if a.get('port_cd_2d') else ' (assumed)'}"))
    if a["hammer_energy"] is not None:
        rows.append(("Hammer", f"{a['lock_time'] * 1e3:.1f} ms from the sear to ignition, hits the pin with {a['hammer_energy']:.2f} J"))
    if a["striker_energy"] is not None:
        weak = a["striker_energy"] < a["strike_energy"]
        rows.append(("Striker", f"{a['lock_time'] * 1e3:.1f} ms from release to ignition, hits the primer with {a['striker_energy'] * 1e3:.0f} mJ "
                     f"(it needs {a['strike_energy'] * 1e3:.0f})", "bad" if weak else ""))
    if a["motor_peak_power"] is not None:
        rows.append(("Chain drive", f"motor peaking at {a['motor_peak_power']:.0f} W"))
    return rows


def evacuator_rows(e: dict | None) -> list:
    if not e:
        return []
    rows = [("Bore evacuator", f"charged to {e['peak_pressure'] / 1e6:.2f} MPa with {e['charge'] * 1e3:.0f} g of gas, blowing until {e['blow_end']:.2f} s")]
    if e.get("open_time") is not None:
        if e["clear"]:
            rows.append(("Fumes", f"the breech opens at {e['open_time']:.2f} s; the jets draw air up the bore at {e['open_flow']:.1f} m/s, sweeping it clear in {e['sweep_time']:.2f} s"))
        else:
            rows.append(("Fumes", f"the breech opens at {e['open_time']:.2f} s with too little flow left: they come back in", "bad"))
    return rows


def device_rows(d: dict | None, system: str) -> list:
    if not d:
        return []
    kind = _cap(d["dims"]["type"].replace("_", " "))
    return [(f"{kind} (2D)", f"pushes the gun forwards {units.fmt(d['impulse'], 'impulse', system)}"),
            ("Peak pressure inside", units.fmt(d["peak_pressure"], "pressure", system, 2)),
            ("Heat to its walls", f"{d['heat']:.0f} J"),
            ("Jet momentum leaving forwards", f"{d['momentum_ratio'] * 100:.0f} %")]


def model_rows(r: dict, gun: dict, system: str) -> list:
    """Every number of one model's shot."""
    v = r["muzzle_velocity"]
    rows = [("Muzzle velocity", units.fmt(v, "velocity", system, 1)),
            ("Muzzle energy", units.fmt(0.5 * gun["projectile"]["mass"] * v * v, "energy", system))]
    if gun["projectile"]["type"] in SUB_CALIBRE:
        rows.append(("The rod's, once the sabot has gone", units.fmt(0.5 * flight_mass(gun) * v * v, "energy", system)))
    rows += [("Time in barrel", f"{r['muzzle_time'] * 1e3:.3f} ms"),
             ("Peak breech pressure", units.fmt(r["peak_breech_pressure"], "pressure", system, 1)),
             ("Charge burnt at exit", f"{r['burnt_at_muzzle'] * 100:.1f} %")]
    rows += bed_rows(r.get("grain_bed")) + gap_rows(r.get("gap"), gun) + spin_rows(r.get("spin"))
    rows += action_rows(r.get("action"), system) + device_rows(r.get("device"), system) + evacuator_rows(r.get("evacuator"))
    return rows


def loading_rows(gun: dict, stats, muzzle_x_mm: float | None, system: str) -> tuple[list, bool]:
    """How the round fills the gun. Returns the rows, and whether the chamber disagrees with the case."""
    rows: list = []
    barrel, prop = gun["barrel"], gun["propellant"]
    from_case = barrel.get("chamber_shape") == "case" and stats is not None
    chamber = stats.powderSpace if from_case else barrel["chamber_volume"] * 1e6
    mismatch = False

    def vol(cm3: float) -> str:
        return units.fmt(cm3 * 1e-6, "volume", system)

    if stats is not None:
        mismatch = not from_case and abs(stats.powderSpace - chamber) > 0.1 * chamber
        rows += [("Case capacity", vol(stats.capacity)), ("Space under the projectile", vol(stats.powderSpace), "warn" if mismatch else "")]
    rows.append(("Chamber volume (solver)", vol(chamber)))
    solid = prop["charge_mass"] / prop["density"] * 1e6
    rows.append(("Powder fills", f"{solid / chamber * 100:.0f} % of the chamber", "warn" if solid >= chamber else ""))
    rows.append(("Loading density", f"{prop['charge_mass'] * 1e3 / chamber:.2f} g/cm³"))
    bore = math.pi * barrel["bore_diameter"] ** 2 / 4 * barrel["travel"] * 1e6
    rows.append(("Expansion ratio", f"{(chamber + bore) / chamber:.1f}"))
    rows.append(("Charge / projectile mass", f"{prop['charge_mass'] / gun['projectile']['mass']:.2f}"))
    if muzzle_x_mm is not None:
        rows.append(("Barrel length (bolt face to muzzle)", units.fmt(muzzle_x_mm * 1e-3, "length_mm", system, 2 if system == units.IMPERIAL else 0)))
    if stats is not None:
        rows.append(("Projectile density", f"{stats.density:.1f} g/cm³"))
    if not prop.get("grain") and not ((prop.get("form_z_k") or 0) > 1):   # a grain, or a sliver phase, finishes the burn itself
        psi = prop["form_chi"] * (1 + prop["form_lambda"] + (prop.get("form_mu") or 0))
        if abs(psi - 1) > 1e-6:
            rows.append(("Form function χ·(1+λ+μ)", f"{psi:.3f} (must be 1)", "bad"))
    return rows, mismatch


def trajectory_status(d: dict, system: str) -> str:
    bits = [f"{d['drag_model']} BC {d['ballistic_coefficient'] / 703.0696:.3f} lb/in²"]
    if d.get("stability"):
        bits.append(f"spin drift included (Sg {d['stability']:.2f})")
    if d["stop_reason"] != "max range":
        bits.append(f"flight ended at {units.fmt(d['max_range'], 'length_m', system)} ({d['stop_reason']})")
    t = d.get("tracer_burnout")
    if t:
        where = f", out at {units.fmt(t['range'], 'length_m', system)}" if t.get("range") is not None else ""
        bits.append(f"tracer burns {t['time']:.1f} s{where}")
    f = d.get("fuze")
    if f and f.get("range") is not None:
        bits.append(f"{'airburst' if f['type'] == 'time' else 'self-destructs'} at {units.fmt(f['range'], 'length_m', system)}")
    return ". ".join(bits) + "."


def delta_text(now: float | None, base: float | None) -> tuple[str, float]:
    """"+3.2 %" against the baseline, and the fraction it moved. Empty when there is nothing to say."""
    if now is None or base is None or base == 0 or not math.isfinite(now) or not math.isfinite(base):
        return "", 0.0
    frac = now / base - 1.0
    if abs(frac) < 0.0005:
        return "", 0.0
    return f"{frac * 100:+.1f} %", frac
