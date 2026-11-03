"""Display units, and typed entry that understands them.

The simulator works in SI throughout. These only change what the window shows and what typed numbers mean: a field
shown in millimetres takes "16 in", "1.5 ft + 3 mm" or "62/2" as readily as "406".
"""

from __future__ import annotations

import ast
import math
import operator
import re

GRAIN = 64.79891e-6  # kg

METRIC = "metric"
IMPERIAL = "imperial"

# Quantity -> {system: (label, SI per unit, decimals)}
Q = {
    "length_mm": {METRIC: ("mm", 1e-3, 1), IMPERIAL: ("in", 0.0254, 3)},
    "length_m": {METRIC: ("m", 1, 0), IMPERIAL: ("yd", 0.9144, 0)},
    "drop": {METRIC: ("cm", 0.01, 1), IMPERIAL: ("in", 0.0254, 1)},
    "mass_g": {METRIC: ("g", 1e-3, 2), IMPERIAL: ("gr", GRAIN, 1)},
    "mass_kg": {METRIC: ("kg", 1, 2), IMPERIAL: ("lb", 0.45359237, 2)},
    "velocity": {METRIC: ("m/s", 1, 0), IMPERIAL: ("ft/s", 0.3048, 0)},
    "wind": {METRIC: ("m/s", 1, 1), IMPERIAL: ("mph", 0.44704, 1)},
    "energy": {METRIC: ("J", 1, 0), IMPERIAL: ("ft·lbf", 1.3558179483, 0)},
    "pressure": {METRIC: ("MPa", 1e6, 0), IMPERIAL: ("psi", 6894.757, 0)},
    "impulse": {METRIC: ("N·s", 1, 2), IMPERIAL: ("lbf·s", 4.4482216, 2)},
    "force": {METRIC: ("N", 1, 0), IMPERIAL: ("lbf", 4.4482216, 0)},
    "volume": {METRIC: ("cm³", 1e-6, 2), IMPERIAL: ("gr H₂O", 0.0648e-6, 0)},
}

# Form field units: metric display unit -> (imperial unit, metric units per imperial unit).
FIELD_IMPERIAL = {
    "mm": ("in", 25.4),
    "g": ("gr", GRAIN * 1e3),
    "kg": ("lb", 0.45359237),
    "MPa": ("psi", 6894.757e-6),
    "cm³": ("in³", 16.387064),
    "N": ("lbf", 4.4482216),
    "N/mm": ("lbf/in", 0.17512685),
    "L": ("in³", 0.016387064),
    "m/s": ("ft/s", 0.3048),
    "kW": ("hp", 0.745699872),
}

# What can be typed after a number, by the SI value of one of it. A unit is only taken where its dimension fits.
_LENGTH = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3, "in": 0.0254, '"': 0.0254, "ft": 0.3048, "'": 0.3048, "yd": 0.9144,
           "thou": 2.54e-5, "um": 1e-6, "µm": 1e-6}
_MASS = {"mg": 1e-6, "g": 1e-3, "kg": 1.0, "t": 1e3, "gr": GRAIN, "grain": GRAIN, "grains": GRAIN, "oz": 0.028349523, "lb": 0.45359237, "lbs": 0.45359237}
_PRESSURE = {"pa": 1.0, "kpa": 1e3, "mpa": 1e6, "gpa": 1e9, "bar": 1e5, "atm": 101325.0, "psi": 6894.757, "ksi": 6894757.0}
_VOLUME = {"mm3": 1e-9, "mm³": 1e-9, "cc": 1e-6, "cm3": 1e-6, "cm³": 1e-6, "ml": 1e-6, "l": 1e-3, "in3": 1.6387064e-5, "in³": 1.6387064e-5}
_FORCE = {"n": 1.0, "kn": 1e3, "lbf": 4.4482216, "kgf": 9.80665}
_SPEED = {"m/s": 1.0, "km/h": 1 / 3.6, "ft/s": 0.3048, "fps": 0.3048, "mph": 0.44704, "kt": 0.514444}
_TIME = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "min": 60.0}
_ANGLE = {"deg": 1.0, "°": 1.0, "rad": 180 / math.pi}
_POWER = {"w": 1.0, "kw": 1e3, "hp": 745.699872}
_ENERGY = {"j": 1.0, "kj": 1e3, "mj": 1e-3}
_RATE = {"n/m": 1.0, "n/mm": 1e3, "lbf/in": 175.12685}

_BY_DISPLAY = {"mm": _LENGTH, "m": _LENGTH, "in": _LENGTH, "yd": _LENGTH, "g": _MASS, "kg": _MASS, "gr": _MASS, "lb": _MASS,
               "MPa": _PRESSURE, "psi": _PRESSURE, "Pa": _PRESSURE, "kPa": _PRESSURE, "bar": _PRESSURE,
               "cm³": _VOLUME, "in³": _VOLUME, "L": _VOLUME, "N": _FORCE, "lbf": _FORCE, "m/s": _SPEED, "ft/s": _SPEED,
               "s": _TIME, "ms": _TIME, "µs": _TIME, "°": _ANGLE, "kW": _POWER, "W": _POWER, "hp": _POWER, "mJ": _ENERGY, "J": _ENERGY,
               "N/mm": _RATE, "lbf/in": _RATE, "N/m": _RATE}


def unit(q: str, system: str) -> tuple:
    return Q[q][system]


def fmt(si, q: str, system: str, digits: int | None = None) -> str:
    """ "838 m/s" or "2749 ft/s". digits overrides the quantity's usual decimals."""
    if si is None or not math.isfinite(si):
        return "—"
    lab, scale, d = Q[q][system]
    return f"{si / scale:.{d if digits is None else digits}f} {lab}"


def num(si, q: str, system: str) -> float:
    return si / Q[q][system][1]


def bullet_mass(kg: float, system: str) -> str:
    """Bullet weight the way it is quoted in both systems: "124 gr (8.04 g)" or "8.04 g (124 gr)"."""
    grains = kg / GRAIN
    gr, g = f"{grains:.{1 if grains < 100 else 0}f} gr", f"{kg * 1e3:.2f} g"
    return f"{gr} ({g})" if system == IMPERIAL else f"{g} ({gr})"


def field_unit(name: str, scale: float, system: str) -> tuple[str, float]:
    """(display unit, SI per display unit) of a field whose metric unit is name and scale scale."""
    if system == IMPERIAL and name in FIELD_IMPERIAL:
        imperial, factor = FIELD_IMPERIAL[name]
        return imperial, scale * factor
    return name, scale


_NUMBER = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
# What a unit applies to: a number, a fraction ("3/8 in" is three eighths of an inch, not 3 / (8 in)), or brackets.
_NUMBER_UNIT = re.compile(rf"(\([^()]*\)|{_NUMBER}(?:\s*/\s*{_NUMBER})?)\s*([a-zA-Zµ°\"'][a-zA-Z0-9²³µ]*(?:/[a-zA-Z]+)?)")

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


def _eval(node) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return -_eval(node.operand) if isinstance(node.op, ast.USub) else _eval(node.operand)
    raise ValueError("only numbers, units and + - * / ( ) can be typed here")


def parse(text: str, display_unit: str, si_per_display: float) -> float:
    """What was typed, in SI. Bare numbers are in the display unit. Raises ValueError with a message for the user."""
    s = text.strip().replace(",", "").replace("×", "*").replace("−", "-").replace("^", "**")
    if not s:
        raise ValueError("type a number")
    table = _BY_DISPLAY.get(display_unit)

    def swap(m: re.Match) -> str:
        value, name = m.group(1), m.group(2)
        if re.fullmatch(r"[eE]\d+", name):   # the exponent of a plain number
            return m.group(0)
        if table is not None:
            for key in (name, name.lower()):
                if key in table:
                    return f"(({value})*{table[key] / si_per_display!r})"
            if name.lower() in {k.lower() for k in table}:
                factor = next(v for k, v in table.items() if k.lower() == name.lower())
                return f"(({value})*{factor / si_per_display!r})"
        if name == display_unit:
            return f"({value})"
        raise ValueError(f"{name!r} is not a unit this field can take" + (f" (it is in {display_unit})" if display_unit else ""))

    s = _NUMBER_UNIT.sub(swap, s)
    try:
        value = _eval(ast.parse(s, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError) as e:
        raise ValueError("that isn't a number") from e
    if not math.isfinite(value):
        raise ValueError("that isn't a finite number")
    return value * si_per_display
