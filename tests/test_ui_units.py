"""What can be typed into a field, and how numbers read back."""

import pytest

from gun_sim.ui import readouts, units


@pytest.mark.parametrize("text, unit, per, want", [
    ("560", "mm", 1e-3, 0.56),                  # a bare number is in the display unit
    ("20 in", "mm", 1e-3, 0.508),
    ('20"', "mm", 1e-3, 0.508),
    ("56 cm", "mm", 1e-3, 0.56),
    ("0.56 m", "mm", 1e-3, 0.56),
    ("150 gr", "g", 1e-3, 150 * 64.79891e-6),
    ("9.7 g", "g", 1e-3, 9.7e-3),
    ("62 ksi", "MPa", 1e6, 62 * 6894757.0),
    ("2800 ft/s", "m/s", 1.0, 2800 * 0.3048),
    ("560 + 20", "mm", 1e-3, 0.58),             # arithmetic
    ("2 * 3.5 mm", "mm", 1e-3, 0.007),
    ("(1/2) in", "mm", 1e-3, 0.0127),
    ("1/2 in", "mm", 1e-3, 0.0127),             # half an inch, not 1 / (2 in)
    ('3/8"', "mm", 1e-3, 0.009525),
    ("10 mm / 2", "mm", 1e-3, 0.005),
    ("1,200", "mm", 1e-3, 1.2),
    ("1e3", "mm", 1e-3, 1.0),                   # an exponent isn't a unit
])
def test_typed_values(text, unit, per, want):
    assert units.parse(text, unit, per) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("text, unit, per", [
    ("", "mm", 1e-3),
    ("not a number", "mm", 1e-3),
    ("5 kg", "mm", 1e-3),                       # the wrong kind of unit
    ("1/0", "mm", 1e-3),
    ("10 **", "mm", 1e-3),
    ("1 1/2 in", "mm", 1e-3),                   # refused rather than guessed at
    ("__import__('os')", "mm", 1e-3),           # only arithmetic is evaluated
])
def test_what_is_refused(text, unit, per):
    with pytest.raises(ValueError):
        units.parse(text, unit, per)


def test_metric_and_imperial_read_back():
    assert units.fmt(830.0, "velocity", units.METRIC).startswith("830")
    assert "ft/s" in units.fmt(830.0, "velocity", units.IMPERIAL)
    assert units.num(0.3048, "velocity", units.IMPERIAL) == pytest.approx(1.0)
    assert units.field_unit("mm", 1e-3, units.METRIC) == ("mm", 1e-3)
    label, per = units.field_unit("mm", 1e-3, units.IMPERIAL)
    assert label == "in" and per == pytest.approx(0.0254)


def test_delta_text_says_nothing_about_no_change():
    assert readouts.delta_text(100.0, 100.0) == ("", 0.0)
    assert readouts.delta_text(None, 100.0) == ("", 0.0)
    assert readouts.delta_text(100.0, 0.0) == ("", 0.0)
    assert readouts.delta_text(float("nan"), 100.0) == ("", 0.0)
    text, frac = readouts.delta_text(103.2, 100.0)
    assert text == "+3.2 %" and frac == pytest.approx(0.032)
