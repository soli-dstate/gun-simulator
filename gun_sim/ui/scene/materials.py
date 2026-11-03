"""What the parts of a gun and its rounds are drawn in. All colours are linear; the renderer tone-maps them."""

from __future__ import annotations


class Material:
    __slots__ = ("color", "metallic", "roughness", "section", "emissive")

    def __init__(self, color, metallic, roughness, section, emissive=(0.0, 0.0, 0.0)):
        self.color = tuple(color)
        self.metallic = metallic
        self.roughness = roughness
        self.section = tuple(section)   # flat colour of the cut face
        self.emissive = tuple(emissive)


def srgb_to_linear(rgb):
    return [c ** 2.2 for c in rgb]


def m(color, metallic, roughness, section) -> Material:
    """A material from sRGB colours, as the tables below are written."""
    return Material(srgb_to_linear(color), metallic, roughness, srgb_to_linear(section))


def flat(rgb, metallic=0.0, roughness=0.7) -> Material:
    return Material(srgb_to_linear(rgb), metallic, roughness, srgb_to_linear([c * 0.85 for c in rgb]))


# Core under a projectile's jacket (or a solid projectile's metal), indexed like the config's core_material.
CORE_MATERIALS = [
    m([0.62, 0.63, 0.67], 0.9, 0.5, [0.5, 0.51, 0.55]),      # lead
    m([0.33, 0.35, 0.4], 1, 0.34, [0.22, 0.24, 0.28]),       # steel
    m([0.9, 0.52, 0.38], 1, 0.3, [0.7, 0.36, 0.24]),         # copper
    m([0.42, 0.43, 0.45], 1, 0.42, [0.55, 0.56, 0.58]),      # tungsten
    m([0.2, 0.21, 0.25], 1, 0.28, [0.36, 0.37, 0.42]),       # hardened steel
    m([0.3, 0.3, 0.32], 0.8, 0.55, [0.44, 0.5, 0.49]),       # tungsten carbide
    m([0.55, 0.55, 0.58], 1, 0.38, [0.62, 0.62, 0.66]),      # titanium
    m([0.26, 0.27, 0.25], 0.9, 0.5, [0.34, 0.36, 0.3]),      # depleted uranium
    m([0.78, 0.79, 0.81], 1, 0.3, [0.7, 0.71, 0.74]),        # aluminium
    m([0.86, 0.66, 0.34], 1, 0.3, [0.62, 0.45, 0.2]),        # brass
    m([0.72, 0.5, 0.4], 0.5, 0.8, [0.6, 0.42, 0.34]),        # sintered copper
]
CORE_INDEX = ["lead", "steel", "copper", "tungsten", "hardened_steel", "tungsten_carbide", "titanium", "depleted_uranium",
              "aluminium", "brass", "sintered_copper"]

# Fills, in the colours of the usual cutaway drawings: explosives purple to buff, incendiaries red.
FILL_MATERIALS = {
    "tnt": flat([0.82, 0.7, 0.38]), "comp_b": flat([0.66, 0.55, 0.66]), "comp_a4": flat([0.55, 0.52, 0.72]),
    "petn": flat([0.52, 0.5, 0.74]), "octol": flat([0.6, 0.45, 0.7]), "lx14": flat([0.5, 0.55, 0.75]), "pe4": flat([0.9, 0.88, 0.8]),
    "a_ix_1": flat([0.75, 0.72, 0.65]), "a_ix_2": flat([0.58, 0.58, 0.64], 0.3, 0.6), "tetryl": flat([0.85, 0.8, 0.4]),
    "amatol": flat([0.8, 0.75, 0.6]), "explosive_d": flat([0.9, 0.65, 0.3]),
    "im11": flat([0.82, 0.33, 0.33]), "zirconium": flat([0.8, 0.83, 0.81], 0.3, 0.8), "magnesium": flat([0.75, 0.75, 0.78], 0.6, 0.5),
    "thermite": flat([0.55, 0.28, 0.18]), "white_phosphorus": flat([0.92, 0.9, 0.7], 0, 0.4), "flash": flat([0.85, 0.85, 0.85]),
    "polymer": flat([0.85, 0.12, 0.1], 0, 0.35), "inert": flat([0.6, 0.58, 0.55]),
    "fuze": m([0.74, 0.75, 0.78], 1, 0.42, [0.62, 0.63, 0.66]),
    "cap": m([0.38, 0.39, 0.43], 1, 0.45, [0.48, 0.49, 0.53]),
    "windshield": m([0.32, 0.36, 0.22], 0.3, 0.6, [0.55, 0.56, 0.58]),
}
TRACER_COMPOSITION = {"red": [0.6, 0.36, 0.32], "green": [0.42, 0.55, 0.36], "white": [0.68, 0.66, 0.6],
                      "orange": [0.66, 0.48, 0.3], "dim": [0.42, 0.36, 0.34]}
TRACER_GLOW = {"red": [1.0, 0.24, 0.12], "green": [0.4, 1.0, 0.32], "white": [1.0, 0.95, 0.85],
               "orange": [1.0, 0.55, 0.15], "dim": [0.7, 0.18, 0.1]}
TRACER_BRIGHTNESS = {"dim": 0.12, "white": 1.3}
LINER_MATERIALS = {"copper": CORE_MATERIALS[2], "aluminium": CORE_MATERIALS[8], "steel": CORE_MATERIALS[1],
                   "molybdenum": m([0.6, 0.6, 0.63], 1, 0.3, [0.66, 0.66, 0.7]),
                   "tantalum": m([0.5, 0.52, 0.6], 1, 0.32, [0.56, 0.58, 0.66])}

# Jackets (and a shell's painted body) by projectiles.JACKETS name; gilding metal is the viewer's own projectile colour.
JACKET_MATERIALS = {
    "copper": CORE_MATERIALS[2],
    "clad_steel": m([0.74, 0.5, 0.36], 1, 0.38, [0.42, 0.42, 0.45]),
    "steel": m([0.33, 0.36, 0.22], 0.25, 0.6, [0.45, 0.46, 0.5]),
    "brass": CORE_MATERIALS[9],
    "aluminium": CORE_MATERIALS[8],
    "polymer": flat([0.3, 0.22, 0.5], 0, 0.4),
}

# Materials of a round's parts that aren't brass, copper or a core.
ROUND_MATERIALS = {
    "steelCase": m([0.32, 0.33, 0.3], 0.8, 0.5, [0.45, 0.46, 0.44]),
    "felt": m([0.62, 0.52, 0.36], 0, 0.85, [0.5, 0.4, 0.26]),
    "sabot": m([0.72, 0.73, 0.75], 1, 0.35, [0.6, 0.61, 0.63]),
    "fins": m([0.3, 0.31, 0.33], 1, 0.4, [0.4, 0.4, 0.42]),
}

_part_cache: dict = {}
_glow_cache: dict = {}


def part_material(name: str) -> Material:
    """What a projectile's part (a metal, a fill, tracer:<colour>, liner:<metal>, ...) is drawn in."""
    if name in CORE_INDEX:
        return CORE_MATERIALS[CORE_INDEX.index(name)]
    if name.startswith("tracer:"):
        if name not in _part_cache:
            _part_cache[name] = flat(TRACER_COMPOSITION.get(name[7:], TRACER_COMPOSITION["red"]), 0, 0.9)
        return _part_cache[name]
    if name.startswith("liner:"):
        return LINER_MATERIALS.get(name[6:], LINER_MATERIALS["copper"])
    return FILL_MATERIALS.get(name, FILL_MATERIALS["inert"])


def tracer_glow(colour: str) -> Material:
    """A tracer's flame: it lights itself (emissive), in its composition's colour."""
    if colour not in _glow_cache:
        rgb = srgb_to_linear(TRACER_GLOW.get(colour, TRACER_GLOW["red"]))
        k = 6 * TRACER_BRIGHTNESS.get(colour, 1)
        _glow_cache[colour] = Material([0, 0, 0], 0, 1, rgb, [c * k for c in rgb])
    return _glow_cache[colour]


def jacket_material(name, fallback) -> Material:
    """The jacket's material, or `fallback` (the gilding-metal colour) for gilding metal."""
    return JACKET_MATERIALS.get(name, fallback)


def projectile_material(round_, fallback) -> Material:
    """The projectile's outside: its jacket (gilding metal = fallback), or a solid projectile's own metal."""
    if round_.jacketMaterial:
        return jacket_material(round_.jacketMaterial, fallback)
    return CORE_MATERIALS[round_.solidMetal] if round_.solidMetal is not None else fallback


_POLYMER_SABOT = flat([0.13, 0.13, 0.14], 0, 0.5)


def sabot_material(name, fallback) -> Material:
    """A sabot's material by name: aluminium (the default look), steel or polymer."""
    return _POLYMER_SABOT if name == "polymer" else CORE_MATERIALS[1] if name == "steel" else fallback
