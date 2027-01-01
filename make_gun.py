"""Builds a simulated gun from a recipe and saves it.

python make_gun.py               build the gun below
python make_gun.py --list        every option there is
python make_gun.py --list 556    the options for one cartridge
"""
import sys

from gun_sim import designer
from gun_sim.ui.workspace import to_toml


def show_options(only: str | None) -> None:
    options = designer.schema()
    cartridges = [c for c in options["cartridges"] if only in (None, c["id"])]
    if not cartridges:
        sys.exit(f"No cartridge {only!r}. There are: " + ", ".join(c["id"] for c in options["cartridges"]))
    for c in cartridges:
        print(f'\ncartridge "{c["id"]}"   {c["label"]}')
        print("  load:")
        for i, load in enumerate(c["loads"]):
            print(f'    {load["id"]:16}{load["name"]}{"  (default)" if i == 0 else ""}')
        print("  platform:                                     barrel_length (m)")
        for i, p in enumerate(c["platforms"]):
            lo, hi, default = p["barrel"]
            label = options["platforms"][p["id"]]["label"] + ("  (default)" if i == 0 else "")
            print(f'    {p["id"]:16}{label:38}{lo:.3g} to {hi:.3g}, default {default:.3g}')
    print("\nFor any cartridge:")
    print("  device:   " + ", ".join(options["devices"]))
    print('  twist:    "auto", or metres per turn')
    print("  capacity: rounds; leave it out for the usual number")
    print("  name:     anything")


if len(sys.argv) > 1:
    if sys.argv[1] != "--list" or len(sys.argv) > 3:
        sys.exit(__doc__)
    show_options(sys.argv[2] if len(sys.argv) == 3 else None)
    sys.exit()

result = designer.design({
    "cartridge": "556",
    "platform": "ar_auto",
    "barrel_length": 0.3,      # metres
    "name": "My short AR",
})
with open("my_gun.toml", "w", encoding="utf-8") as f:
    f.write(to_toml(result["gun"]))
print("Saved my_gun.toml")
