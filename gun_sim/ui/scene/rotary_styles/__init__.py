# The rotary guns' styles, by [appearance] style: each is build(gun, geo), as rotary.py describes.

from . import bk27, gau8, gsh623, m134, m61, rotary, slostin

STYLES = {"rotary": rotary.build, "m134": m134.build, "m61": m61.build, "gau8": gau8.build,
          "gsh623": gsh623.build, "slostin": slostin.build, "bk27": bk27.build}
