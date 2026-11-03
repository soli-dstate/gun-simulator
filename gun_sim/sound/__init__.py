"""Physically based gunshot sound, synthesised from the fluid simulation.

The settings import freely. The synthesis loads on first use, since it pulls in the compiled solvers.
"""

from .settings import GROUNDS, PRESET_LABELS, PRESETS, SoundSettings

__all__ = ["GROUNDS", "PRESETS", "PRESET_LABELS", "Sound", "SoundSettings", "synthesize", "write_wav"]


def __getattr__(name):
    if name in ("Sound", "synthesize"):
        from . import synth
        return getattr(synth, name)
    if name == "write_wav":
        from .wav import write_wav
        return write_wav
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
