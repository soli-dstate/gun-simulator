"""Customisable gun simulator with fluid-dynamics interior ballistics."""

import os as _os

# Must be set before NumPy loads: its BLAS otherwise commits about 40 MB for each CPU thread, in every worker too.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


from .config import Barrel, Case, Gun, Ignition, Projectile, Propellant, SolverSettings
from .results import ShotResult

__all__ = ["Barrel", "Case", "Gun", "Ignition", "Projectile", "Propellant", "ShotResult", "SolverSettings"]
