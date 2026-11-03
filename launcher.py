"""Entry script for the PyInstaller build (see gun_sim.spec)."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the simulation's worker processes start from this exe too, and stop here

    from gun_sim.ui.main import main

    main()
