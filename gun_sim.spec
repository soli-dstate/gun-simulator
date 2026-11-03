# PyInstaller build for the gun simulator.
#   pyinstaller gun_sim.spec      ->  dist/GunSimulator.exe
# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_submodules

a = Analysis(
    ["launcher.py"],
    datas=[
        ("configs", "configs"),
        # theme.py looks for its fonts here. The rest of imgui_bundle's assets are demo material.
        (".venv/Lib/site-packages/imgui_bundle/assets/fonts/Font_Awesome_6_Free-Solid-900.otf", "imgui_bundle/assets/fonts"),
        (".venv/Lib/site-packages/imgui_bundle/assets/fonts/DroidSans.ttf", "imgui_bundle/assets/fonts"),
        (".venv/Lib/site-packages/imgui_bundle/assets/fonts/Inconsolata-Medium.ttf", "imgui_bundle/assets/fonts"),
    ],
    hiddenimports=[
        *collect_submodules("gun_sim", filter=lambda name: name != "gun_sim.__main__"),
        "glcontext.wgl",        # moderngl's context backend, loaded by name
        "imgui_bundle.glfw_utils", "glfw",     # for the test robot's --script, which can be pointed at the built exe
    ],
    # matplotlib is only used by the CLI --plot flag.
    excludes=["matplotlib", "tkinter", "PIL", "pytest", "IPython", "pydantic", "cv2", "OpenGL", "pyglet"],
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="GunSimulator",
    console=False,  # a windowed app
    upx=False,
)
