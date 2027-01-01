"""The whole app, driven by real mouse and keyboard events sent through ImGui's own event queue.

Run by test_ui_app.py as the app's --script, with an empty --data folder. It hides the window and takes it out of focus, so
the only mouse ImGui sees is this one, and a run doesn't get in the way of whatever else is on the desktop. It can be
pointed at the built exe in the same way. Results go to robot.log in DRIVE_OUT, with pictures of each stage beside it.
"""
import math
import os
import time
import traceback
from pathlib import Path

from imgui_bundle import hello_imgui, imgui

OUT = Path(os.environ["DRIVE_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
state = {"gen": None, "t0": time.monotonic(), "wait": None, "pass": 0, "fail": 0, "at": 0.0}
rows_at = {}
pad_at = {}


def log(*a):
    text = " ".join(map(str, (f"[{time.monotonic() - state['t0']:7.2f}]", *a)))
    print(text, flush=True)
    with open(OUT / "robot.log", "a", encoding="utf8") as f:    # a built exe has no console
        f.write(text + "\n")


def check(name, ok, detail=""):
    state["pass" if ok else "fail"] += 1
    log("PASS" if ok else "FAIL", name, detail)
    if not ok:
        import glfw
        io = imgui.get_io()
        w = state.get("window")
        log("   mouse", (io.mouse_pos.x, io.mouse_pos.y), "robot", state.get("mouse"), "focused", glfw.get_window_attrib(w, glfw.FOCUSED) if w else None,
            "visible", glfw.get_window_attrib(w, glfw.VISIBLE) if w else None, "real cursor", glfw.get_cursor_pos(w) if w else None)


def wait(frames=2):
    for _ in range(frames):
        yield None


def until(cond, seconds=60):
    t = time.monotonic()
    while not cond():
        if time.monotonic() - t > seconds:
            log("TIMED OUT waiting")
            return
        yield None


def pause(seconds):
    t = time.monotonic()
    while time.monotonic() - t < seconds:
        yield None


def move(x, y, frames=2):
    state["mouse"] = (float(x), float(y))
    yield from wait(frames + 1)


def button(pressed, b=0):
    imgui.get_io().add_mouse_button_event(b, pressed)
    yield from wait(2)


def click(x, y, b=0):
    yield from move(x, y, 3)
    yield from button(True, b)
    yield from button(False, b)
    yield from wait(2)


def drag(x0, y0, x1, y1, steps=8, b=0):
    yield from move(x0, y0, 3)
    yield from button(True, b)
    for k in range(1, steps + 1):
        yield from move(x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, 1)
    yield from wait(2)
    yield from button(False, b)
    yield from wait(2)


def key(k, ctrl=False, shift=False):
    io = imgui.get_io()
    command = imgui.Key.mod_super if io.config_mac_osx_behaviors else imgui.Key.mod_ctrl     # ImGui swaps them on a Mac
    if ctrl:
        io.add_key_event(command, True)
    if shift:
        io.add_key_event(imgui.Key.mod_shift, True)
    io.add_key_event(k, True)
    yield from wait(2)
    io.add_key_event(k, False)
    if ctrl:
        io.add_key_event(command, False)
    if shift:
        io.add_key_event(imgui.Key.mod_shift, False)
    yield from wait(2)


def type_text(text):
    io = imgui.get_io()
    for ch in text:
        io.add_input_character(ord(ch))
        yield from wait(1)
    yield from wait(1)


def shot(app, name):
    app.capture(str(OUT / f"{name}.png"))
    log("capture", name)
    yield from wait(3)


def steps(app):
    from gun_sim.ui import fields
    s = app.session
    ws = app.ws
    panel = app.range_panel
    r = panel.range
    ws.settings.volume = 0.0    # every sound is still made and played, just not out of the speakers

    orig_row = app.rows.row

    def row(f, label_w, **kw):
        pos = imgui.get_cursor_screen_pos()
        rows_at[f.path] = (pos.x + label_w + 40, pos.y + imgui.get_frame_height() / 2, app.frame)
        orig_row(f, label_w, **kw)
    app.rows.row = row

    orig_pad = app.sound_panel._listener_pad

    def pad(size):
        p = imgui.get_cursor_screen_pos()
        pad_at["p"] = (p.x, p.y, size)
        orig_pad(size)
    app.sound_panel._listener_pad = pad

    yield from until(lambda: s.fresh and not s.busy)
    yield from wait(10)
    f = fields.BY_PATH["barrel.travel"]
    x, y, _ = rows_at[f.path]
    start = ws.value(f)
    log("travel starts", start, "at", (x, y), "pins", ws.settings.pins[:4])

    # ---- typing ----
    yield from click(x, y)
    check("a click on a value starts typing", app.rows.editing == f.path, app.rows.editing)
    yield from key(imgui.Key.a, ctrl=True)
    yield from type_text("20 in")
    yield from shot(app, "01_typing_preview")
    yield from key(imgui.Key.enter)
    check("typing with a unit", abs(ws.value(f) - 0.508) < 1e-6 and app.rows.editing is None, f"{ws.value(f)} editing {app.rows.editing}")
    check("the row counts as changed", ws.is_changed(f))

    yield from click(x, y)
    yield from key(imgui.Key.a, ctrl=True)
    yield from type_text("not a number")
    yield from key(imgui.Key.enter)
    check("nonsense is refused and stays open", app.rows.editing == f.path and bool(app.rows.error), app.rows.error)
    yield from shot(app, "02_typing_error")
    yield from key(imgui.Key.escape)
    check("escape leaves the value alone", app.rows.editing is None and abs(ws.value(f) - 0.508) < 1e-6, ws.value(f))

    yield from click(x, y)
    yield from key(imgui.Key.a, ctrl=True)
    yield from type_text("0.6")
    yield from key(imgui.Key.tab)
    yield from wait(4)
    check("tab commits, in the displayed unit (mm)", abs(ws.value(f) - 0.0006) < 1e-9, f"{ws.value(f)} editing {app.rows.editing}")
    next_path = app.rows.editing
    check("tab moves on to the next row", next_path not in (None, f.path), next_path)
    g = fields.BY_PATH.get(next_path) if next_path else None
    g_before = ws.value(g) if g else None
    revision = ws.revision
    yield from shot(app, "01b_tabbed")
    yield from key(imgui.Key.tab, shift=True)
    yield from wait(4)
    check("shift+tab comes back", app.rows.editing == f.path, app.rows.editing)
    check("tabbing through a row without typing leaves it alone", g is None or ws.value(g) == g_before, f"{g_before} to {ws.value(g) if g else None}")
    check("tabbing through a row adds no undo step", ws.revision == revision, f"{revision} to {ws.revision}")
    yield from key(imgui.Key.escape)
    yield from wait(3)
    check("escape after tabbing closes the box", app.rows.editing is None, app.rows.editing)
    # Undo the value tab put in, so the checks below start from 20 in.
    yield from move(800, 400)
    yield from key(imgui.Key.z, ctrl=True)
    yield from key(imgui.Key.y, ctrl=True)

    # A field on screen twice: pinned in Results, and in the Gun panel.
    pin_path = "barrel.travel"
    if pin_path not in ws.settings.pins:
        ws.settings.pins.append(pin_path)
    yield from wait(4)

    # ---- undo ----
    yield from move(800, 400)
    yield from key(imgui.Key.z, ctrl=True)
    check("ctrl+z undoes a typed value", abs(ws.value(f) - 0.508) < 1e-6, ws.value(f))
    yield from key(imgui.Key.z, ctrl=True)
    check("ctrl+z again gets back to the start", abs(ws.value(f) - start) < 1e-9, ws.value(f))
    yield from key(imgui.Key.y, ctrl=True)
    check("ctrl+y redoes", abs(ws.value(f) - 0.508) < 1e-6, ws.value(f))
    yield from key(imgui.Key.z, ctrl=True)

    # ---- dragging ----
    x, y, _ = rows_at[f.path]
    before = ws.value(f)
    yield from drag(x, y, x + 80, y)
    after = ws.value(f)
    check("dragging a value changes it", after > before, f"{before} to {after}")
    check("a drag doesn't start typing", app.rows.editing is None)
    yield from move(800, 400)
    yield from key(imgui.Key.z, ctrl=True)
    check("one undo takes back the whole drag", abs(ws.value(f) - before) < 1e-9, ws.value(f))

    # ---- the row's menu ----
    x, y, _ = rows_at[f.path]
    had = f.path in ws.settings.pins
    yield from click(x, y, 1)
    yield from wait(4)
    yield from shot(app, "03_row_menu")
    yield from move(x + 20, y + state.get("pin_dy", 58), 3)
    yield from shot(app, "04_row_menu_hover")
    yield from button(True)
    yield from button(False)
    yield from wait(3)
    check("the row's menu pins or unpins", (f.path in ws.settings.pins) != had, ws.settings.pins[:6])
    yield from shot(app, "05_after_pin")
    label_x = x - 100
    yield from click(label_x, y, 1)
    yield from wait(4)
    yield from shot(app, "05b_label_menu")
    check("a right click on the label opens the menu too", imgui.is_popup_open("", imgui.PopupFlags_.any_popup_id), "")
    yield from key(imgui.Key.escape)
    yield from wait(3)

    # ---- one box, for a field shown twice ----
    if f.path not in ws.settings.pins:
        ws.settings.pins.append(f.path)
        yield from wait(4)
    yield from click(*rows_at[f.path][:2])
    yield from wait(3)
    yield from shot(app, "05c_one_box")
    yield from key(imgui.Key.escape)
    yield from wait(3)

    # ---- the palette ----
    yield from move(800, 400)
    yield from key(imgui.Key.k, ctrl=True)
    check("ctrl+k opens the palette", app.palette.visible)
    yield from wait(3)
    yield from type_text("charge")
    yield from wait(3)
    yield from shot(app, "06_palette_typed")
    yield from key(imgui.Key.enter)
    yield from wait(3)
    yield from shot(app, "07_palette_entered")
    log("palette visible", app.palette.visible, "field", app.palette.editing_field.label if app.palette.editing_field else None)
    yield from key(imgui.Key.escape)
    yield from wait(3)
    if app.palette.visible:
        yield from key(imgui.Key.escape)
    check("escape closes the palette", not app.palette.visible)

    # ---- fire with the keyboard, and the range with the mouse ----
    app.focus_panel("Range")
    yield from wait(6)
    yield from move(800, 300)
    yield from key(imgui.Key.f5)
    yield from until(lambda: r.shot is not None or s.fired_error, 40)
    check("f5 fires", r.shot is not None, s.fired_error)
    check("the shot has its muzzle flash and smoke", r.shot is not None and r.shot.plume is not None, [m[2] for m in ws.messages if "flash" in m[2]])
    yield from pause(1.0)
    check("sound is synced with no error", app.player.error is None, app.player.error)
    log("sync", app.player.sync is not None, "playing", app.player.playing, "error", app.player.error)
    yaw = r.view.yaw
    yield from drag(850, 300, 910, 340)
    check("dragging the view turns it", r.view.yaw != yaw, f"{yaw} to {r.view.yaw}")
    zoom = r.view.zoom
    yield from move(850, 300)
    imgui.get_io().add_mouse_wheel_event(0.0, 2.0)
    yield from wait(4)
    check("the wheel zooms", r.view.zoom != zoom, f"{zoom} to {r.view.zoom}")
    yield from shot(app, "08_range_turned")
    yield from click(850, 300)
    yield from button(True)
    yield from button(False)
    yield from wait(6)
    log("after double click yaw", r.view.yaw, "zoom", r.view.zoom)

    ws.settings.real_time = True
    panel._apply_slow()
    yield from until(lambda: r.shot is None, 60)
    ws.settings.real_time = False
    panel._apply_slow()
    yield from until(lambda: not panel._moving, 30)
    yield from wait(4)
    yield from shot(app, "09_range_after")
    # The timeline.
    t_before = r.T
    yield from drag(1100, 627, 800, 627)
    yield from wait(6)
    check("dragging the timeline moves the shot", r.T != t_before and r.shot is not None, f"T {t_before} to {r.T}, sim {r.tSim}")
    yield from shot(app, "10_timeline")
    # Replay.
    yield from click(457, 100)
    # The seek left the chamber empty, so the replay cycles the bolt first.
    yield from until(lambda: r.shot is not None and panel._moving and not r.frozen and panel._pending is None, 8)
    check("replay plays it again", r.shot is not None and panel._moving and not r.frozen, f"T {r.T} frozen {r.frozen}")
    ws.settings.real_time = True
    panel._apply_slow()
    yield from until(lambda: r.shot is None, 60)
    ws.settings.real_time = False
    panel._apply_slow()
    r.set_cutaway(True)
    panel.view.dirty = True
    yield from wait(4)
    yield from shot(app, "11_cutaway")
    r.set_cutaway(False)
    panel.view.dirty = True

    # ---- Analysis tabs ----
    app.focus_panel("Analysis")
    yield from wait(6)
    for name, tx in (("bore", 76), ("recoil", 123), ("blast", 170)):
        yield from click(tx, 687)
        yield from wait(6)
        yield from shot(app, f"12_analysis_{name}")
    yield from click(31, 687)
    yield from wait(4)

    # ---- the sound panel, with the pad ----
    app.focus_panel("Sound")
    yield from wait(6)
    log("pad", pad_at, "listener before", s.sound_settings()["distance"], s.sound_settings()["angle"])
    if pad_at:
        px, py, size = pad_at["p"]
        before = (s.sound_settings()["distance"], s.sound_settings()["angle"])
        yield from drag(px + size * 0.5, py + size * 0.25, px + size * 0.8, py + size * 0.3)
        yield from wait(3)
        after = (s.sound_settings()["distance"], s.sound_settings()["angle"])
        check("dragging the listener moves them", before != after, f"{before} to {after}")
        yield from shot(app, "13_sound_pad")
    yield from until(lambda: not s.jobs.busy("sound"), 40)
    yield from wait(4)
    app.sound_panel.play()
    yield from wait(10)
    check("the sound plays with no error", app.player.error is None, f"playing {app.player.playing} error {app.player.error}")
    yield from pause(0.5)

    # ---- the space bar ----
    plays = []
    play = app.sound_panel.play
    app.sound_panel.play = lambda: (plays.append(app.frame), play())
    yield from move(800, 400)
    yield from key(imgui.Key.space)
    yield from wait(4)
    check("the space bar plays the sound again", len(plays) == 1, plays)
    plays.clear()
    x, y, _ = rows_at[f.path]
    yield from click(x, y)
    yield from wait(2)
    yield from key(imgui.Key.space)
    yield from wait(4)
    check("a space in a value box stays in the box", app.rows.editing == f.path and not plays, f"{app.rows.editing} {plays}")
    yield from key(imgui.Key.escape)
    yield from wait(2)
    del app.sound_panel.play

    wav = OUT / "shot.wav"
    try:
        app.player.save_wav(str(wav))
        check("a WAV file is written", wav.exists() and wav.stat().st_size > 1000, wav.stat().st_size if wav.exists() else None)
    except Exception as e:
        check("a WAV file is written", False, repr(e))

    # ---- the assistants ----
    app.load_preset("example_belt_fed")
    yield from until(lambda: s.fresh and not s.busy, 30)
    yield from wait(4)
    before = ws.gun["action"].get("gas_port_diameter")
    s.tune_action()
    yield from until(lambda: not s.jobs.busy("assist"), 90)
    yield from wait(3)
    log("tune action:", ws.messages[-1] if ws.messages else None)
    yield from until(lambda: s.fresh, 30)
    check("the action tuner reports", bool(ws.messages))
    speed = s.estimate["muzzle_velocity"] if s.estimate else None
    log("estimate", speed, "keys", list(s.estimate)[:6] if s.estimate else None)
    s.tune_burn_rate(830.0)
    yield from until(lambda: not s.jobs.busy("assist"), 90)
    yield from until(lambda: s.fresh, 30)
    yield from wait(3)
    log("tune burn:", ws.messages[-1] if ws.messages else None)
    yield from shot(app, "14_after_assist")

    # ---- a gun with a muzzle device ----
    device = next((k for k, g in ws.presets.items() if (g.get("muzzle_device") or {}).get("type") not in (None, "none")), None)
    log("device preset", device)
    if device:
        app.load_preset(device)
        yield from until(lambda: s.fresh and not s.busy, 30)
        s.fire()
        yield from until(lambda: s.current is not None and not s.busy, 60)
        app.focus_panel("Analysis")
        yield from wait(10)
        yield from shot(app, "15_device_tabs")
        yield from click(178, 687)
        yield from wait(6)
        yield from shot(app, "16_device")
        yield from click(31, 687)

    # ---- the layouts ----
    for name in ("Range", "Analysis", "Compare", "Design"):
        app.switch_layout(name)
        yield from wait(10)
        yield from shot(app, f"17_layout_{name}")

    # ---- leave something for the next run to restore ----
    app.load_preset("colt_anaconda")
    yield from until(lambda: s.fresh and not s.busy, 30)
    f = fields.BY_PATH["propellant.charge_mass"]
    ws.set(f, ws.value(f) * 1.1)
    ws.commit("more powder")
    ws.settings.theme = "dark"
    log("left for the restart:", ws.origin_label, ws.value(f))
    (OUT / "restart.txt").write_text(f"{ws.origin_label}\n{ws.value(f)}\n", encoding="utf8")
    yield from pause(0.5)
    trouble = [m[2] for m in ws.messages if m[1] == "bad"]
    check("nothing was reported as having gone wrong", not trouble, trouble)
    log(f"RESULT {state['pass']} passed, {state['fail']} failed")


def restart(app):
    """A second start on the same data folder: is the last session's gun back?"""
    from gun_sim.ui import fields
    yield from wait(30)
    f = fields.BY_PATH["propellant.charge_mass"]
    want = (OUT / "restart.txt").read_text(encoding="utf8").splitlines()
    check("the last gun comes back", app.ws.origin_label == want[0], f"{app.ws.origin_label} wanted {want[0]}")
    check("with its changes", abs(app.ws.value(f) - float(want[1])) < 1e-12 and app.ws.is_changed(f), app.ws.value(f))
    log(f"RESULT {state['pass']} passed, {state['fail']} failed")


def step(app, frame):
    try:
        if state["gen"] is None:
            if os.environ.get("ROBOT") == "restart":
                state["gen"] = restart(app)
                next(state["gen"])
                return
            state["gen"] = steps(app)
            import glfw
            from imgui_bundle import glfw_utils
            w = glfw_utils.glfw_window_hello_imgui()
            glfw.hide_window(w)
            state["window"] = w
            log("focused", glfw.get_window_attrib(w, glfw.FOCUSED), "pos", glfw.get_window_pos(w), "size", glfw.get_window_size(w))

            def hold_mouse():
                if state.get("mouse"):
                    imgui.get_io().add_mouse_pos_event(*state["mouse"])
            hello_imgui.get_runner_params().callbacks.pre_new_frame = hold_mouse
        if os.environ.get("ROBOT") == "restart":
            next(state["gen"])
            return
        # hello_imgui shows its window itself a few frames in.
        import glfw
        if glfw.get_window_attrib(state["window"], glfw.VISIBLE):
            glfw.hide_window(state["window"])
        # A hidden window can stay its thread's active one, and then GLFW keeps adding the real cursor.
        if os.name == "nt" and glfw.get_window_attrib(state["window"], glfw.FOCUSED):
            import ctypes
            ctypes.windll.user32.SetActiveWindow(None)
            ctypes.windll.user32.SetFocus(None)
        next(state["gen"])
    except StopIteration:
        hello_imgui.get_runner_params().app_shall_exit = True
    except Exception:
        log("ROBOT STOPPED", traceback.format_exc())
        hello_imgui.get_runner_params().app_shall_exit = True
