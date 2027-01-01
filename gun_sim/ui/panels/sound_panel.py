"""What you hear: where from, in what surroundings, through what protection, and how loud each part of it is."""

from __future__ import annotations

import math
import threading

from imgui_bundle import imgui
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import portable_file_dialogs as pfd

from ...sound.settings import GROUNDS, PRESET_LABELS, PRESETS
from .. import fields, theme, units, widgets
from ..audio import engine
from ..widgets import text_dim, tooltip

LEVELS = [("recorded", "Recorded", "Driven into a saturating recorder, the way recordings and films of shots sound: the peak flattens, the body and echoes come up."),
          ("normalized", "Normalised", "The loudest moment at full scale, without saturation. The crack and echoes are as quiet as they really are next to the blast."),
          ("calibrated", "Calibrated", "Full scale stands for a fixed sound level, so guns and distances compare with each other.")]
# What the simulator takes: a drag stops there.
LIMITS = {"distance": (0.0, 2000.0), "listener_height": (0.0, 100.0), "muzzle_height": (0.0, 100.0), "temperature": (-60.0, 60.0),
          "humidity": (0.0, 100.0), "pressure": (30e3, 120e3), "sample_rate": (8000, 192000), "blast_cells": (100, 5000),
          "blast_radius": (0.3, 20.0), "blast_time": (0.002, 0.2), "convection_mach": (0.0, 0.89)}
PAD_REACH = 200.0     # m at the edge of the listener pad


def pad_radius(distance: float, half: float) -> float:
    """Metres to pixels on the pad: the first metres get as much room as the next hundred."""
    return half * math.log1p(distance) / math.log1p(PAD_REACH)


def pad_distance(radius: float, half: float) -> float:
    return math.expm1(radius / half * math.log1p(PAD_REACH))


class SoundPanel:
    def __init__(self, app):
        self.app = app
        s = app.ws.settings
        player = app.player
        player.environment = s.environment
        player.protection = s.protection
        player.stretch = s.stretch
        for part, m in (s.mixer or {}).items():
            player.set_part_level(part, 0.0 if m.get("muted") else m.get("gain", 1.0))
        self._dialog = None
        self._dragging = False
        self._sound_fields = {"sound:listener": [], "sound:atmosphere": [], "sound:model": []}
        for f in fields.ALL:
            if f.section in self._sound_fields:
                self._sound_fields[f.section].append(f)
        self._saving = False

    # ---- playing ----

    def level_options(self) -> dict:
        s = self.app.ws.settings
        return {"level": s.level_mode, "full_scale_db": s.full_scale_db, "volume": s.volume, "drive": s.drive_db}

    def play(self) -> None:
        player = self.app.player
        run = self.app.session.current
        action = (run.main.get("action") or {}) if run else {}
        times = action.get("shot_times")
        s = self.app.ws.settings
        player.environment, player.protection = s.environment, s.protection
        player.play(times=times if times and len(times) > 1 else None, **self.level_options())

    def stop_audio(self) -> None:
        self.app.player.stop()

    def export_wav(self) -> None:
        if self.app.player.shot is None:
            self.app.ws.say("Fire first: there's no sound to save yet.", "warn")
            return
        self._dialog = pfd.save_file("Save the sound", f"{self.app.ws.title.replace('/', '_')}.wav", ["WAV", "*.wav"])

    def _poll_dialog(self) -> None:
        if self._dialog is None or not self._dialog.ready(0):
            return
        path, self._dialog = self._dialog.result(), None
        if not path:
            return
        path = path if path.lower().endswith(".wav") else path + ".wav"
        run = self.app.session.current
        times = ((run.main.get("action") or {}).get("shot_times") if run else None)
        self._saving = True
        ws = self.app.ws

        def work():
            try:
                seconds = self.app.player.save_wav(path, times=times if times and len(times) > 1 else None)
                ws.say(f"Saved {seconds:.1f} s of sound to {path}.", "good")
            except Exception as e:
                ws.say(f"Couldn't save the sound: {e}", "bad")
            finally:
                self._saving = False

        threading.Thread(target=work, daemon=True, name="save wav").start()

    # ---- settings of the sound ----

    def _value(self, key: str):
        s = self.app.session.sound_settings()
        return s[key]

    def _set(self, key: str, value) -> None:
        if key in LIMITS:
            lo, hi = LIMITS[key]
            value = min(max(value, lo), hi)
        if key == "distance" and value < 0.05:
            value = 0.0         # at the gun itself: the shooter's ear
        self.app.ws.settings.sound[key] = value
        self.app.session.sound_changed()

    def _row(self, f, width: float) -> None:
        """A number of the sound settings, in its display units, as the gun's rows show theirs."""
        value = self._value(f.key)
        imgui.align_text_to_frame_padding()
        text_dim(f.short_label)
        if f.help:
            tooltip(f.help)
        imgui.same_line(width * 0.55)
        imgui.set_next_item_width(-1)
        unit = f.unit or ""
        changed, shown = imgui.drag_float(f"##{f.key}", float(value) / f.scale, max(abs(float(value) / f.scale) * 0.005, 0.01), 0.0, 0.0, f"%.5g {unit}".strip())
        if changed:
            self._set(f.key, int(round(shown * f.scale)) if f.integer else shown * f.scale)

    def _listener_pad(self, size: float) -> None:
        """From above: the gun at the middle shooting up the pad, the listener where they stand, looking where they look."""
        s = self.app.session.sound_settings()
        dl = imgui.get_window_draw_list()
        p = imgui.get_cursor_screen_pos()
        imgui.invisible_button("##pad", (size, size))
        cx, cy = p.x + size / 2, p.y + size / 2
        half = size / 2 - 8
        dl.add_rect_filled(p, imgui.ImVec2(p.x + size, p.y + size), theme.u32("plot_bg"), 5.0)
        ring = theme.u32("faint", 0.6)
        for r in (1, 10, 50, 200):
            rr = pad_radius(r, half)
            dl.add_circle(imgui.ImVec2(cx, cy), rr, ring, 48, 1.0)
            dl.add_text(imgui.ImVec2(cx + rr * 0.72 + 2, cy + rr * 0.72 - 7), theme.u32("dim", 0.8), f"{r} m")
        # The line of fire.
        dl.add_line(imgui.ImVec2(cx, cy), imgui.ImVec2(cx, p.y + 4), theme.u32("bad", 0.5), 1.5)
        dl.add_triangle_filled(imgui.ImVec2(cx, cy - 7), imgui.ImVec2(cx - 5, cy + 5), imgui.ImVec2(cx + 5, cy + 5), theme.u32("text"))
        distance = float(s["distance"])
        angle = math.radians(float(s["angle"]))     # 0 downrange, 90 to the right
        shown = pad_radius(distance if distance > 0 else 0.7, half)
        lx, ly = cx + shown * math.sin(angle), cy - shown * math.cos(angle)
        face = math.radians(float(s["facing"]))
        dl.add_line(imgui.ImVec2(lx, ly), imgui.ImVec2(lx + 14 * math.sin(face), ly - 14 * math.cos(face)), theme.u32("accent"), 2.0)
        dl.add_circle_filled(imgui.ImVec2(lx, ly), 5.5, theme.u32("accent"))
        if imgui.is_item_active() and imgui.is_mouse_dragging(0, 0.0):
            m = imgui.get_mouse_pos()
            dx, dy = m.x - cx, cy - m.y
            r = math.hypot(dx, dy)
            self._set("distance", round(pad_distance(min(r, half), half), 2))
            self._set("angle", round(math.degrees(math.atan2(dx, dy)), 1))
        tooltip("Drag the listener. The gun shoots up the pad. Rings at 1, 10, 50 and 200 m.")

    # ---- the panel ----

    def gui(self) -> None:
        self._poll_dialog()
        font = imgui.get_font_size()
        imgui.begin_child("where", (font * 20, 0))
        self._where(font * 20)
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("playback", (font * 20, 0))
        self._playback(font * 20)
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("heard")
        self._stats()
        imgui.end_child()

    def _where(self, width: float) -> None:
        s = self.app.session.sound_settings()
        widgets.heading("Where you stand")
        pad = min(width - 12, imgui.get_font_size() * 12)
        self._listener_pad(pad)
        presets = [(k, PRESET_LABELS[k]) for k in PRESETS]
        current = next((k for k, v in PRESETS.items() if all(math.isclose(float(s[a]), float(b)) for a, b in v.items())), None)
        picked = widgets.combo("##listener", current or "custom", presets + ([] if current else [("custom", "Custom")]), -1)
        if picked != (current or "custom") and picked in PRESETS:
            self.app.ws.settings.sound.update(PRESETS[picked])
            self.app.session.sound_changed()
        ground = widgets.combo("##ground", s["ground"], [(k, f"Ground: {k}") for k in GROUNDS], -1)
        if ground != s["ground"]:
            self._set("ground", ground)
        tooltip("What the sound reflects off between the gun and the listener.")
        level = self.app.ws.settings.level
        for section, title in (("sound:listener", None), ("sound:atmosphere", "Air"), ("sound:model", "Blast model")):
            rows = [f for f in self._sound_fields[section] if f.tier <= level and f.key != "ground"]
            if not rows:
                continue
            if title:
                imgui.separator_text(title)
            else:
                imgui.spacing()
            for f in rows:
                self._row(f, width)
        pressed, action = imgui.checkbox("Sounds of the action", bool(s.get("action_sounds", True)))
        if pressed:
            self._set("action_sounds", action)
        tooltip("Hammer, bolt and the case landing. Slower to work out on a long burst.")

    def _playback(self, width: float) -> None:
        app = self.app
        s = app.ws.settings
        player = app.player
        widgets.heading("How it plays")
        pressed, on = imgui.checkbox("Sound on", s.sound_on)
        if pressed:
            s.sound_on = on
            if not on:
                player.stop()
        tooltip("Work out the sound on each Fire. Takes a few seconds more on a long burst.")
        imgui.same_line(0, 12)
        imgui.begin_disabled(player.shot is None)
        if imgui.button(f"{icons.ICON_FA_PLAY} Play"):
            self.play()
        tooltip("Hear the shot again. The space bar does this from any panel.")
        imgui.same_line(0, 3)
        if imgui.button(icons.ICON_FA_STOP):
            player.stop()
        tooltip("Stop the sound.")
        imgui.same_line(0, 3)
        imgui.begin_disabled(self._saving)
        if imgui.button(icons.ICON_FA_FLOPPY_DISK):
            self.export_wav()
        imgui.end_disabled()
        tooltip("Save the sound as a WAV file.")
        imgui.end_disabled()

        env = widgets.combo("##env", s.environment, [(k, v["label"]) for k, v in engine.ENVIRONMENTS.items()], -1)
        if env != s.environment:
            s.environment = env
            player.set_environment(env)
        tooltip("What's around you. The echoes come from real geometry, so moving the listener changes them.")
        prot = widgets.combo("##prot", s.protection, [(k, v["label"]) for k, v in engine.PROTECTION.items()], -1)
        if prot != s.protection:
            s.protection = prot
            player.set_protection(prot)

        s.level_mode = widgets.segmented("levelmode", LEVELS, s.level_mode)
        if s.level_mode == "recorded":
            imgui.set_next_item_width(-1)
            changed, s.drive_db = imgui.slider_float("##drive", s.drive_db, 0.0, 60.0, "Drive %.0f dB")
            if changed:
                player.mixer.set_drive(round(s.drive_db))
            tooltip("How hard the shot overloads the recorder. Higher brings up the body and the echoes.")
        elif s.level_mode == "calibrated":
            imgui.set_next_item_width(-1)
            _, s.full_scale_db = imgui.slider_float("##fs", s.full_scale_db, 100.0, 190.0, "Full scale %.0f dB")
            tooltip("The sound level the loudest thing your speakers can play stands for.")
        imgui.set_next_item_width(-1)
        changed, s.volume = imgui.slider_float("##volume", s.volume, 0.0, 1.0, "Volume %.2f")
        if changed:
            player.mixer.volume = s.volume
        speed = widgets.segmented("stretch", [(True, "Stretch", "In slow motion the sound slows down too, as far as a quarter speed."),
                                              (False, "Real speed", "In slow motion the sound still plays at its real speed.")], s.stretch)
        if speed != s.stretch:
            s.stretch = speed
            player.stretch = speed
        imgui.same_line()
        text_dim("in slow motion")

        parts = player.parts
        if parts:
            imgui.separator_text("Mixer")
            mixer = s.mixer
            for part in parts:
                m = mixer.setdefault(part, {"gain": 1.0, "muted": False})
                imgui.push_id(part)
                pressed, audible = imgui.checkbox("##on", not m["muted"])
                if pressed:
                    m["muted"] = not audible
                    player.set_part_level(part, 0.0 if m["muted"] else m["gain"])
                imgui.same_line(0, 4)
                imgui.set_next_item_width(-1)
                changed, gain = imgui.slider_float("##gain", m["gain"], 0.0, 2.0, f"{engine.SOUND_PARTS[part]}  {m['gain']:.2f}")
                if changed:
                    m["gain"] = gain
                    if not m["muted"]:
                        player.set_part_level(part, gain)
                imgui.pop_id()
        if player.rendering:
            text_dim("Mixing...")
        if player.error:
            widgets.text_wrapped_color("warn", player.error)

    def _stats(self) -> None:
        session = self.app.session
        sound = session.sound
        widgets.heading("What you'd hear")
        if session.sound_error:
            widgets.text_wrapped_color("bad", session.sound_error)
        if sound is None:
            widgets.text_wrapped_dim("Fire to hear the shot from here.")
            return
        st = sound["stats"]
        system = self.app.system
        where = units.fmt(st["distance"], "length_mm", system, 0) if st["distance"] < 0.1 else (
            f"{st['distance'] / 0.3048:.1f} ft" if system == units.IMPERIAL else f"{st['distance']:.2f} m")
        rows = [("Peak at the listener", f"{st['peak_db']:.1f} dB ({st['peak_pressure']:.0f} Pa)"),
                ("Left / right ear", f"{st['peak_left_db']:.1f} / {st['peak_right_db']:.1f} dB"),
                ("Listener distance", f"{where} at {st['angle']:.0f}°"),
                ("Blast at 1 m (omnidirectional)", f"{st['blast_1m_db']:.1f} dB"),
                ("Muzzle exit pressure", units.fmt(st["muzzle_exit_pressure"], "pressure", system, 1)),
                ("Gas ejected after the projectile", f"{st['ejected_gas'] * 1e3:.2f} g, {st['ejected_energy'] / 1e3:.1f} kJ"),
                ("Recoil impulse (incl. gas jet)", units.fmt(st["recoil_impulse"], "impulse", system))]
        crack = st.get("crack")
        if crack:
            rows.append(("Supersonic crack", f"Mach {crack['mach']:.2f} at emission, {crack['miss_distance']:.1f} m miss distance, {crack['duration'] * 1e6:.0f} µs N-wave"))
        else:
            rows.append(("Supersonic crack", "not heard here (outside the Mach cone)" if st["muzzle_mach"] > 1 else "none (subsonic)"))
        widgets.key_values(rows, "soundstats", 0.42)
        events = sound.get("events") or []
        if events:
            imgui.separator_text("What arrives when")
            if imgui.begin_table("arrivals", 3, imgui.TableFlags_.row_bg | imgui.TableFlags_.sizing_stretch_prop):
                imgui.table_setup_column("Sound")
                imgui.table_setup_column("At")
                imgui.table_setup_column("Peak")
                imgui.table_headers_row()
                for e in events[:40]:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.text_unformatted(str(e.get("name", "")))
                    imgui.table_next_column()
                    imgui.text_unformatted(f"{e.get('time', 0) * 1e3:.1f} ms")
                    imgui.table_next_column()
                    imgui.text_unformatted(f"{e.get('peak_db', 0):.1f} dB")
                imgui.end_table()
        imgui.spacing()
        widgets.text_wrapped_dim("Peaks are unweighted (dBZ). Above about 140 dB peak, unprotected exposure risks permanent hearing damage.")


__all__ = ["SoundPanel"]
