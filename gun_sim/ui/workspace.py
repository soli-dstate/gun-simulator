"""The gun being worked on, and everything that remembers things about it. Nothing here draws.

A gun has an origin, the preset or recipe it started from. Changing a field makes an override: the difference from the
origin. Overrides are what "changed" means everywhere, and they survive a change of recipe, so a load can be tried in a
different barrel without redoing the tweaks that were made to it.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields as dataclass_fields
from pathlib import Path

from .. import designer, doctor
from ..config import Gun
from . import api, fields

UNDO_LIMIT = 200
RECENT_LIMIT = 12


def data_dir() -> Path:
    base = os.environ.get("GUN_SIM_DATA") or os.environ.get("APPDATA") or str(Path.home() / ".config")
    path = Path(base) / "GunSimulator"
    path.mkdir(parents=True, exist_ok=True)
    return path


def same(a, b) -> bool:
    """Equal, the way a person means it: a float that went through a text box and came back is the same float."""
    if a is b or a == b:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15)
    return False


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---- TOML, as the config files have it ----

def _toml_value(v) -> str:
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int) and abs(v) < 1_000_000:
        return str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if float(v).is_integer() and abs(v) < 1_000_000:
        return f"{float(v):.1f}"
    # The tidy form when it says the same number, or every digit: a saved gun has to come back the same.
    text = re.sub(r"\.?0+e", "e", f"{float(v):.6e}")
    return text if float(text) == float(v) else repr(float(v))


def to_toml(gun: dict) -> str:
    out = [f"name = {json.dumps(gun.get('name', 'Gun'), ensure_ascii=False)}"]
    for section, values in gun.items():
        if not isinstance(values, dict):
            continue
        out.append(f"\n[{section}]")
        out += [f"{k} = {_toml_value(v)}" for k, v in values.items() if v is not None]
    return "\n".join(out) + "\n"


# ---- Presets ----

def preset_category(name: str, gun: dict) -> str:
    action, feed, style = gun["action"]["type"], gun["feed"]["type"], gun.get("appearance", {}).get("style")
    if name.startswith("example"):
        return "Examples"
    if action == "revolver" or style in ("1911", "beretta", "polymer"):
        return "Handguns"
    if action == "rotary":
        return "Rotary cannons"
    if action == "sliding_wedge" or feed in fields.AUTOLOADERS:
        return "Tank guns"
    if action == "chain":
        return "Autocannons"
    return "Rifles"


CATEGORY_ORDER = ("Handguns", "Rifles", "Autocannons", "Rotary cannons", "Tank guns", "Examples", "My guns")


@dataclass
class Settings:
    level: int = fields.STANDARD
    system: str = "metric"
    theme: str = "dark"
    ui_scale: float = 1.0
    show_all: bool = False
    section_levels: dict = field(default_factory=dict)
    collapsed: dict = field(default_factory=dict)
    pins: list = field(default_factory=lambda: ["barrel.travel", "projectile.mass", "propellant.charge_mass"])
    recent: list = field(default_factory=list)
    models: list = field(default_factory=lambda: ["fluid", "lumped"])
    burst: int = 1
    sound_on: bool = True
    volume: float = 0.8
    level_mode: str = "recorded"
    full_scale_db: float = 150.0
    drive_db: float = 36.0
    sound: dict = field(default_factory=dict)
    mixer: dict = field(default_factory=dict)
    environment: str = "open"
    protection: str = "none"
    slow: float = 0.5
    real_time: bool = False
    stretch: bool = True
    camera_mode: str = "auto"
    cutaway: bool = False
    auto_cycle: bool = True
    render_scale: float = 1.0
    smoke_scale: float = 1.0
    study: dict = field(default_factory=dict)
    scope: dict = field(default_factory=dict)
    trajectory: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Settings":
        try:
            data = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return cls()
        names = {f.name for f in dataclass_fields(cls)}
        out = cls(**{k: v for k, v in data.items() if k in names})
        return out

    def save(self, path: Path) -> None:
        _write_atomic(path, json.dumps(asdict(self), indent=1, ensure_ascii=False))


class Workspace:
    def __init__(self, folder: Path | None = None):
        self.folder = folder or data_dir()
        self.user_guns = self.folder / "guns"
        self.user_guns.mkdir(parents=True, exist_ok=True)
        self.settings = Settings.load(self.folder / "settings.json")

        self.presets: dict[str, dict] = api.list_presets()
        self.schema = designer.schema()

        self.gun: dict = {}
        self.origin: dict = {}
        self.origin_label = ""
        self.recipe: dict | None = None
        self.notes: list = []             # what the recipe's designer said about the last build
        self.path: Path | None = None
        self.saved: dict | None = None    # as last written to self.path

        self.revision = 0                 # goes up whenever the gun changes
        self.structure = 0                # goes up when the gun is replaced wholesale
        self._undo: list = []
        self._redo: list = []
        self._committed: dict = {}
        self._commit_label = ""
        self._autosave_at = 0.0
        self._autosaved = -1
        self.messages: list = []          # (seconds, kind, text), the log
        self.last_good: dict | None = None

        self.user_presets: dict[str, dict] = {}
        self.refresh_library()

    # ---- messages ----

    def say(self, text: str, kind: str = "info") -> None:
        self.messages.append((time.time(), kind, text))
        del self.messages[:-500]

    # ---- reading ----

    def value(self, f: fields.Field):
        return fields.get(self.gun, f)

    def origin_value(self, f: fields.Field):
        return fields.get(self.origin, f)

    def is_changed(self, f: fields.Field) -> bool:
        return not same(self.value(f), self.origin_value(f))

    def overrides(self) -> list[fields.Field]:
        return [f for f in fields.GUN_FIELDS if self.is_changed(f)]

    @property
    def dirty(self) -> bool:
        """Different from what's on disk."""
        return self.path is not None and self.saved is not None and self.gun != self.saved

    @property
    def title(self) -> str:
        return self.gun.get("name") or "Untitled"

    def section_level(self, section: str) -> int:
        return int(self.settings.section_levels.get(section, self.settings.level))

    # ---- editing ----

    def set(self, f: fields.Field | str, value) -> None:
        """Change a field. Goes on the undo stack with the next commit(); a drag calls this every frame."""
        f = fields.BY_PATH[f] if isinstance(f, str) else f
        section = self.gun.setdefault(f.section, {})
        if same(section.get(f.key), value) and f.key in section:
            return
        section[f.key] = value
        self._after_field(f, value)
        self.revision += 1
        self._commit_label = self._commit_label or f"Change {f.short_label.lower()}"

    def _after_field(self, f: fields.Field, value) -> None:
        if f.section == "propellant":
            p = self.gun["propellant"]
            if f.key == "composition":
                for key, v in (api.COMPOSITIONS.get(value) or {}).items():
                    if key in p:
                        p[key] = v
            if f.key == "grain" and value:
                for key in fields.GRAIN_FORM:
                    p.pop(key, None)
            elif f.key == "grain":
                # Back to a form function of its own: start from the one the origin has, or a plain sphere of powder.
                for key, default in zip(("form_chi", "form_lambda", "form_mu"), (1.0, 0.0, 0.0)):
                    if p.get(key) is None:
                        p[key] = self.origin.get("propellant", {}).get(key) or default

    def set_name(self, name: str) -> None:
        if name != self.gun.get("name"):
            self.gun["name"] = name
            self.revision += 1
            self._commit_label = self._commit_label or "Rename"

    def reset_field(self, f: fields.Field | str) -> None:
        f = fields.BY_PATH[f] if isinstance(f, str) else f
        self.commit()
        self.set(f, copy.deepcopy(self.origin_value(f)))
        self.commit(f"Reset {f.short_label.lower()}")

    def reset_all(self) -> None:
        self.commit()
        self.gun = copy.deepcopy(self.origin)
        self.revision += 1
        self.commit("Reset everything to the original")

    def commit(self, label: str = "") -> None:
        """The edit in progress is finished: it can be undone in one step from here."""
        if self.gun == self._committed:
            self._commit_label = ""
            return
        self._undo.append((label or self._commit_label or "Edit", copy.deepcopy(self._committed), copy.deepcopy(self.origin),
                           self.origin_label, copy.deepcopy(self.recipe), None))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._committed = copy.deepcopy(self.gun)
        self._commit_label = ""

    def _step(self, label: str, file: tuple | None) -> tuple:
        """Where things stand, for the other stack. file: as in _restore."""
        return (label, copy.deepcopy(self.gun), copy.deepcopy(self.origin), self.origin_label, copy.deepcopy(self.recipe),
                None if file is None else (self.path, copy.deepcopy(self.saved)))

    def _restore(self, gun: dict, origin: dict, label: str, recipe: dict | None, file: tuple | None) -> None:
        """file: (path, as saved there) of the gun when the step goes to another gun, or Save would write this one over the
        other's file. None for an edit, which stays in the file it's in."""
        if file is not None:
            self.path, self.saved = file
        if label != self.origin_label:
            self.structure += 1
        self.gun = gun
        self.origin = origin
        self.origin_label = label
        self.recipe = recipe
        self._committed = copy.deepcopy(gun)
        self.revision += 1

    def undo(self) -> str | None:
        self.commit()
        if not self._undo:
            return None
        label, gun, origin, olabel, recipe, file = self._undo.pop()
        self._redo.append(self._step(label, file))
        self._restore(gun, origin, olabel, recipe, file)
        return label

    def redo(self) -> str | None:
        self.commit()
        if not self._redo:
            return None
        label, gun, origin, olabel, recipe, file = self._redo.pop()
        self._undo.append(self._step(label, file))
        self._restore(gun, origin, olabel, recipe, file)
        return label

    @property
    def undo_label(self) -> str | None:
        return self._undo[-1][0] if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1][0] if self._redo else None

    # ---- whole guns ----

    def replace(self, gun: dict, origin: dict | None = None, label: str = "", recipe: dict | None = None, notes: list | None = None,
                path: Path | None = None, undoable: bool = True, what: str = "Load gun") -> None:
        if undoable and self.gun:
            self.commit()
            self._undo.append(self._step(what, (self.path, self.saved)))
            del self._undo[:-UNDO_LIMIT]
            self._redo.clear()
        self.gun = copy.deepcopy(gun)
        self.origin = copy.deepcopy(origin if origin is not None else gun)
        self.origin_label = label
        self.recipe = copy.deepcopy(recipe)
        self.notes = notes or []
        self.path = path
        self.saved = copy.deepcopy(gun) if path is not None else None
        self._committed = copy.deepcopy(self.gun)
        self._commit_label = ""
        self.revision += 1
        self.structure += 1

    def load_preset(self, key: str) -> None:
        gun = self.presets.get(key) or self.user_presets.get(key)
        if gun is None:
            raise KeyError(f"no gun called {key!r}")
        self.replace(gun, label=gun.get("name", key), what=f"Load {gun.get('name', key)}")

    def load_file(self, path: str | Path) -> None:
        path = Path(path)
        gun = api.parse_toml(path.read_text(encoding="utf8"))
        self.replace(gun, label=path.stem, path=path, what=f"Open {path.name}")
        self.remember_recent(path)

    def save_file(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.path
        if path is None:
            raise ValueError("no file to save to")
        self.commit()
        _write_atomic(path, to_toml(self.gun))
        self.path, self.saved = path, copy.deepcopy(self.gun)
        self.remember_recent(path)
        self.refresh_library()
        return path

    def save_to_library(self, name: str | None = None) -> Path:
        name = name or self.title
        stem = re.sub(r"[^\w\- ]+", "_", name).strip() or "gun"
        path = self.user_guns / f"{stem}.toml"
        self.gun["name"] = name
        self.save_file(path)
        return path

    def remember_recent(self, path: Path) -> None:
        text = str(path)
        recent = [p for p in self.settings.recent if p != text]
        self.settings.recent = [text, *recent][:RECENT_LIMIT]

    def refresh_library(self) -> None:
        out = {}
        for path in sorted(self.user_guns.glob("*.toml")):
            try:
                out[f"user:{path.stem}"] = {**api.parse_toml(path.read_text(encoding="utf8")), "_path": str(path)}
            except Exception as e:
                self.say(f"Skipped {path.name}: {e}", "warn")
        self.user_presets = out

    def library(self) -> dict[str, list]:
        """{category: [(key, gun)]} in the order the menu shows them."""
        groups: dict[str, list] = {c: [] for c in CATEGORY_ORDER}
        for key, gun in self.presets.items():
            groups[preset_category(key, gun)].append((key, gun))
        for key, gun in self.user_presets.items():
            groups["My guns"].append((key, gun))
        for rows in groups.values():
            rows.sort(key=lambda kv: kv[1].get("name", kv[0]).lower())
        return {c: rows for c, rows in groups.items() if rows}

    # ---- recipe ----

    def default_recipe(self, cartridge: str | None = None) -> dict:
        carts = {c["id"]: c for c in self.schema["cartridges"]}
        cart = carts.get(cartridge) or carts.get("556") or self.schema["cartridges"][0]
        platform = cart["platforms"][0]
        return {"cartridge": cart["id"], "load": cart["loads"][0]["id"], "platform": platform["id"], "barrel_length": platform["barrel"][2],
                "device": "none", "twist": "auto", "capacity": None, "name": None}

    def cartridge_info(self, cid: str) -> dict | None:
        return next((c for c in self.schema["cartridges"] if c["id"] == cid), None)

    def adopt_recipe(self, result: dict, recipe: dict, label: str, keep: dict | None = None) -> list:
        """The designer built this recipe: it becomes the origin, and the tweaks in keep go back on top.

        Returns the fields whose tweaks no longer apply. They were left off.
        """
        gun = copy.deepcopy(result["gun"])
        dropped = []
        for path, value in (keep or {}).items():
            f = fields.BY_PATH.get(path)
            if f is None or not f.applies(gun):
                dropped.append(path)
                continue
            gun[f.section][f.key] = value
        self.replace(gun, origin=result["gun"], label=label, recipe=recipe, notes=result.get("notes") or [], what=f"Build {label}")
        return dropped

    def kept_tweaks(self, old: dict | None, new: dict) -> dict:
        """The overrides that make sense on the new recipe: a new cartridge invalidates the tweaks to the old round's
        parts, a new platform those to the gun's working parts."""
        drop = set()
        if old is None or old.get("cartridge") != new.get("cartridge") or old.get("load") != new.get("load"):
            drop |= {"case", "projectile", "propellant", "ignition"}
        if old is None or old.get("cartridge") != new.get("cartridge"):
            drop |= {"barrel"}
        if old is None or old.get("platform") != new.get("platform"):
            drop |= {"action", "feed", "trigger", "appearance", "shooter", "mount"}
        if old is None or old.get("device") != new.get("device"):
            drop |= {"muzzle_device"}
        return {f.path: self.value(f) for f in self.overrides() if f.section not in drop}

    # ---- persistence ----

    def save_settings(self) -> None:
        self.settings.save(self.folder / "settings.json")

    def autosave(self, delay: float = 3.0) -> None:
        """Called every frame: writes the session out a few seconds after the last change to it."""
        now = time.monotonic()
        if self.revision == self._autosaved:
            self._autosave_at = now
            return
        if now - self._autosave_at < delay:
            return
        self._autosaved = self.revision
        self.write_session()

    def write_session(self) -> None:
        if not self.gun:
            return
        data = {"gun": self.gun, "origin": self.origin, "label": self.origin_label, "recipe": self.recipe, "notes": self.notes,
                "path": str(self.path) if self.path else None}
        try:
            _write_atomic(self.folder / "session.json", json.dumps(data, ensure_ascii=False))
            self.save_settings()
        except OSError as e:
            self.say(f"Couldn't save the session: {e}", "warn")

    def restore_session(self) -> bool:
        try:
            data = json.loads((self.folder / "session.json").read_text(encoding="utf8"))
            Gun.from_dict(data["origin"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        path = Path(data["path"]) if data.get("path") else None
        self.replace(data["gun"], origin=data["origin"], label=data.get("label", ""), recipe=data.get("recipe"), notes=data.get("notes"),
                     path=path, undoable=False)
        if path:
            try:
                self.saved = api.parse_toml(path.read_text(encoding="utf8"))
            except (OSError, ValueError):
                self.saved = None
        return True

    # ---- checks ----

    def error(self) -> str | None:
        return doctor.error_of(self.gun)

    def snapshot(self) -> dict:
        return copy.deepcopy(self.gun)


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))
