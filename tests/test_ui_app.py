"""The whole app in a real window, used through its mouse and keyboard: see ui_robot.py."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def app(tmp_path, *args, env=None, timeout=420):
    return subprocess.run([sys.executable, "-m", "gun_sim.ui.main", "--data", str(tmp_path / "data"), *args], cwd=ROOT, timeout=timeout,
                          env={**os.environ, "DRIVE_OUT": str(tmp_path / "out"), "PYTHONIOENCODING": "utf8", **(env or {})},
                          capture_output=True, text=True, encoding="utf8", errors="replace")


@pytest.fixture(scope="module")
def has_window(tmp_path_factory):
    path = tmp_path_factory.mktemp("window")
    picture = path / "window.png"
    done = app(path, "--fresh", "--preset", "example_rifle", "--shot", str(picture), "--frames", "5", timeout=120)
    if not picture.exists():
        pytest.skip(f"no OpenGL window here: {done.stderr[-300:]}")


def test_the_window_draws(has_window, tmp_path):
    picture = tmp_path / "window.png"
    done = app(tmp_path, "--fresh", "--preset", "m61_vulcan", "--shot", str(picture), "--frames", "20", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert picture.stat().st_size > 20000       # a picture of something, not of nothing


def test_a_gun_file_that_cant_be_read_doesnt_stop_the_app(has_window, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[propellant]\ngrain_length = 1.0  e-3\n")
    picture = tmp_path / "window.png"
    done = app(tmp_path, str(bad), "--shot", str(picture), "--frames", "20", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert picture.stat().st_size > 20000


def test_the_app_with_a_real_mouse_and_keyboard(has_window, tmp_path):
    robot = Path(__file__).parent / "ui_robot.py"
    done = app(tmp_path, "--fresh", "--preset", "example_rifle", "--script", str(robot))
    log = (tmp_path / "out" / "robot.log").read_text(encoding="utf8") if (tmp_path / "out" / "robot.log").exists() else ""
    failures = [line for line in log.splitlines() if " FAIL " in line or "ROBOT STOPPED" in line]
    assert not failures, "\n".join(failures)
    assert "RESULT" in log and ", 0 failed" in log, log[-2000:] + done.stderr[-2000:]
    assert done.returncode == 0, done.stderr[-2000:]

    # A second start on the same folder picks up where that left off.
    (tmp_path / "out" / "robot.log").unlink()
    done = app(tmp_path, "--script", str(robot), env={"ROBOT": "restart"}, timeout=120)
    log = (tmp_path / "out" / "robot.log").read_text(encoding="utf8")
    assert "RESULT 2 passed, 0 failed" in log, log + done.stderr[-2000:]
