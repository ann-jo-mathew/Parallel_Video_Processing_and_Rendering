"""Automated UI flow and theme tests using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from utils.video_utils import get_video_metadata


APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _make_video(path: Path, frames: int = 8) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (128, 96), True)
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((96, 128, 3), (i * 25) % 255, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_ui_navigation_and_theme_persistence():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["active_view"] == "Home"
    assert at.session_state["theme_mode"] == "dark"

    # Toggle to Light Mode and verify preserved across navigation
    at.button(key="theme_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    for view_key in ["Video Processing", "Simulation", "Performance Comparison", "Outputs", "Home"]:
        at.button(key=f"nav_{view_key}").click().run()
        assert not at.exception
        assert at.session_state["active_view"] == view_key
        assert at.session_state["theme_mode"] == "light"


def test_ui_simulation_and_sequential_flow_with_real_video(tmp_path: Path):
    vid = _make_video(tmp_path / "ui_test.avi", frames=8)
    meta = get_video_metadata(vid)

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.session_state["video_path"] = str(vid)
    at.session_state["video_meta"] = meta
    at.session_state["active_view"] = "Simulation"
    at.run()
    assert not at.exception

    # Click Run Simulation
    run_sim_btn = [b for b in at.button if b.label == "Run Simulation"][0]
    run_sim_btn.click().run()
    assert not at.exception
    assert at.session_state["sim_data"] is not None
    assert at.session_state["sim_data"]["sequential"]["total_video_frames"] == 8

    # Switch to Video Processing and click Run Sequential
    at.button(key="nav_Video Processing").click().run()
    assert not at.exception
    run_seq_btn = [b for b in at.button if b.label == "Run Sequential"][0]
    run_seq_btn.click().run()
    assert not at.exception
    assert at.session_state["seq_result"] is not None
    assert at.session_state["seq_result"]["frame_count"] == 8

    # Switch to Outputs and verify no errors
    at.button(key="nav_Outputs").click().run()
    assert not at.exception
    out_file = Path(at.session_state["seq_result"]["output_path"])
    assert out_file.exists()
    out_file.unlink(missing_ok=True)
