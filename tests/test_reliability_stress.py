"""Tests for morning re-anchor + 15-rep reliability stress test (issue #15)."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from conftest import REPO
from desk_core.reliability_stress import (
    check_frame_lighting,
    run_morning_reanchor_check,
    run_reliability_stress_test,
)
from desk_core.station_bridge import MockStationBridge


def _encode_bgr(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_check_frame_lighting_accepts_nominal_and_rejects_glare_or_dark():
    nominal = np.full((240, 320, 3), 145, dtype=np.uint8)
    cv2.rectangle(nominal, (60, 60), (140, 140), (70, 90, 120), -1)
    cv2.circle(nominal, (220, 130), 35, (205, 195, 185), -1)
    res_ok = check_frame_lighting(_encode_bgr(nominal))
    assert res_ok["ok"], res_ok
    assert res_ok["issues"] == []

    # Blown-out glare patch covering > 25% of the frame
    glare = nominal.copy()
    glare[:120, :260] = 255
    res_glare = check_frame_lighting(_encode_bgr(glare))
    assert not res_glare["ok"]
    assert any("glare" in issue for issue in res_glare["issues"])

    # Dark / underexposed frame
    dark = np.full((240, 320, 3), 12, dtype=np.uint8)
    res_dark = check_frame_lighting(_encode_bgr(dark))
    assert not res_dark["ok"]
    assert any("underexposed" in issue for issue in res_dark["issues"])


def test_morning_reanchor_check_under_60s_and_hermetic():
    calib_file = REPO / "calib" / "rig_calib.json"
    before = calib_file.read_text(encoding="utf-8")

    report, calib = asyncio.run(run_morning_reanchor_check(calib_path=calib_file))

    assert report["ok"], report
    assert report["elapsed_s"] < 60.0
    assert report["within_tolerance"] is True
    assert report["max_error_mm"] <= 10.0
    assert report["holdout_error_mm"] <= 10.0
    assert report["lighting"]["ok"] is True
    assert calib.data.get("H_table") is not None
    # Committed rig_calib.json must remain untouched in simulation mode.
    assert calib_file.read_text(encoding="utf-8") == before


def test_fifteen_consecutive_reliability_trials_pass_with_zero_overloads():
    report = asyncio.run(
        run_reliability_stress_test(
            trials=15,
            min_reliability=0.90,
            torque_limit_nm=0.6,
            reflex_budget_ms=150.0,
            seed=15,
        )
    )

    assert report["passed"], report
    assert report["mode"] == "mock"
    assert report["reanchor"]["ok"] is True
    assert report["reanchor"]["elapsed_s"] < 60.0
    assert report["total_trials"] == 15
    assert report["reliability_rate"] >= 0.90
    assert report["passed_trials"] == 15
    assert report["motor_overload_trips"] == 0
    assert report["max_peak_shoulder_torque_nm"] <= 0.6
    assert report["max_perturbation_latency_ms"] < 150.0
    for trial in report["trials"]:
        assert trial["passed"], trial
        assert trial["heading_out"]["ok"] and trial["heading_out"]["detour"] in (None, "around", "over")
        assert trial["cleanup"]["ok"]
        assert trial["judge_perturbation"]["ok"]
        assert trial["judge_perturbation"]["interrupted_mid_flight"] is True
        assert trial["judge_perturbation"]["recovery_action"] == "recalibrated"
        assert trial["motor_overload_trips"] == 0


def test_skip_reanchor_passes_with_stock_calibration():
    report = asyncio.run(
        run_reliability_stress_test(
            trials=2,
            min_reliability=0.90,
            run_reanchor=False,
        )
    )
    assert report["passed"], report
    assert report["reanchor"].get("skipped") is True
    assert report["passed_trials"] == 2
    assert report["motor_overload_trips"] == 0
    for trial in report["trials"]:
        assert trial["judge_perturbation"]["ok"]
        assert trial["judge_perturbation"]["interrupted_mid_flight"] is True
        assert trial["judge_perturbation"]["recovery_action"] == "recalibrated"


def test_motor_overload_flag_fails_stress_test(monkeypatch):
    orig_get_state = MockStationBridge.get_state

    async def faulted_get_state(self):
        state = await orig_get_state(self)
        # Inject ST3215 overload fault bit on shoulder motor 2.
        state.motors[1].error_status = 0x20
        return state

    monkeypatch.setattr(MockStationBridge, "get_state", faulted_get_state)

    report = asyncio.run(
        run_reliability_stress_test(
            trials=2,
            min_reliability=0.90,
            run_reanchor=False,
        )
    )

    assert not report["passed"]
    assert report["motor_overload_trips"] > 0
    assert report["passed_trials"] == 0


def test_reliability_stress_cli_json_and_output(tmp_path):
    out_file = tmp_path / "stress_report.json"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["DESK_MOCK"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "reliability_stress_test.py"),
            "--trials",
            "2",
            "--json",
            "--output",
            str(out_file),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["total_trials"] == 2
    assert payload["motor_overload_trips"] == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved == payload


def test_morning_reanchor_isolates_hive_and_heading_out_env_and_checks_frame_bounds(monkeypatch):
    monkeypatch.setenv("DESK_MOCK_HIVE_SEED", "42")
    monkeypatch.setenv("DESK_MOCK_HEADING_OUT", "1")
    report, _calib = asyncio.run(run_morning_reanchor_check())
    assert report["ok"], report
    assert report["corners_in_frame"] is True
    assert report["holdout_error_mm"] <= 10.0
    # Ambient environment variables should be preserved.
    assert os.environ.get("DESK_MOCK_HIVE_SEED") == "42"
    assert os.environ.get("DESK_MOCK_HEADING_OUT") == "1"
