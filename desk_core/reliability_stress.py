"""Morning lighting/tripod re-anchor and 15-rep reliability stress test (DESK-CORE issue #15).

Runs the issue #15 pre-demo reliability protocol against norma-core's internal
simulation stack (MockStationBridge + MuJoCoPlanner + RoboJevGatekeeper):
  1. `<60s` overhead plane re-anchor (`reanchor_plane`) with lighting/glare check
     and `<=1 cm` reprojection error validation (on an isolated calibration copy in
     mock mode so `calib/rig_calib.json` is never mutated unexpectedly).
  2. `N` consecutive end-to-end trials (default 15, target >=90% reliability, 0
     motor overload trips), each exercising:
       - "I'm Heading Out" (`plan_command` + MuJoCo-preflighted `heading_out`),
       - "Cleanup" (MuJoCo-preflighted `sweep_aside` pen sweep),
       - Judge perturbation (mid-flight target shift -> `<150 ms` Robo-Jev reflex
         abort via `check_reflex_and_abort` -> `guarded_recover` recalibration).

Physical arm hardware runs (clamped neutral-white LED rig, real tripod bump,
live ST3215 servos) cannot be executed in simulation and are reported as a note.
"""
from __future__ import annotations

import asyncio
import copy
import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calib_store import CalibrationStore, resolve_default_calib_path
from .homography import DEFAULT_MAX_ERROR_M, invert_homography_point, reanchor_plane
from .robo_jev import ReflexMonitor, RoboJevGatekeeper, guarded_recover
from .station_bridge import MockStationBridge, RobotState

DEFAULT_TRIALS = 15
DEFAULT_MIN_RELIABILITY = 0.90
DEFAULT_REANCHOR_BUDGET_S = 60.0
DEFAULT_REFLEX_BUDGET_MS = 150.0
DEFAULT_TORQUE_LIMIT_NM = 0.6

# Default 4-corner tabletop world coordinates (meters in base_link) for morning re-anchor
DEFAULT_REANCHOR_WORLD_POINTS: list[list[float]] = [
    [0.38, 0.20],
    [0.38, -0.20],
    [0.18, -0.20],
    [0.18, 0.20],
]


def check_frame_lighting(
    jpeg_bytes: bytes,
    *,
    min_mean_luma: float = 40.0,
    max_mean_luma: float = 235.0,
    min_contrast_std: float = 8.0,
    max_glare_fraction: float = 0.15,
) -> dict[str, Any]:
    """Check overhead camera frame for underexposure, washout, or specular glare."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode overhead JPEG frame for lighting check.")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    glare_fraction = float(np.mean(gray >= 250))

    issues: list[str] = []
    if mean_luma < min_mean_luma:
        issues.append(f"underexposed (mean luma {mean_luma:.1f} < {min_mean_luma:.1f})")
    if mean_luma > max_mean_luma:
        issues.append(f"overexposed (mean luma {mean_luma:.1f} > {max_mean_luma:.1f})")
    if std_luma < min_contrast_std:
        issues.append(f"low contrast (std luma {std_luma:.1f} < {min_contrast_std:.1f})")
    if glare_fraction > max_glare_fraction:
        issues.append(
            f"excessive glare ({glare_fraction * 100.0:.1f}% saturated pixels > "
            f"{max_glare_fraction * 100.0:.1f}%)"
        )

    return {
        "ok": len(issues) == 0,
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
        "glare_fraction": round(glare_fraction, 4),
        "issues": issues,
    }


def _render_perturbation_frame(
    cx: float,
    cy: float,
    *,
    width: int = 640,
    height: int = 480,
) -> bytes:
    """Render a deterministic textured target card at (cx, cy) on a neutral desk background."""
    img = np.full((height, width, 3), 215, dtype=np.uint8)
    # Subtle neutral desk grid lines so the frame has realistic contrast without glare.
    for gx in range(40, width, 80):
        cv2.line(img, (gx, 0), (gx, height), (200, 200, 200), 1)
    for gy in range(40, height, 80):
        cv2.line(img, (0, gy), (width, gy), (200, 200, 200), 1)
    x, y = int(round(cx)), int(round(cy))
    cv2.rectangle(img, (x - 20, y - 16), (x + 20, y + 16), (185, 75, 25), -1)
    cv2.circle(img, (x - 6, y), 6, (240, 240, 240), -1)
    cv2.rectangle(img, (x + 4, y - 8), (x + 14, y + 8), (45, 45, 45), -1)
    ok, encoded = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic perturbation frame.")
    return encoded.tobytes()


def _count_motor_overload_trips(state: RobotState) -> list[int]:
    """Return motor IDs reporting a non-zero ST3215 error/overload status flag."""
    return [m.id for m in state.motors if int(m.error_status) != 0]


def _world_to_top_pixel(
    calib: CalibrationStore, x: float, y: float, z: float
) -> tuple[float, float]:
    """Project tabletop world (x, y, z) into top camera pixels via H_table or T_world_cam_top."""
    H_table = calib.data.get("H_table")
    if H_table is not None:
        return invert_homography_point(H_table, x, y)
    px = calib.project_world_to_pixel((x, y, z), "top")
    if px is None:
        raise RuntimeError(f"World point ({x:.3f}, {y:.3f}, {z:.3f}) could not project into top camera.")
    return float(px[0]), float(px[1])


def _apply_affine_pt(M: np.ndarray, u: float, v: float) -> list[float]:
    pt = M @ np.array([float(u), float(v), 1.0], dtype=np.float64)
    return [float(pt[0]), float(pt[1])]


async def run_morning_reanchor_check(
    *,
    calib_path: Path | str | None = None,
    tripod_shift_px: tuple[float, float] = (6.5, -4.0),
    tripod_rot_deg: float = 1.2,
    max_error_m: float = DEFAULT_MAX_ERROR_M,
    budget_s: float = DEFAULT_REANCHOR_BUDGET_S,
) -> tuple[dict[str, Any], CalibrationStore]:
    """Run `<60s` morning tripod re-anchor and overhead frame lighting verification in sim.

    Captures an overhead frame from `MockStationBridge`, applies a simulated tripod
    bump (translation + rotation) to both the frame and projected anchor/object pixels,
    fits `H_table` into an isolated temporary copy of `rig_calib.json`, and verifies
    both held-out object reprojection error (`<= max_error_m`) and frame lighting.
    """
    t0 = time.monotonic()
    src_path = Path(calib_path) if calib_path is not None else resolve_default_calib_path()
    tmp_dir = Path(tempfile.mkdtemp(prefix="desk_core_reanchor_"))
    work_calib_path = tmp_dir / "rig_calib.json"
    if src_path.exists():
        shutil.copy2(src_path, work_calib_path)

    try:
        # Capture an overhead frame and ground-truth projections from MockStationBridge
        # using the standard tabletop scene regardless of ambient Hive or Heading Out env vars.
        prev_synth = os.environ.get("DESK_MOCK_SYNTHETIC")
        prev_hive = os.environ.get("DESK_MOCK_HIVE_SEED")
        prev_heading = os.environ.get("DESK_MOCK_HEADING_OUT")
        os.environ["DESK_MOCK_SYNTHETIC"] = "1"
        os.environ.pop("DESK_MOCK_HIVE_SEED", None)
        os.environ.pop("DESK_MOCK_HEADING_OUT", None)
        try:
            bridge = MockStationBridge(num_joints=8)
            await bridge.connect()
            frame = await bridge.get_frame("top", denoise=False)
            proj = bridge.synthetic_top_projector()
            scene_objs = bridge.get_mock_scene_state()["objects"]
        finally:
            if prev_synth is None:
                os.environ.pop("DESK_MOCK_SYNTHETIC", None)
            else:
                os.environ["DESK_MOCK_SYNTHETIC"] = prev_synth
            if prev_hive is None:
                os.environ.pop("DESK_MOCK_HIVE_SEED", None)
            else:
                os.environ["DESK_MOCK_HIVE_SEED"] = prev_hive
            if prev_heading is None:
                os.environ.pop("DESK_MOCK_HEADING_OUT", None)
            else:
                os.environ["DESK_MOCK_HEADING_OUT"] = prev_heading

        if proj is None:
            raise RuntimeError("MockStationBridge did not expose a synthetic top projector.")

        arr = np.frombuffer(frame, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Failed to decode mock overhead frame.")
        h, w = bgr.shape[:2]

        # Simulate a morning tripod bump (translation + small rotation) on the captured frame.
        dx, dy = float(tripod_shift_px[0]), float(tripod_shift_px[1])
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(tripod_rot_deg), 1.0)
        M[0, 2] += dx
        M[1, 2] += dy
        bumped_bgr = cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        ok_enc, bumped_buf = cv2.imencode(".jpg", bumped_bgr)
        if not ok_enc:
            raise RuntimeError("Failed to encode tripod-shifted overhead frame.")
        bumped_jpeg = bumped_buf.tobytes()

        base_anchor_px = [proj((wx, wy, 0.0)) for wx, wy in DEFAULT_REANCHOR_WORLD_POINTS]
        bumped_anchor_px = [_apply_affine_pt(M, u, v) for u, v in base_anchor_px]

        # Held-out verification point from the actual mock scene (not one of the 4 anchors).
        holdout_obj = scene_objs["keys"]
        holdout_world = (float(holdout_obj["x"]), float(holdout_obj["y"]))
        holdout_base_px = proj((holdout_world[0], holdout_world[1], 0.0))
        holdout_bumped_px = _apply_affine_pt(M, holdout_base_px[0], holdout_base_px[1])

        corners_in_frame = all(
            0.0 <= u < float(w) and 0.0 <= v < float(h)
            for u, v in [*bumped_anchor_px, holdout_bumped_px]
        )

        reanchor_res = reanchor_plane(
            pixel_points=bumped_anchor_px,
            world_points=DEFAULT_REANCHOR_WORLD_POINTS,
            z_table=0.00237,
            calib_path=work_calib_path,
            max_error_m=max_error_m,
            method_label="morning_4corner_sim",
            save=True,
        )
        calib = CalibrationStore(work_calib_path)

        est_x, est_y, _ = calib.pixel_to_world(
            holdout_bumped_px[0], holdout_bumped_px[1], camera="top"
        )
        holdout_error_m = math.hypot(est_x - holdout_world[0], est_y - holdout_world[1])
        holdout_ok = holdout_error_m <= float(max_error_m)

        lighting = check_frame_lighting(bumped_jpeg)
        elapsed_s = time.monotonic() - t0
        ok = (
            bool(reanchor_res.get("ok"))
            and bool(reanchor_res.get("within_tolerance"))
            and corners_in_frame
            and holdout_ok
            and bool(lighting["ok"])
            and elapsed_s <= float(budget_s)
        )
        report = {
            "ok": ok,
            "elapsed_s": round(elapsed_s, 4),
            "budget_s": float(budget_s),
            "tripod_shift_px": [dx, dy],
            "tripod_rot_deg": float(tripod_rot_deg),
            "corners_in_frame": corners_in_frame,
            "rmse_mm": reanchor_res["rmse_mm"],
            "max_error_mm": reanchor_res["max_error_mm"],
            "holdout_error_mm": round(holdout_error_m * 1000.0, 3),
            "max_error_threshold_mm": reanchor_res["max_error_threshold_mm"],
            "within_tolerance": bool(reanchor_res["within_tolerance"] and holdout_ok),
            "lighting": lighting,
        }
        return report, calib
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def _run_single_trial(
    trial_index: int,
    *,
    calib: CalibrationStore,
    rng: random.Random,
    torque_limit_nm: float,
    reflex_budget_ms: float,
) -> dict[str, Any]:
    """Execute one full stress trial: Heading Out + Cleanup sweep + Judge Perturbation."""
    from . import mcp_server as srv

    t0 = time.monotonic()
    motor_overload_trips = 0
    failure_reasons: list[str] = []

    # Save and isolate mcp_server module state for this trial.
    prev_bridge = srv._bridge
    prev_calib = srv._calib
    prev_obstacles = srv._obstacles
    prev_unlocalized = srv._unlocalized_obstacles
    prev_overlay = srv._overlay_path
    prev_env_heading = os.environ.get("DESK_MOCK_HEADING_OUT")
    prev_env_hive = os.environ.get("DESK_MOCK_HIVE_SEED")

    heading_out_ok = False
    heading_out_detour: str | None = None
    heading_out_torque = 0.0
    cleanup_ok = False
    cleanup_torque = 0.0
    perturbation_ok = False
    perturbation_latency_ms = 0.0
    perturbation_action: str | None = None
    interrupted_mid_flight = False
    steps_before_abort = 0

    try:
        os.environ["DESK_MOCK_HEADING_OUT"] = "1"
        os.environ.pop("DESK_MOCK_HIVE_SEED", None)

        bridge = MockStationBridge(num_joints=8)
        bridge._motors[8].position = bridge._motors[8].range_max
        await bridge.connect()

        # Apply small deterministic per-trial jitter to Heading Out positions while staying reachable.
        jx = rng.uniform(-0.008, 0.008)
        jy = rng.uniform(-0.008, 0.008)
        bridge._scene_objects["keys"]["x"] = round(-0.09 + jx, 4)
        bridge._scene_objects["keys"]["y"] = round(0.18 + jy, 4)
        bridge._scene_objects["mug"]["x"] = round(0.0 + rng.uniform(-0.005, 0.005), 4)
        bridge._scene_objects["mug"]["y"] = round(0.18 + rng.uniform(-0.005, 0.005), 4)
        bridge._scene_objects["departure_tray"]["x"] = round(0.09 + rng.uniform(-0.008, 0.008), 4)
        bridge._scene_objects["departure_tray"]["y"] = round(0.18 + rng.uniform(-0.008, 0.008), 4)
        initial_mug = copy.deepcopy(bridge._scene_objects["mug"])

        srv._bridge = bridge
        srv._calib = calib
        srv._obstacles = {}
        srv._unlocalized_obstacles = set()
        srv._overlay_path = ()

        # --- Stage 1: "I'm Heading Out" ---
        cmd = await srv.plan_command("I'm heading out!")
        if cmd.get("template") != "heading_out":
            failure_reasons.append(f"plan_command routed to {cmd.get('template')!r} instead of 'heading_out'")
        else:
            ho_res = await srv.heading_out(execute=True)
            heading_out_detour = ho_res.get("detour")
            heading_out_torque = float(ho_res.get("peak_shoulder_torque_nm", 0.0))
            if heading_out_torque > torque_limit_nm:
                motor_overload_trips += 1
                failure_reasons.append(
                    f"heading_out torque {heading_out_torque:.3f} N*m > {torque_limit_nm:.3f} N*m"
                )
            st_ho = await bridge.get_state()
            faulted_ho = _count_motor_overload_trips(st_ho)
            if faulted_ho:
                motor_overload_trips += len(faulted_ho)
                failure_reasons.append(f"heading_out motor fault IDs: {faulted_ho}")

            final_scene = bridge.get_mock_scene_state()
            tray = final_scene["objects"]["departure_tray"]
            keys = final_scene["objects"]["keys"]
            landed_err = math.hypot(keys["x"] - tray["x"], keys["y"] - tray["y"])
            mug_intact = final_scene["objects"]["mug"] == initial_mug
            if (
                ho_res.get("ok")
                and ho_res.get("executed")
                and landed_err <= 0.0025
                and mug_intact
                and not faulted_ho
                and heading_out_torque <= torque_limit_nm
            ):
                heading_out_ok = True
            elif not ho_res.get("ok") or not ho_res.get("executed"):
                failure_reasons.append(f"heading_out failed: {ho_res.get('problems')}")
            elif landed_err > 0.0025:
                failure_reasons.append(f"keys missed tray by {landed_err * 1000.0:.1f} mm")
            elif not mug_intact:
                failure_reasons.append("mug moved during heading_out")

        # --- Stage 2: "Cleanup" (pen sweep_aside into side pen zone) ---
        # Reset arm to open-gripper neutral posture, keep mug registered as a real obstacle,
        # and sweep a rolling pen along a corridor clear of the mug.
        bridge.reset_mock_scene()
        bridge._motors[8].position = bridge._motors[8].range_max
        for mid in range(1, 8):
            bridge._motors[mid].position = 2048
        srv._obstacles = {}
        srv._unlocalized_obstacles = set()
        srv._overlay_path = ()

        z_table = calib.z_table()
        # Place the mug beside the pen corridor and register it as a real MuJoCo obstacle
        # so cleanup preflight collision-checks the sweep against it.
        mug_obj = bridge._scene_objects.get("mug")
        if mug_obj is not None:
            mug_obj["x"] = -0.16
            mug_obj["y"] = 0.14
            mug_h = bridge._obj_height("mug", mug_obj)
            await srv.update_scene_obstacle(
                "mug",
                mug_obj["x"],
                mug_obj["y"],
                z_table + mug_obj["z"] + mug_h / 2.0,
                radius_m=mug_obj["radius_m"],
                height_m=mug_h,
            )

        pen_y = round(0.205 + rng.uniform(-0.004, 0.004), 4)
        pen_x = round(rng.uniform(-0.015, 0.015), 4)
        sweep_start = (-0.064, pen_y)
        sweep_end = (0.063, pen_y)
        bridge.add_mock_object("desk_pen", pen_x, pen_y, z=z_table, color="blue", shape="pen", radius_m=0.014)

        sw_res = await srv.sweep_aside(
            sweep_start,
            sweep_end,
            z_mm=11.0,
            execute=True,
            shoulder_torque_limit_nm=torque_limit_nm,
        )
        cleanup_torque = float(sw_res.get("peak_shoulder_torque_nm", 0.0))
        if cleanup_torque > torque_limit_nm:
            motor_overload_trips += 1
            failure_reasons.append(
                f"cleanup torque {cleanup_torque:.3f} N*m > {torque_limit_nm:.3f} N*m"
            )
        st_sw = await bridge.get_state()
        faulted_sw = _count_motor_overload_trips(st_sw)
        if faulted_sw:
            motor_overload_trips += len(faulted_sw)
            failure_reasons.append(f"cleanup motor fault IDs: {faulted_sw}")

        pen_after = bridge.get_mock_scene_state()["objects"]["desk_pen"]
        pen_swept = abs(pen_after["x"] - sweep_end[0]) <= 0.005
        if (
            sw_res.get("ok")
            and sw_res.get("executed")
            and pen_swept
            and not faulted_sw
            and cleanup_torque <= torque_limit_nm
        ):
            cleanup_ok = True
        elif not sw_res.get("ok") or not sw_res.get("executed"):
            failure_reasons.append(f"cleanup sweep_aside failed: {sw_res.get('problems')}")
        elif not pen_swept:
            failure_reasons.append(f"pen not swept to zone (x={pen_after['x']:.3f}, expected {sweep_end[0]:.3f})")

        # --- Stage 3: Judge Perturbation (mid-flight shift -> <150 ms ReflexMonitor abort -> guarded_recover) ---
        gatekeeper = RoboJevGatekeeper()
        ref_wx, ref_wy = 0.25, 0.0
        shift_wx = ref_wx + rng.choice([-1.0, 1.0]) * rng.uniform(0.035, 0.050)
        shift_wy = ref_wy + rng.uniform(-0.020, 0.020)
        ref_u, ref_v = _world_to_top_pixel(calib, ref_wx, ref_wy, z_table)
        shifted_u, shifted_v = _world_to_top_pixel(calib, shift_wx, shift_wy, z_table)
        frame_w = max(640, int(math.ceil(max(ref_u, shifted_u))) + 160)
        frame_h = max(480, int(math.ceil(max(ref_v, shifted_v))) + 160)

        frame_before = _render_perturbation_frame(ref_u, ref_v, width=frame_w, height=frame_h)
        frame_after = _render_perturbation_frame(shifted_u, shifted_v, width=frame_w, height=frame_h)

        gatekeeper.arm_watch(frame_before, (ref_u, ref_v), query="keys", camera="top")
        bridge.set_frame_override("top", frame_before)

        # Drive an active multi-step reach while ReflexMonitor polls concurrently, then slide
        # the target mid-flight and verify the motion is interrupted before completion.
        total_steps = 16
        base_pos = (await bridge.get_state()).positions()
        monitor = ReflexMonitor(
            gatekeeper,
            bridge,
            calib,
            lambda: [],
            target_xy=(ref_wx, ref_wy),
        )
        monitor.state = await bridge.get_state()
        shift_t0: float | None = None
        abort_t: float | None = None
        async with monitor:
            for step_idx in range(1, total_steps + 1):
                if step_idx == 2:
                    shift_t0 = time.perf_counter()
                    bridge.set_frame_override("top", frame_after)
                if monitor.report is not None or bridge.abort_source == "reflex":
                    abort_t = time.perf_counter()
                    break
                step_target = dict(base_pos)
                step_target[1] = base_pos[1] + step_idx * 15
                try:
                    await bridge.send_joint_targets(step_target)
                except RuntimeError:
                    abort_t = time.perf_counter()
                    break
                steps_before_abort = step_idx
                monitor.state = await bridge.get_state()
                await asyncio.sleep(0.02)

        reflex_report = monitor.report or {}
        report_roundtrip_ms = float(reflex_report.get("total_roundtrip_ms", 0.0))
        if shift_t0 is not None and abort_t is not None:
            end_to_end_latency_ms = (abort_t - shift_t0) * 1000.0
            perturbation_latency_ms = max(end_to_end_latency_ms, report_roundtrip_ms)
        else:
            perturbation_latency_ms = report_roundtrip_ms
        interrupted_mid_flight = 0 < steps_before_abort < total_steps

        aborted_fast = (
            interrupted_mid_flight
            and bool(reflex_report.get("target_shifted"))
            and bridge.abort_source == "reflex"
            and perturbation_latency_ms < reflex_budget_ms
        )
        if not aborted_fast:
            failure_reasons.append(
                f"judge perturbation mid-flight reflex failed (mid_flight={interrupted_mid_flight}, "
                f"steps={steps_before_abort}/{total_steps}, shifted={reflex_report.get('target_shifted')}, "
                f"abort_source={bridge.abort_source}, latency={perturbation_latency_ms:.1f} ms)"
            )
        else:
            rec = await guarded_recover(
                gatekeeper,
                bridge,
                calib,
                query="keys",
                obstacles_fn=lambda: [],
                camera="top",
                use_gemini=False,
            )
            perturbation_action = rec.get("action")
            if rec.get("ok") and perturbation_action == "recalibrated" and bridge.abort_source is None:
                perturbation_ok = True
            else:
                failure_reasons.append(
                    f"judge perturbation recovery failed (ok={rec.get('ok')}, action={perturbation_action}, "
                    f"reason={rec.get('reason')})"
                )

        bridge.set_frame_override("top", None)
    except Exception as exc:
        failure_reasons.append(f"unhandled trial exception: {exc}")
    finally:
        srv._bridge = prev_bridge
        srv._calib = prev_calib
        srv._obstacles = prev_obstacles
        srv._unlocalized_obstacles = prev_unlocalized
        srv._overlay_path = prev_overlay
        if prev_env_heading is None:
            os.environ.pop("DESK_MOCK_HEADING_OUT", None)
        else:
            os.environ["DESK_MOCK_HEADING_OUT"] = prev_env_heading
        if prev_env_hive is None:
            os.environ.pop("DESK_MOCK_HIVE_SEED", None)
        else:
            os.environ["DESK_MOCK_HIVE_SEED"] = prev_env_hive

    passed = heading_out_ok and cleanup_ok and perturbation_ok and motor_overload_trips == 0
    return {
        "trial": trial_index,
        "passed": passed,
        "heading_out": {
            "ok": heading_out_ok,
            "detour": heading_out_detour,
            "peak_shoulder_torque_nm": round(heading_out_torque, 4),
        },
        "cleanup": {
            "ok": cleanup_ok,
            "peak_shoulder_torque_nm": round(cleanup_torque, 4),
        },
        "judge_perturbation": {
            "ok": perturbation_ok,
            "interrupted_mid_flight": interrupted_mid_flight,
            "steps_before_abort": steps_before_abort,
            "latency_ms": round(perturbation_latency_ms, 2),
            "recovery_action": perturbation_action,
        },
        "motor_overload_trips": motor_overload_trips,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "failure_reasons": failure_reasons,
    }


async def run_reliability_stress_test(
    *,
    trials: int = DEFAULT_TRIALS,
    min_reliability: float = DEFAULT_MIN_RELIABILITY,
    torque_limit_nm: float = DEFAULT_TORQUE_LIMIT_NM,
    reflex_budget_ms: float = DEFAULT_REFLEX_BUDGET_MS,
    reanchor_budget_s: float = DEFAULT_REANCHOR_BUDGET_S,
    calib_path: Path | str | None = None,
    seed: int = 15,
    run_reanchor: bool = True,
) -> dict[str, Any]:
    """Run morning re-anchor + N consecutive simulation reliability trials (issue #15)."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}.")
    if not (0.0 < min_reliability <= 1.0):
        raise ValueError(f"min_reliability must be in (0, 1], got {min_reliability}.")

    t0 = time.monotonic()
    if run_reanchor:
        reanchor_report, calib = await run_morning_reanchor_check(
            calib_path=calib_path,
            budget_s=reanchor_budget_s,
        )
    else:
        src_path = Path(calib_path) if calib_path is not None else resolve_default_calib_path()
        calib = CalibrationStore(src_path)
        reanchor_report = {"ok": True, "skipped": True}

    rng = random.Random(seed)
    trial_results: list[dict[str, Any]] = []
    for idx in range(1, trials + 1):
        trial_res = await _run_single_trial(
            idx,
            calib=calib,
            rng=rng,
            torque_limit_nm=torque_limit_nm,
            reflex_budget_ms=reflex_budget_ms,
        )
        trial_results.append(trial_res)

    passed_trials = sum(1 for t in trial_results if t["passed"])
    failed_trials = trials - passed_trials
    reliability_rate = passed_trials / float(trials)
    total_overload_trips = sum(int(t["motor_overload_trips"]) for t in trial_results)
    max_torque = max(
        (
            max(
                t["heading_out"]["peak_shoulder_torque_nm"],
                t["cleanup"]["peak_shoulder_torque_nm"],
            )
            for t in trial_results
        ),
        default=0.0,
    )
    max_latency_ms = max(
        (t["judge_perturbation"]["latency_ms"] for t in trial_results),
        default=0.0,
    )

    overall_passed = (
        bool(reanchor_report["ok"])
        and reliability_rate >= min_reliability
        and total_overload_trips == 0
    )

    return {
        "passed": overall_passed,
        "mode": "mock",
        "hardware_note": (
            "Executed against norma-core internal simulation (MockStationBridge + MuJoCoPlanner + "
            "RoboJevGatekeeper). Physical arm trials under clamped neutral-white LED lighting and "
            "live ST3215 servos must still be run on hardware."
        ),
        "reanchor": reanchor_report,
        "total_trials": trials,
        "passed_trials": passed_trials,
        "failed_trials": failed_trials,
        "reliability_rate": round(reliability_rate, 4),
        "min_reliability": float(min_reliability),
        "motor_overload_trips": total_overload_trips,
        "torque_limit_nm": float(torque_limit_nm),
        "max_peak_shoulder_torque_nm": round(max_torque, 4),
        "max_perturbation_latency_ms": round(max_latency_ms, 2),
        "reflex_budget_ms": float(reflex_budget_ms),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "trials": trial_results,
    }
