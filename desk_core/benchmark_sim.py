"""Paired software-only pick/place trials using the Station mock and wrist IBVS."""
from __future__ import annotations

import math
import random
import time

import cv2
import numpy as np

from .runlog import RunLogger
from .station_bridge import MockStationBridge
from .wrist_ibvs import YAW_TOL_RAD, alignment_step

K = np.array([[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]])
PICK_XYZ = (0.27, -0.06, 0.0)
DROP_XYZ = (0.24, -0.15, 0.0)
ST3215_OVERLOAD = 1 << 5
MAX_IBVS_STEPS = 8


def _marker_frame(camera: np.ndarray, target: tuple[float, float, float]) -> np.ndarray:
    # The red destination marker runs along Y, perpendicular to the starting jaw axis.
    points = np.asarray(target) + [[-0.005, -0.018, 0], [-0.005, 0.018, 0],
                                   [0.005, 0.018, 0], [0.005, -0.018, 0]]
    pixels = (points - camera[:3, 3]) @ camera[:3, :3] @ K.T
    frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    cv2.fillConvexPoly(frame, np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32), (0, 30, 220))
    return frame


async def run_trial(bridge: MockStationBridge, mode: str, pair: int, offset: tuple[float, float]) -> dict:
    if mode not in ("baseline", "desk-core"):
        raise ValueError(f"Unknown benchmark mode: {mode}")
    estimate = (DROP_XYZ[0] + offset[0], DROP_XYZ[1] + offset[1])
    faults = set()
    tool_turns = []
    picked = placed = False
    steps = 0
    problem = None

    async def sample_faults():
        faults.update(m.id for m in (await bridge.get_state()).motors if m.error_status & ST3215_OVERLOAD)

    async def pick():
        bridge.set_mock_ee_pose(*PICK_XYZ)
        grip = await bridge.grasp_with_verify()
        await sample_faults()
        return grip["ok"] and grip["held_object"] == "keys"

    async def place():
        nonlocal steps, problem
        xy = estimate
        if mode == "desk-core":
            flange = np.array([[1., 0., 0., xy[0]], [0., 0., 1., xy[1]],
                               [0., -1., 0., 0.15], [0., 0., 0., 1.]])
            mount = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.],
                              [0., -1., 0., 0.], [0., 0., 0., 1.]])
            for steps in range(1, MAX_IBVS_STEPS + 1):
                bridge.set_mock_ee_pose(*flange[:3, 3])
                camera = flange @ mount
                try:
                    feedback = alignment_step(_marker_frame(camera, DROP_XYZ), K, None, camera, flange, DROP_XYZ[2])
                except ValueError as exc:
                    problem = str(exc)
                    return False
                if feedback.error_mm <= 0.99 and abs(feedback.yaw_error_rad) <= YAW_TOL_RAD:
                    xy = flange[:2, 3]
                    break
                flange[:3, 3] = feedback.position
                flange[:3, :3] = feedback.rotation.as_matrix()
            else:
                problem = "IBVS did not converge"
                return False
        bridge.set_mock_ee_pose(*xy, DROP_XYZ[2])
        released = bridge.release_mock_object()
        await sample_faults()
        return released == "keys"

    async def composite():
        success = await pick()
        return success, await place() if success else False

    async def dispatch(tool, call):
        tool_turns.append(tool)
        return await call()

    start = time.perf_counter()
    await sample_faults()
    if mode == "desk-core":
        picked, placed = await dispatch("pick_align_place", composite)
    else:
        picked = await dispatch("pick", pick)
        if picked:
            placed = await dispatch("place", place)
    elapsed = time.perf_counter() - start
    scene = bridge.get_mock_scene_state()
    actual = scene["objects"].get("keys")
    final_xy = [actual["x"], actual["y"]] if placed and actual is not None else None
    return {
        "source": "station-mock", "mode": mode, "pair": pair, "pick_success": picked,
        "cycle_time_s": elapsed, "placement_error_mm": 1000 * math.dist(final_xy, DROP_XYZ[:2]) if final_xy else None,
        "overload_faults": len(faults), "overloaded_motor_ids": sorted(faults),
        "tool_turns": tool_turns, "llm_round_trips": None, "ibvs_frames": steps,
        "target_xy_m": list(DROP_XYZ[:2]), "coarse_xy_m": list(estimate), "placed_xy_m": final_xy,
        "problem": problem,
    }


async def run_sim(logger: RunLogger, pairs: int, seed: int) -> None:
    rng = random.Random(seed)
    for pair in range(1, pairs + 1):
        offset = (rng.uniform(-0.018, 0.018), rng.uniform(-0.018, 0.018))
        modes = ("baseline", "desk-core") if pair % 2 else ("desk-core", "baseline")
        for mode in modes:
            bridge = MockStationBridge(num_joints=8, use_env_scene=False)
            logger.record_trial(await run_trial(bridge, mode, pair, offset))
