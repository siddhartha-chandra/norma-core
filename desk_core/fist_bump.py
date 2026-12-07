"""Collision-checked fist bump for synthetic Station mock, not a hardware force controller."""

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .calib_store import CalibrationStore
from .heading_out import MOCK_TCP_DROP_M
from .ik_mujoco import MuJoCoPlanner, PlanningError
from .station_bridge import DEFAULT_MAX_STEP, GRIPPER_OPEN_TOL_TICKS, MockStationBridge, MotorState, RobotState

BUMP_SPOT = (0.15, 0.18, 0.16)  # Synthetic TCP: base-frame XY, Z above the table.
PUSH_DISTANCE_M = 0.02
PUSH_SPEED_M_S = 0.02
BUMP_RADIUS_M = 0.004
POLL_S = 0.02
WAIT_FOR_BUMP_S = 0.5
LOAD_SPIKE = 100
LOAD_LIMIT = 300


def load_limit_reached(loads: dict[int, int], baseline: dict[int, int]) -> bool:
    return any(load >= LOAD_LIMIT or load - baseline[mid] >= LOAD_SPIKE for mid, load in loads.items())


async def celebrate(
    bridge: MockStationBridge,
    make_planner: Callable[[RobotState, float], MuJoCoPlanner],
    calib: CalibrationStore,
    quantize: Callable[[np.ndarray, list[MotorState]], np.ndarray],
    scene_unchanged: Callable[[], bool],
) -> dict:
    """Move only on healthy telemetry; a load spike consumes the push immediately."""
    if not isinstance(bridge, MockStationBridge):
        raise PlanningError("Fist bump is only enabled in Station mock")
    initial = await bridge.get_state()
    initial = replace(initial, motors=[replace(motor) for motor in initial.motors])
    expected = initial.positions()
    motors = initial.motors
    gripper = motors[-1]
    grip_id, close_ticks, open_ticks = gripper.id, gripper.range_min, gripper.range_max
    tcp = bridge.get_mock_scene_state()["ee_pos"]
    position = (tcp["x"], tcp["y"], tcp["z"])
    started = False

    async def sample():
        state = await bridge.get_state()
        if (bridge.abort_source is not None or not state.torque_enabled
                or state.bus_serial != initial.bus_serial or state.positions() != expected
                or not scene_unchanged()
                or any(m.error_status or m.load is None for m in state.motors)):
            raise PlanningError("Station mock telemetry or scene changed during fist bump")
        return {m.id: abs(m.load) for m in state.motors}

    async def send(command, step=DEFAULT_MAX_STEP):
        nonlocal started
        started = True
        if await bridge.send_joint_targets(command, max_step=step) != command:
            raise PlanningError("Station mock did not apply the preflighted fist bump command")
        expected.update(command)

    def preflight():
        if abs(gripper.position - open_ticks) > GRIPPER_OPEN_TOL_TICKS:
            raise PlanningError("Fist bump must start with an open gripper")
        open_fraction = gripper.to_norm()
        opened = make_planner(initial, open_fraction)
        closed = make_planner(initial, 0.0)
        start = np.asarray(calib.ticks_to_rad(motors))
        offset = np.array([0.0, 0.0, calib.z_table() + MOCK_TCP_DROP_M])
        _, rotation = opened.flange_pose(start)
        spot = np.asarray(BUMP_SPOT) + offset
        staging = spot - [PUSH_DISTANCE_M, 0, 0]
        goal = opened.solve_ik(staging, rotation.as_quat(), start)
        def round_ticks(q):
            return quantize(q, motors)

        approach = opened.plan_trajectory(start, goal, round_ticks).waypoints
        staging, rotation = closed.flange_pose(approach[-1])
        push = closed.plan_cartesian_segment(
            approach[-1], staging, spot, rotation, np.zeros(3), quantize=round_ticks, sequential=False,
        ).waypoints
        # Check the jaw sweep at staging and at every waypoint where the contact can open it.
        jaw_poses = [push[0], *(q for q in push[1:] if math.dist(closed.flange_pose(q)[0], spot) <= BUMP_RADIUS_M)]
        for fraction in (0.25, 0.5, 0.75, 1.0):
            jaw_model = opened if fraction == open_fraction else make_planner(initial, fraction)
            for q in jaw_poses:
                jaw_model.validate_segment(q, q)
        if math.dist(closed.flange_pose(push[-1])[0], spot) > BUMP_RADIUS_M:
            raise PlanningError("Fist bump push cannot reach the bump spot")

        def commands(path, model):
            return [(calib.rad_to_ticks(q.tolist(), motors), tuple(model.flange_pose(q)[0] - offset))
                    for q in path[1:]]

        return commands(approach, opened), commands(push, closed)

    try:
        approach, push = await asyncio.to_thread(preflight)
        baseline = await sample()

        async def contact(in_push: bool):
            loads = await sample()
            if not load_limit_reached(loads, baseline):
                return None
            detected = time.monotonic()
            if not in_push or math.dist(position, BUMP_SPOT) > BUMP_RADIUS_M:
                await bridge.abort(source="fist_bump_load")
                return {"status": "obstructed", "position": position, "peak_load": max(loads.values())}
            await send({grip_id: open_ticks}, open_ticks - close_ticks)
            return {"status": "bumped", "position": position, "peak_load": max(loads.values()),
                    "jaw_open_delay_ms": (time.monotonic() - detected) * 1000}

        async def move(path, in_push):
            nonlocal position
            for command, target in path:
                await asyncio.sleep(max(POLL_S, math.dist(position, target) / PUSH_SPEED_M_S) if in_push else 0)
                stopped = await contact(in_push)
                if stopped is not None:
                    return stopped
                await send(command)
                position = target
                bridge.set_mock_ee_pose(*position)
                stopped = await contact(in_push)
                if stopped is not None:
                    return stopped
            return None

        stopped = await contact(False) or await move(approach, False)
        if stopped is not None:
            return stopped
        await send({grip_id: close_ticks}, open_ticks - close_ticks)
        stopped = await move(push, True)
        deadline = time.monotonic() + WAIT_FOR_BUMP_S
        while stopped is None and time.monotonic() < deadline:
            await asyncio.sleep(POLL_S)
            stopped = await contact(True)
        return stopped or {"status": "timed_out", "position": position}
    except (PlanningError, RuntimeError, asyncio.CancelledError):
        if started:
            await bridge.abort(source="fist_bump_interrupted")
        raise
