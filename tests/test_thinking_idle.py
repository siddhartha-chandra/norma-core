import asyncio
import sys
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import numpy as np
import pytest

from desk_core import mcp_server as server, station_bridge, thinking_idle
from desk_core.ik_mujoco import MuJoCoPlanner, PlanningError
from desk_core.llm_plugins import AgentStepResponse, AgentToolCall, run_agent_command
from desk_core.station_bridge import EStopLatched, LiveStationBridge, PreflightWriteUncertain


@pytest.fixture
def idle_rig(monkeypatch, tmp_path, mock_bridge):
    monkeypatch.setattr(server, "_bridge", mock_bridge)
    monkeypatch.setattr(server, "_thinking", thinking_idle.ThinkingIdle())
    monkeypatch.setattr(server, "_flange_lock", asyncio.Lock())
    monkeypatch.setattr(server, "_obstacles", {})
    monkeypatch.setattr(thinking_idle, "SCAN_LOCK", tmp_path / "scan.lock")
    monkeypatch.setattr(thinking_idle, "START_DELAY_S", 0.005)
    monkeypatch.setattr(thinking_idle, "PERIOD_S", 0.003)
    monkeypatch.setenv("DESK_MOCK_SYNTHETIC", "1")
    return mock_bridge


@pytest.fixture
def live_idle_rig(idle_rig, monkeypatch):
    state = asyncio.run(idle_rig.get_state())
    state.bus_serial = server._calib.data["hardware"]["bus_serial"]
    state.motors[-1].position = state.motors[-1].range_max
    bridge = LiveStationBridge(target_bus=state.bus_serial, follow_motor_rx=True)

    async def get_state():
        bridge.rx_received_at.update({(state.bus_serial, m.id): time.monotonic() for m in state.motors})
        return state

    monkeypatch.setattr(bridge, "get_state", get_state)
    bridge._cam_map = {"top": "top-camera", "wrist": "wrist-camera"}
    bridge._frames.update({key: b"cached jpeg" for key in bridge._cam_map.values()})
    bridge._key_to_qid.update({key: key for key in bridge._cam_map.values()})
    frame_id = 0

    async def fetch_tail_frames(qid, **kwargs):
        nonlocal frame_id
        frame_id += 1
        return [(qid, b"jpeg", frame_id, frame_id.to_bytes(8, "little"))]

    monkeypatch.setattr(bridge, "_fetch_tail_frames", fetch_tail_frames)
    monkeypatch.setattr(bridge, "get_frame", AsyncMock(wraps=bridge.get_frame))
    monkeypatch.setattr(bridge, "link_status", lambda: {"socket_up": True, "resyncing": False, "rx_age_ms": 2})
    monkeypatch.setattr(bridge, "wait_settle", AsyncMock(return_value=True))
    monkeypatch.setattr(server, "_bridge", bridge)
    monkeypatch.setattr(server, "_thinking_observed_bridge", None)
    monkeypatch.setattr(server, "_unlocalized_obstacles", set())
    return bridge, state


def test_live_thinking_needs_a_healthy_observation_and_registered_workspace(live_idle_rig, monkeypatch):
    bridge, state = live_idle_rig
    stop = asyncio.Event()

    async def send(targets, **kwargs):
        stop.set()
        return targets

    targets = AsyncMock(side_effect=send)
    monkeypatch.setattr(bridge, "send_joint_targets", targets)
    monkeypatch.setattr(thinking_idle, "gesture", lambda *_: (7, state.motors[6].position + 2))

    async def run():
        await server.update_scene_obstacle("tray", 0.55, 0.4)
        await server._play_thinking_idle(stop)
        targets.assert_not_awaited()

        await server.observe(views=["top"])
        bridge.get_frame.side_effect = [b"top", RuntimeError("wrist unavailable")]
        await server.observe()
        await server._play_thinking_idle(stop)
        targets.assert_not_awaited()

        bridge.get_frame.side_effect = None
        await server.observe()
        assert {call.args[0] for call in bridge.get_frame.await_args_list if call.kwargs.get("strict_camera")} == {
            "top", "wrist",
        }
        await server.update_scene_obstacle("tray", 0, 0, remove=True)
        await server._play_thinking_idle(stop)
        targets.assert_not_awaited()

        await server.update_scene_obstacle("tray", 0.55, 0.4)
        server._unlocalized_obstacles.add("mug")
        await server._play_thinking_idle(stop)
        targets.assert_not_awaited()

        await server.update_scene_obstacle("mug", 0.55, -0.4)
        await asyncio.wait_for(server._play_thinking_idle(stop), 5)
        targets.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize("cached_view", ["top", "wrist"])
@pytest.mark.parametrize("fetch_fails", [False, True])
def test_live_thinking_preflight_rejects_recent_cached_frame(live_idle_rig, monkeypatch, cached_view, fetch_fails):
    bridge, _ = live_idle_rig
    cached_key = bridge._cam_map[cached_view]
    fetch = bridge._fetch_tail_frames

    async def fetch_with_cached_camera(qid, **kwargs):
        if qid == cached_key:
            if fetch_fails:
                raise RuntimeError("camera read failed")
            return [(qid, b"cached jpeg", 1, b"cached")]
        return await fetch(qid, **kwargs)

    async def run():
        bridge._record_frame_receipt(cached_key, b"cached jpeg", 1, b"cached")
        received_at = bridge.frame_received_at[cached_key]
        monkeypatch.setattr(bridge, "_fetch_tail_frames", fetch_with_cached_camera)
        assert len(await server.observe()) == 3
        assert bridge.frame_received_at[cached_key] == received_at
        assert server._thinking_observed_bridge is None

    asyncio.run(run())


def test_live_thinking_preflight_allows_slow_denoising(live_idle_rig, monkeypatch):
    bridge, _ = live_idle_rig
    denoised = []

    async def fetch_frame_burst(qid, **kwargs):
        return [(qid, b"jpeg", i, i.to_bytes(8, "little")) for i in range(1, 4)]

    def denoise(frames):
        time.sleep(0.12)
        denoised.append(len(frames))
        return len(frames) - 1

    monkeypatch.setattr(bridge, "_fetch_tail_frames", fetch_frame_burst)
    monkeypatch.setattr(station_bridge, "_cleanest_frame_index", denoise)
    assert len(asyncio.run(server.observe())) == 3
    assert denoised == [3, 3]
    assert server._thinking_observed_bridge is bridge


def test_live_thinking_preflight_requires_distinct_camera_feeds(live_idle_rig):
    bridge, _ = live_idle_rig
    bridge._cam_map["wrist"] = bridge._cam_map["top"]

    async def run():
        assert len(await server.observe()) == 3
        assert server._thinking_observed_bridge is None

    asyncio.run(run())


@pytest.mark.parametrize("uncertain_write", [False, True])
def test_live_thinking_abort_requires_new_two_camera_preflight(live_idle_rig, monkeypatch, uncertain_write):
    bridge, state = live_idle_rig

    async def run():
        await server.observe()
        assert server._thinking_observed_bridge is bridge
        await server.update_scene_obstacle("tray", 0.55, 0.4)

        async def send(targets, **kwargs):
            if uncertain_write:
                raise PreflightWriteUncertain("unconfirmed idle write")
            return targets

        async def abort():
            bridge._aborted = True
            bridge._abort_source = "manual"

        monkeypatch.setattr(thinking_idle, "gesture", lambda *_: (7, state.motors[6].position + 2))
        monkeypatch.setattr(bridge, "send_joint_targets", AsyncMock(side_effect=send))
        monkeypatch.setattr(bridge, "abort", AsyncMock(side_effect=abort))
        bridge.wait_settle.return_value = False
        await server._play_thinking_idle(asyncio.Event())
        bridge.abort.assert_awaited_once()
        assert server._thinking_observed_bridge is None

        assert bridge.abort_source == "manual"
        await server.observe(views=["top"])
        assert bridge.abort_source is None
        bridge.send_joint_targets.reset_mock()
        await server._play_thinking_idle(asyncio.Event())
        bridge.send_joint_targets.assert_not_awaited()

        await server.observe()
        assert server._thinking_observed_bridge is bridge

    asyncio.run(run())


@pytest.mark.parametrize("settles", [True, False])
def test_live_motion_handoff_waits_for_idle_settle_or_abort(live_idle_rig, monkeypatch, settles):
    bridge, state = live_idle_rig

    async def run():
        await server.observe()
        await server.update_scene_obstacle("tray", 0.55, 0.4)
        settling, finish_settle, aborting, finish_abort = (asyncio.Event() for _ in range(4))
        calls = []

        async def send(targets, **kwargs):
            if bridge.abort_source is not None:
                raise EStopLatched("idle stalled")
            calls.append(("sent", targets))
            return targets

        async def wait_settle(targets, **kwargs):
            settling.set()
            await finish_settle.wait()
            return settles

        async def abort():
            aborting.set()
            await finish_abort.wait()
            bridge._abort_source = "manual"
            calls.append(("aborted", {}))

        monkeypatch.setattr(bridge, "send_joint_targets", send)
        monkeypatch.setattr(bridge, "wait_settle", wait_settle)
        monkeypatch.setattr(bridge, "abort", abort)
        tick = state.motors[6].position + 2
        monkeypatch.setattr(thinking_idle, "gesture", lambda *_: (7, tick))
        await server.set_thinking_idle(True)
        await asyncio.wait_for(settling.wait(), 5)
        trajectory = asyncio.create_task(server.move_joints({"1": 2030}, wait=False))
        await asyncio.sleep(0)
        assert not trajectory.done()
        assert calls == [("sent", {7: tick})]
        finish_settle.set()

        if settles:
            assert (await trajectory)["applied"] == {1: 2030}
            assert calls == [("sent", {7: tick}), ("sent", {1: 2030})]
        else:
            await asyncio.wait_for(aborting.wait(), 1)
            assert not trajectory.done()
            finish_abort.set()
            with pytest.raises(EStopLatched, match="idle stalled"):
                await trajectory
            assert calls == [("sent", {7: tick}), ("aborted", {})]

    asyncio.run(run())


@pytest.mark.parametrize("example", ["dry-run", "holding"])
def test_planning_does_not_move_if_not_armed_or_if_holding(idle_rig, monkeypatch, example):
    targets = AsyncMock(wraps=idle_rig.send_joint_targets)
    monkeypatch.setattr(idle_rig, "send_joint_targets", targets)

    async def planner(*args, **kwargs):
        await asyncio.sleep(0.06)
        return {"route": "no_motion"}

    monkeypatch.setattr(server, "_plan_command", planner)

    async def run():
        if example == "holding":
            idle_rig.set_mock_ee_pose(0.27, -0.06, 0.04)
            assert (await idle_rig.grasp_with_verify())["held_object"] == "keys"
        assert await server.plan_command("What is here?", animate=example == "holding") == {"route": "no_motion"}
        targets.assert_not_awaited()

    asyncio.run(run())


def test_slow_plan_loops_near_pose_and_stops_before_motion(idle_rig, monkeypatch):
    async def run():
        center = (await idle_rig.get_state()).positions()
        samples, ee_positions = [], []
        looped = asyncio.Event()
        send = idle_rig.send_joint_targets

        async def record(target, max_step):
            applied = await send(target, max_step)
            samples.append((target, applied, max_step))
            ee_positions.append(idle_rig.get_mock_scene_state()["ee_pos"])
            if 8 in {mid for target, _, _ in samples for mid in target} and 7 in target:
                looped.set()
            return applied

        async def planner(*args, **kwargs):
            await looped.wait()
            return {"route": "motion", "steps": [{"tool": "go_home", "args": {}}]}

        monkeypatch.setattr(idle_rig, "send_joint_targets", record)
        monkeypatch.setattr(server, "_plan_command", planner)
        plan = await asyncio.wait_for(server.plan_command("Go home", animate=True), 5)
        assert plan["route"] == "motion"
        assert {mid for target, _, _ in samples for mid in target} == {6, 7, 8}
        assert len({tuple(p.values()) for p in ee_positions}) > 4
        previous = center.copy()
        amplitudes = {mid: abs(amp) for mid, amp in thinking_idle.GESTURES}
        for target, applied, max_step in samples:
            assert applied == target
            for mid, tick in target.items():
                assert abs(tick - center[mid]) <= amplitudes[mid]
                assert abs(tick - previous[mid]) <= max_step == thinking_idle.MAX_STEP_TICKS
            previous.update(target)
        await asyncio.sleep(0.04)
        assert (await idle_rig.get_state()).positions() == previous
        before = len(samples)
        assert (await server.execute_sequence(plan["steps"]))["ok"]
        assert len(samples) > before
        assert samples[-1][0].keys() == set(range(1, 8))
        after = len(samples)
        await asyncio.sleep(0.04)
        assert len(samples) == after

    asyncio.run(run())


def test_trajectory_preempts_a_plan_still_waiting_for_backend(idle_rig, monkeypatch):
    async def run():
        sending, release_write, release_plan = (asyncio.Event() for _ in range(3))
        send = idle_rig.send_joint_targets
        writes = []

        async def record(target, max_step):
            if not writes:
                sending.set()
                await release_write.wait()
            writes.append(target)
            return await send(target, max_step)

        async def planner(*args, **kwargs):
            await release_plan.wait()
            return {"route": "no_motion"}

        monkeypatch.setattr(idle_rig, "send_joint_targets", record)
        monkeypatch.setattr(server, "_plan_command", planner)
        plan = asyncio.create_task(server.plan_command("Think slowly", animate=True))
        await asyncio.wait_for(sending.wait(), 5)
        trajectory = asyncio.create_task(server.move_joints({"1": 2030}))
        await asyncio.sleep(0)
        assert not trajectory.done()
        release_write.set()
        assert (await trajectory)["applied"] == {1: 2030}
        await asyncio.sleep(0.04)
        assert len(writes) == 2
        assert writes[1] == {1: 2030}
        release_plan.set()
        await plan

    asyncio.run(run())


def test_overhead_scan_preempts_idle_until_detection_finishes(idle_rig, monkeypatch):
    async def run():
        scanned, release_scan, moved = (asyncio.Event() for _ in range(3))
        send = idle_rig.send_joint_targets
        writes = []

        async def record(target, max_step):
            writes.append(target)
            moved.set()
            return await send(target, max_step)

        async def detect(*args, **kwargs):
            scanned.set()
            await release_scan.wait()
            return []

        monkeypatch.setattr(idle_rig, "send_joint_targets", record)
        monkeypatch.setattr(server, "localize_frame_3d", detect)

        lease = (await server.set_thinking_idle(True))["lease"]
        await asyncio.wait_for(moved.wait(), 5)
        scan = asyncio.create_task(server.localize_3d(camera="top"))
        await asyncio.wait_for(scanned.wait(), 0.5)
        before = len(writes)
        moved.clear()
        frame = await idle_rig.get_frame("top")
        await asyncio.sleep(0.04)
        assert len(writes) == before
        assert await idle_rig.get_frame("top") == frame
        release_scan.set()
        assert not (await scan)["stale_frame"]
        await asyncio.wait_for(moved.wait(), 1)
        await server.set_thinking_idle(False, lease)

    asyncio.run(run())


def test_standalone_scan_and_arm_process_share_interlock(idle_rig):
    async def run():
        async with thinking_idle.overhead_scan():
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-c",
                "import sys; from pathlib import Path; from desk_core import thinking_idle as i;"
                "i.SCAN_LOCK = Path(sys.argv[1]);"
                "exec('with i.idle_window() as clear: print(clear)')",
                str(thinking_idle.SCAN_LOCK), stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await child.communicate()
            assert child.returncode == 0
            assert stdout == b"False\n"
        with thinking_idle.idle_window() as clear:
            assert clear

    asyncio.run(run())


def test_gesture_clamps_at_limits_and_returns_to_center():
    ranges = {6: (0, 200), 7: (0, 200), 8: (0, 200)}
    center = {6: 3, 7: 200, 8: 5}
    for sample in range(3 * thinking_idle.PULSE_TICKS):
        mid, tick = thinking_idle.gesture(sample, center, ranges)
        assert ranges[mid][0] <= tick <= ranges[mid][1]
        if (sample + 1) % thinking_idle.PULSE_TICKS == 0:
            assert tick == center[mid]
    assert thinking_idle.gesture(9, center, ranges) == (7, 156)


def test_thinking_jaw_pose_matches_mujoco_fixed_geometry(idle_rig):
    state = asyncio.run(idle_rig.get_state())
    q = np.asarray(server._calib.ticks_to_rad(state.motors))
    planner = server._mujoco_planner(state, [], 0.6)
    planner.flange_pose(q)
    bodies = ["Gripper_Gear_v1_1", "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1"]
    open_positions = [planner.data.body(name).xpos.copy() for name in bodies[1:]]
    fraction = (state.motors[-1].range_max - state.motors[-1].range_min - 18) / (
        state.motors[-1].range_max - state.motors[-1].range_min
    )
    fixed = server._mujoco_planner(state, [], 0.6, fraction)
    fixed.flange_pose(q)
    planner.set_gripper_open_fraction(fraction)
    planner.flange_pose(q)
    for name in bodies:
        np.testing.assert_allclose(planner.data.body(name).xpos, fixed.data.body(name).xpos)
        np.testing.assert_allclose(planner.data.body(name).xmat, fixed.data.body(name).xmat)
    for name, position in zip(bodies[1:], open_positions):
        assert np.linalg.norm(planner.data.body(name).xpos - position) > 0.0002


def test_thinking_rejects_collision_at_an_intermediate_jaw_tick(idle_rig, monkeypatch):
    async def run():
        gripper = (await idle_rig.get_state()).motors[-1]
        span = gripper.range_max - gripper.range_min
        center = gripper.position
        checked = []
        send = AsyncMock(wraps=idle_rig.send_joint_targets)
        validate = MuJoCoPlanner.validate_segment

        def reject_intermediate(planner, start, goal):
            jaw_tick = round(gripper.range_min + planner._gripper_open_fraction * span)
            checked.append(jaw_tick)
            if jaw_tick == center - 4:
                raise PlanningError("Collision at intermediate jaw position")
            return validate(planner, start, goal)

        monkeypatch.setattr(idle_rig, "send_joint_targets", send)
        monkeypatch.setattr(MuJoCoPlanner, "validate_segment", reject_intermediate)
        monkeypatch.setattr(thinking_idle, "gesture", lambda *_: (8, center - 8))
        await server._play_thinking_idle(asyncio.Event())
        assert checked == list(range(center - 8, center - 3))
        send.assert_not_awaited()

    asyncio.run(run())


def test_model_wait_stops_before_dispatching_model_tools(tmp_path):
    from desk_core.llm_plugins import SecureKeyStore

    calls = []

    async def images():
        calls.append("images")
        return []

    @asynccontextmanager
    async def wait():
        calls.append("start")
        try:
            yield
        finally:
            calls.append("stop")

    def model(*args):
        calls.append("model")
        return AgentStepResponse(tool_calls=[AgentToolCall(tool="go_home", args={})], done=True)

    async def tool(name, args):
        calls.append(name)
        return {"ok": True}

    result = asyncio.run(run_agent_command(
        "Home", "claude", "claude-fable-5-2", SecureKeyStore(tmp_path / "keys.json"),
        images, "", tool, step_fn=model, model_wait=wait,
    ))
    assert result["reply"] == "Done."
    assert calls == ["images", "start", "model", "stop", "go_home"]
