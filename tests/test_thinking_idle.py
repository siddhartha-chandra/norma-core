import asyncio
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from desk_core import mcp_server as server, thinking_idle
from desk_core.llm_plugins import AgentStepResponse, AgentToolCall, run_agent_command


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
