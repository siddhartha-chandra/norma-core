import asyncio

import pytest

from desk_core import fist_bump, mcp_server as srv
from desk_core.fist_bump import LOAD_LIMIT, LOAD_SPIKE, load_limit_reached
from desk_core.heading_out import STACK_CLEARANCE_M
from desk_core.interfaces import SceneObstacle
from desk_core.station_bridge import MockStationBridge


@pytest.mark.parametrize(("baseline", "sample", "reached"), [
    (0, LOAD_SPIKE - 1, False),
    (0, LOAD_SPIKE, True),
    (LOAD_LIMIT - 1, LOAD_LIMIT - 1, False),
    (LOAD_LIMIT - 1, LOAD_LIMIT, True),
    (LOAD_LIMIT, LOAD_LIMIT, True),
])
def test_load_guard_stops_on_either_spike_or_absolute_limit(baseline, sample, reached):
    assert load_limit_reached({1: 0, 2: sample}, {1: 0, 2: baseline}) is reached


def test_celebration_keeps_registered_and_mock_geometry_with_the_same_name(monkeypatch):
    bridge = MockStationBridge()
    bridge.add_mock_object("same_name", 0.3, 0.2)
    registered = SceneObstacle("same_name", x=0.15, y=0.18, z=0.2)
    monkeypatch.setattr(srv, "_obstacles", {registered.name: registered})
    real_planner = srv._mujoco_planner

    def make_planner(state, obstacles, torque_limit, fraction):
        matching = [obstacle for obstacle in obstacles if obstacle.name == registered.name]
        assert len(matching) == 2 and registered in matching
        assert any(obstacle.x == 0.3 and obstacle.y == 0.2 for obstacle in matching)
        return real_planner(state, obstacles, torque_limit, fraction)

    async def preflight(bridge, make_planner, *_):
        make_planner(await bridge.get_state(), 1.0)
        return {"status": "preflighted"}

    monkeypatch.setattr(srv, "_mujoco_planner", make_planner)
    monkeypatch.setattr(fist_bump, "celebrate", preflight)
    assert asyncio.run(srv._celebrate_mock_find(bridge)) == {"status": "preflighted"}


@pytest.mark.parametrize(("short_of_open", "expected"), [(25, "bumped"), (26, "stopped")])
def test_celebration_respects_gripper_open_tolerance(monkeypatch, short_of_open, expected):
    monkeypatch.setenv("DESK_MOCK_HEADING_OUT", "1")
    monkeypatch.delenv("DESK_MOCK_HIVE_SEED", raising=False)
    bridge = MockStationBridge()
    monkeypatch.setattr(srv, "_bridge", bridge)
    monkeypatch.setattr(srv, "_obstacles", {})

    async def run():
        scene = bridge.get_mock_scene_state()
        tray = scene["objects"]["departure_tray"]
        z = tray["z"] + bridge._obj_height("departure_tray", tray) + STACK_CLEARANCE_M
        await srv._unbury_mock_transfer(bridge, scene, "keys", [(tray["x"], tray["y"], z)])
        gripper = (await bridge.get_state()).motors[-1]
        await bridge.send_joint_targets({gripper.id: gripper.range_max - short_of_open})
        start = (await bridge.get_state()).positions()
        await srv.mock_set_fist_bump_contact("fist")

        celebration = await srv._celebrate_mock_find(bridge)
        assert celebration["status"] == expected, celebration
        state = await bridge.get_state()
        if expected == "bumped":
            assert state.positions()[gripper.id] == gripper.range_max
        else:
            assert celebration["reason"] == "Fist bump must start with an open gripper"
            assert state.positions() == start

    asyncio.run(run())
