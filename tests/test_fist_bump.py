import asyncio

import pytest

from desk_core import fist_bump, mcp_server as srv
from desk_core.fist_bump import LOAD_LIMIT, LOAD_SPIKE, load_limit_reached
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
