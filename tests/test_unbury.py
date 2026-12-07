"""Unbury through the actual MCP command route and Station mock with MuJoCo preflight."""
import asyncio
import math
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from desk_core import mcp_server as srv
from desk_core.fist_bump import BUMP_RADIUS_M, BUMP_SPOT
from desk_core.sightings import SightingsStore
from desk_core.station_bridge import MockStationBridge


@pytest.mark.parametrize("mode", ["live", "mock_with_camera_override"])
def test_keys_question_remains_non_motion_without_synthetic_mock(monkeypatch, mode):
    if mode == "live":
        monkeypatch.setattr(srv, "_bridge", None)
        monkeypatch.setenv("STATION_HOST", "station.invalid")
        monkeypatch.delenv("DESK_MOCK", raising=False)
    else:
        bridge = MockStationBridge()
        bridge.set_frame_override("top", b"non-synthetic camera")
        monkeypatch.setattr(srv, "_bridge", bridge)

    assert asyncio.run(srv.plan_command("Where are my keys?")) == {"route": "no_motion"}


@pytest.fixture
def heading_out_mock(monkeypatch, tmp_path):
    monkeypatch.setenv("DESK_MOCK_HEADING_OUT", "1")
    monkeypatch.delenv("DESK_MOCK_HIVE_SEED", raising=False)
    bridge = MockStationBridge()
    monkeypatch.setattr(srv, "_bridge", bridge)
    monkeypatch.setattr(srv, "_obstacles", {})
    monkeypatch.setattr(srv, "_unlocalized_obstacles", set())
    monkeypatch.setattr(srv, "_overlay_path", ())
    monkeypatch.setattr(srv, "_sightings", SightingsStore(db_path=tmp_path / "sightings.db", normfs_enabled=False))
    return bridge


def test_preview_ignores_a_low_neighbor_that_does_not_hide_keys(heading_out_mock):
    bridge = heading_out_mock

    async def run():
        keys = bridge.get_mock_scene_state()["objects"]["keys"]
        await srv.mock_scan_sightings()
        bridge.add_mock_object("low_neighbor", keys["x"] - 0.04, keys["y"], 0.01,
                               shape="mobile_phone", radius_m=0.024)
        assert bridge.get_mock_riders("keys") == []
        bridge.add_mock_object("wallet", keys["x"] + 0.03, keys["y"], 0.045,
                               shape="wallet", radius_m=0.024)
        assert bridge.get_mock_riders("keys") == ["wallet"]
        scan = await srv.mock_scan_sightings()
        assert {"low_neighbor", "wallet"} <= set(scan["visible"])
        assert "keys" not in scan["visible"]

        preview = await srv.unbury_and_fetch()
        assert preview["ok"] and preview["next"]["object"] == "wallet", preview

    asyncio.run(run())


def test_preview_recognizes_cover_exactly_at_mock_height_cutoff(monkeypatch, heading_out_mock):
    monkeypatch.setattr(srv._calib, "z_table", lambda: 0.00237)
    bridge = heading_out_mock

    async def run():
        bridge.add_mock_object("keys", -0.09, 0.18, 0.0087, radius_m=0.018)
        await srv.mock_scan_sightings()
        bridge.add_mock_object("wallet", -0.09, 0.18, 0.0312, shape="wallet", radius_m=0.024)
        assert bridge.get_mock_riders("keys") == ["wallet"]
        await srv.mock_scan_sightings()

        preview = await srv.unbury_and_fetch()
        assert preview["ok"] and preview["next"]["object"] == "wallet", preview

    asyncio.run(run())


def test_removed_target_does_not_trigger_parking_even_with_matching_history(heading_out_mock):
    bridge = heading_out_mock

    async def run():
        bridge.add_mock_object("wallet", -0.09, 0.11, shape="wallet")
        await srv.mock_scan_sightings()
        assert (await srv.last_seen("wallet"))["found"]
        await srv.mock_reset_scene()
        bridge.add_mock_object("phone", -0.09, 0.11, 0.01, shape="mobile_phone")
        assert "phone" in (await srv.mock_scan_sightings())["visible"]
        assert (await srv.last_seen("wallet"))["time"] < (await srv.last_seen("phone"))["time"]
        scene = bridge.get_mock_scene_state()
        ticks = (await bridge.get_state()).positions()
        for execute in (False, True):
            report = await srv.unbury_and_fetch(target="wallet", execute=execute)
            assert not report["ok"] and not report["executed"]
            assert report["problems"] == ["Target is not present in the mock scene"]
        assert bridge.get_mock_scene_state() == scene
        assert (await bridge.get_state()).positions() == ticks

    asyncio.run(run())


@pytest.mark.parametrize("count,x_offset", [(0, 0), (1, 0), (2, 0), (1, -0.03)])
def test_where_are_my_keys_parks_exposed_covers_then_fetches(tmp_path, count, x_offset):
    env = {
        **os.environ,
        "DESK_MOCK": "1",
        "DESK_MOCK_HEADING_OUT": "1",
        "DESK_NO_DOTENV": "1",
        "DESK_RUNLOG": "0",
        "DESK_SIGHTINGS_NORMFS": "0",
        "DESK_SIGHTINGS_DB": str(tmp_path / "sightings.db"),
    }
    env.pop("DESK_MOCK_HIVE_SEED", None)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "desk_core.mcp_server"],
        cwd=str(Path(__file__).resolve().parents[1]), env=env,
    )

    async def call(session, tool, **args):
        result = await session.call_tool(tool, args)
        assert not result.is_error, result
        return result.structured_content

    async def run(session):
        await session.initialize()
        initial = await call(session, "mock_scene_state")
        keys = initial["objects"]["keys"]
        assert "keys" in (await call(session, "mock_scan_sightings"))["visible"]
        remembered = await call(session, "last_seen", label="keys")
        covers = ["wallet", "mobile_phone"][:count]
        for i, cover in enumerate(covers):
            await call(session, "mock_add_object", name=cover, shape=cover, x=keys["x"] + x_offset, y=keys["y"],
                       z=0.045 + i * 0.025, radius_m=0.024)
            before = await call(session, "mock_scene_state")
            missing = await call(session, "unbury_and_fetch", execute=True)
            assert not missing["ok"] and not missing["executed"]
            assert "celebration" not in missing
            assert "No visible cover matches" in missing["problems"][0]
            assert await call(session, "mock_scene_state") == before
            scan = await call(session, "mock_scan_sightings")
            assert cover in scan["visible"]
            assert "keys" not in scan["visible"]
            assert await call(session, "last_seen", label="keys") == remembered

        before = await call(session, "mock_scene_state")
        preview = await call(session, "unbury_and_fetch")
        assert preview["ok"] and not preview["executed"], preview
        assert "celebration" not in preview
        assert preview["next"]["object"] == (covers[-1] if covers else "keys")
        assert await call(session, "mock_scene_state") == before

        plan = await call(session, "plan_command", command="Where are my keys?")
        assert plan["template"] == "unbury_and_fetch"
        contact = ("none", "fist", "obstacle")[count]
        assert (await call(session, "mock_set_fist_bump_contact", contact=contact))["ok"]
        sequence = await call(session, "execute_sequence", steps=plan["steps"])
        report = sequence["trace"][0]["result"]
        assert sequence["ok"], report
        assert report["executed"] and report["fetched"] == "keys"
        assert report["parked"] == covers[::-1]
        final = await call(session, "mock_scene_state")
        celebration = report["celebration"]
        assert celebration["status"] == ("timed_out", "bumped", "obstructed")[count], celebration
        assert list(final["ee_pos"].values()) == pytest.approx(celebration["position"], abs=0.0001)
        motors = (await call(session, "get_state"))["motors"]
        gripper = next(m for m in motors if m["id"] == 8)
        assert gripper["position"] == gripper["range_max" if contact == "fist" else "range_min"]
        if contact == "fist":
            assert celebration["jaw_open_delay_ms"] < 100
        if contact == "obstacle":
            assert BUMP_SPOT[0] - 0.014 < final["ee_pos"]["x"] < BUMP_SPOT[0] - BUMP_RADIUS_M
            assert "jaw_open_delay_ms" not in celebration
            still_stopped = await call(session, "unbury_and_fetch", execute=True)
            assert not still_stopped["executed"] and "celebration" not in still_stopped
            assert await call(session, "mock_scene_state") == final
        else:
            assert math.dist(celebration["position"], BUMP_SPOT) < BUMP_RADIUS_M
        assert final["held_object"] is None
        assert final["objects"]["mug"] == initial["objects"]["mug"]
        tray = final["objects"]["departure_tray"]
        for axis in ("x", "y"):
            assert final["objects"]["keys"][axis] == pytest.approx(tray[axis], abs=0.002)
        for cover in covers:
            assert final["objects"][cover]["y"] != pytest.approx(keys["y"], abs=0.002)
            assert final["objects"][cover]["z"] == pytest.approx(0, abs=0.002)
        if count == 2:
            assert final["objects"][covers[0]]["x"] != pytest.approx(final["objects"][covers[1]]["x"], abs=0.002)
        if count == 0:
            motors = (await call(session, "get_state"))["motors"]
            repeated = await call(session, "execute_sequence", steps=plan["steps"])
            again = repeated["trace"][0]["result"]
            assert repeated["ok"] and again["fetched"] == "keys", again
            assert not again["executed"]
            assert "celebration" not in again
            assert await call(session, "mock_scene_state") == final
            assert (await call(session, "get_state"))["motors"] == motors

    async def connect():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await run(session)

    asyncio.run(connect())
