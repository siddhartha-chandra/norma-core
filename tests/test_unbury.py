"""Unbury through the actual MCP command route and Station mock with MuJoCo preflight."""
import asyncio
import math
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from desk_core.fist_bump import BUMP_RADIUS_M, BUMP_SPOT


@pytest.mark.parametrize("count", [0, 1, 2])
def test_where_are_my_keys_parks_exposed_covers_then_fetches(tmp_path, count):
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
            await call(session, "mock_add_object", name=cover, shape=cover, x=keys["x"], y=keys["y"],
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

    async def connect():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await run(session)

    asyncio.run(connect())
