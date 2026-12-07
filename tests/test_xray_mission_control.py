"""Mission Control X-Ray reads the scene and plan from the MCP process that owns them (issue #41)."""
import asyncio
import os
import socket
import sys

import cv2
import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from desk_core import dashboard
from desk_core import mcp_server as srv
from desk_core.dashboard import api_frame
from desk_core.interfaces import SceneObstacle
from desk_core.station_bridge import MockStationBridge

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _red_green_pixels(jpeg: bytes, raw: bytes) -> tuple[int, int]:
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR).astype(int)
    original = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR).astype(int)
    changed = np.max(abs(image - original), axis=2) > 55
    blue, green, red = image.transpose(2, 0, 1)
    return (int(np.count_nonzero(changed & (red > green + 90) & (red > blue + 90))),
            int(np.count_nonzero(changed & (green > red + 90) & (green > blue + 90))))


@pytest.fixture
def dashboard_process(monkeypatch):
    """The dashboard's own copy of mcp_server state: a bridge but no scene or plan."""
    monkeypatch.setenv("DESK_MOCK", "1")
    monkeypatch.setenv("DESK_MOCK_HEADING_OUT", "1")
    monkeypatch.delenv("DASHBOARD_TOKEN", raising=False)
    bridge = MockStationBridge()
    monkeypatch.setattr(srv, "_bridge", bridge)
    monkeypatch.setattr(srv, "_obstacles", {})
    monkeypatch.setattr(srv, "_overlay_path", ())
    return bridge


def test_dashboard_draws_heading_out_plan_held_by_separate_mcp_process(dashboard_process, monkeypatch):
    port = _free_port()
    monkeypatch.setenv("DESK_XRAY_PORT", str(port))
    env = {**os.environ, "DESK_MOCK": "1", "DESK_MOCK_HEADING_OUT": "1", "DESK_NO_DOTENV": "1",
           "DESK_RUNLOG": "0", "DESK_XRAY_PORT": str(port)}
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    transport = StdioTransport(sys.executable, ["-m", "desk_core.mcp_server"], env=env, cwd=REPO, keep_alive=False)

    async def run():
        raw = await dashboard_process.get_frame("top")
        async with Client(transport, timeout=120) as client:
            before = await api_frame("top", show_overlay=True)
            assert before.headers["X-Desk-Xray"] == "none"
            assert before.body == raw

            preview = await client.call_tool("heading_out", {})
            assert preview.data["ok"], preview.data
            assert not srv._obstacles and not srv._overlay_path

            shown = await api_frame("top", show_overlay=True)
            assert shown.headers["X-Desk-Xray"] == "plan-owner"
            red, green = _red_green_pixels(shown.body, raw)
            assert red > 100 and green > 100
            plain = await api_frame("top")
            assert plain.body == raw and "X-Desk-Xray" not in plain.headers

        gone = await api_frame("top", show_overlay=True)
        assert gone.headers["X-Desk-Xray"] == "none" and gone.body == raw

    asyncio.run(run())


def test_dashboard_ignores_plan_owner_for_another_station(dashboard_process, monkeypatch):
    monkeypatch.setattr(dashboard, "_fetch_plan_owner_frame", lambda port: (200, "live:10.0.0.9:8888:bus", b"stale"))
    response = asyncio.run(api_frame("top", show_overlay=True))
    assert response.headers["X-Desk-Xray"] == "none"
    assert response.body != b"stale"


def test_dashboard_uses_plan_owner_frame_for_its_station(dashboard_process, monkeypatch):
    raw = asyncio.run(dashboard_process.get_frame("top"))
    monkeypatch.setattr(dashboard, "_fetch_plan_owner_frame", lambda port: (200, "mock", raw))
    response = asyncio.run(api_frame("top", show_overlay=True))
    assert response.headers["X-Desk-Xray"] == "plan-owner"
    monkeypatch.setenv("DESK_XRAY_PORT", "0")
    assert asyncio.run(api_frame("top", show_overlay=True)).headers["X-Desk-Xray"] == "none"


def test_xray_endpoint_serves_only_a_held_scene_with_station_scope(dashboard_process, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from desk_core.xray import STATION_SCOPE_HEADER, XRAY_PATH

    client = TestClient(Starlette(routes=[Route(XRAY_PATH, srv._xray_frame_response)]))
    empty = client.get(XRAY_PATH)
    assert empty.status_code == 204 and empty.headers[STATION_SCOPE_HEADER] == "mock"

    monkeypatch.setitem(srv._obstacles, "mug", SceneObstacle("mug", x=0.0, y=0.21, z=0.05))
    held = client.get(XRAY_PATH)
    assert held.status_code == 200 and held.headers["content-type"] == "image/jpeg"

    monkeypatch.setenv("DASHBOARD_TOKEN", "secret-token")
    assert client.get(XRAY_PATH).status_code == 401
    assert client.get(XRAY_PATH, headers={"x-dashboard-token": "secret-token"}).status_code == 200


def test_xray_socket_allows_quick_restart_on_same_port():
    first = srv._bind_xray_socket(0)
    assert first is not None
    try:
        assert first.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR)
        assert srv._bind_xray_socket(first.getsockname()[1]) is None
    finally:
        first.close()
