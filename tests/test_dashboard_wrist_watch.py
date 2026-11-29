"""Dashboard wrist watch latch: arm motion makes a wrist watch stale until Localize + Arm Watch."""
import asyncio

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from desk_core import dashboard
from desk_core import mcp_server as srv


def _reset_watch_state() -> None:
    dashboard._armed_camera = "top"
    dashboard._armed_positions = None
    dashboard._armed_detection = None
    dashboard._detection_positions = None
    dashboard._last_detection = None
    dashboard._wrist_watch_stale = False
    dashboard._detection_stale = False
    srv._robo_jev.clear_watch()
    srv._robo_jev.interruption = None


@pytest.fixture(autouse=True)
def _mock_bridge_only(monkeypatch):
    """Never reach a live Station: these tests drive Check Reflex, which can abort the arm."""
    monkeypatch.setenv("DESK_MOCK", "1")
    monkeypatch.setenv("STATION_HOST", "")
    monkeypatch.setattr(srv, "_bridge", None)
    yield


@pytest.fixture(autouse=True)
def _clean_watch_state():
    """Watches and mock frame overrides must not leak into other test modules."""
    _reset_watch_state()
    yield
    _reset_watch_state()
    if srv._bridge is not None and hasattr(srv._bridge, "set_frame_override"):
        srv._bridge.set_frame_override("top", None)
        srv._bridge.set_frame_override("wrist", None)


def _arm_wrist_watch(client: TestClient) -> None:
    assert client.post("/api/localize", json={"query": "mug", "camera": "wrist", "use_gemini": False}).status_code == 200
    dashboard._last_detection = {**dashboard._last_detection, "found": True, "pixel": [320.0, 240.0],
                                 "depth_m": 0.3, "camera": "wrist"}
    assert client.post("/api/robo_jev/arm").status_code == 200


def test_wrist_watch_latches_stale_until_relocalized():
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)
    armed = dict(dashboard._armed_positions)

    dashboard._armed_positions = {mid: pos + 100 for mid, pos in armed.items()}
    assert client.post("/api/robo_jev/check").json()["reason"] == "wrist_moved_relocalize"
    assert client.get("/api/telemetry").json()["robo_jev"]["reason"] == "wrist_moved_relocalize"

    dashboard._armed_positions = armed
    assert client.post("/api/robo_jev/check").json()["reason"] == "wrist_moved_relocalize"
    assert client.post("/api/robo_jev/arm").status_code == 409

    _arm_wrist_watch(client)
    assert client.post("/api/robo_jev/check").json()["reason"] != "wrist_moved_relocalize"


def test_arm_watch_refuses_wrist_detection_after_arm_motion():
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)
    dashboard._detection_positions = {mid: pos + 100 for mid, pos in dashboard._detection_positions.items()}
    res = client.post("/api/robo_jev/arm")
    assert res.status_code == 409
    assert "Localize" in res.json()["detail"]


def test_jaw_motion_does_not_stale_wrist_watch():
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)
    jaw_id = max(dashboard._armed_positions) + 1
    dashboard._armed_positions = {**dashboard._armed_positions, jaw_id: -10_000}
    assert client.post("/api/robo_jev/check").json()["reason"] != "wrist_moved_relocalize"


def _synthetic_top(cx: int) -> bytes:
    img = np.full((240, 320, 3), 225, dtype=np.uint8)
    cv2.rectangle(img, (cx - 14, 104), (cx + 14, 132), (200, 70, 20), -1)
    cv2.circle(img, (cx, 115), 5, (255, 255, 255), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_fresh_detection_arms_after_old_wrist_watch_invalidated():
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)
    # Arm moves to pose B: the watch armed at pose A no longer matches the live pose.
    dashboard._armed_positions = {mid: pos + 100 for mid, pos in dashboard._armed_positions.items()}
    # Fresh localize at pose B BEFORE Check Reflex invalidates the old watch.
    assert client.post("/api/localize", json={"query": "mug", "camera": "wrist", "use_gemini": False}).status_code == 200
    dashboard._last_detection = {**dashboard._last_detection, "found": True, "pixel": [320.0, 240.0],
                                 "depth_m": 0.3, "camera": "wrist"}
    assert client.post("/api/robo_jev/check").json()["reason"] == "wrist_moved_relocalize"
    assert "wrist" not in srv._robo_jev.watches
    # The detection at pose B is fresh (no motion since); the old watch's staleness must not block it.
    assert client.post("/api/robo_jev/arm").status_code == 200
    # Nor may it carry over to the new watch: with no further motion Check Reflex keeps it armed.
    assert client.post("/api/robo_jev/check").json()["reason"] != "wrist_moved_relocalize"
    assert "wrist" in srv._robo_jev.watches
    assert dashboard._detection_stale is False


def test_stale_source_detection_still_refused_until_relocalized():
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)
    dashboard._armed_positions = {mid: pos + 100 for mid, pos in dashboard._armed_positions.items()}
    assert client.post("/api/robo_jev/check").json()["reason"] == "wrist_moved_relocalize"
    # No new Localize: the detection that supplied the invalidated watch stays stale.
    # Its recorded pose still matches the live pose, so only the staleness latch can refuse it.
    res = client.post("/api/robo_jev/arm")
    assert res.status_code == 409
    assert "Localize" in res.json()["detail"]
    _arm_wrist_watch(client)


def test_guarded_recover_checks_remaining_top_watch_after_wrist_invalidated(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(dashboard.app)
    bridge = asyncio.run(srv._get_bridge())
    bridge.set_frame_override("top", _synthetic_top(150))

    # Arm BOTH watches on the same target: top first, then wrist (the selected camera).
    assert client.post("/api/localize", json={"query": "mug", "camera": "top", "use_gemini": False}).status_code == 200
    dashboard._last_detection = {**dashboard._last_detection, "found": True, "pixel": [150.0, 120.0],
                                 "depth_m": 0.62, "camera": "top"}
    assert client.post("/api/robo_jev/arm").status_code == 200
    _arm_wrist_watch(client)
    assert set(srv._robo_jev.watches) == {"top", "wrist"}

    # Arm motion invalidates the wrist watch via Check Reflex; the top watch stays armed.
    dashboard._armed_positions = {mid: pos + 100 for mid, pos in dashboard._armed_positions.items()}
    assert client.post("/api/robo_jev/check").json()["reason"] == "wrist_moved_relocalize"
    assert set(srv._robo_jev.watches) == {"top"}

    # Target visibly moves in the top view; recovery must evaluate the remaining top watch, not proceed blind.
    bridge.set_frame_override("top", _synthetic_top(210))
    res = client.post("/api/robo_jev/recover").json()
    assert res["action"] != "proceed", res
    assert res["report"]["camera"] == "top"
    assert res["report"]["target_shifted"] is True


def test_top_fallback_recovery_rebinds_detection_to_top(monkeypatch):
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)

    async def fake_guard(**kwargs):
        return {"ok": True, "action": "recalibrated", "camera": "top", "depth_m": 0.6,
                "pixel": [200.0, 150.0], "world": {"x": 0.2, "y": 0.0, "z": 0.0}}

    monkeypatch.setattr(srv, "robo_jev_guard", fake_guard)
    assert client.post("/api/robo_jev/recover").json()["action"] == "recalibrated"
    det = dashboard._last_detection
    assert (det["camera"], det["pixel"], det["depth_m"]) == ("top", [200.0, 150.0], 0.6)
    assert dashboard._armed_camera == "top"
    assert dashboard._detection_positions is None and dashboard._armed_positions is None


def test_recovered_top_detection_without_box_renders_frame(monkeypatch):
    client = TestClient(dashboard.app)

    async def fake_guard(**kwargs):
        return {"ok": True, "action": "recalibrated", "camera": "top", "depth_m": 0.6,
                "pixel": [200.0, 150.0], "world": {"x": 0.2, "y": 0.0, "z": 0.0}}

    monkeypatch.setattr(srv, "robo_jev_guard", fake_guard)
    assert client.post("/api/robo_jev/recover").json()["action"] == "recalibrated"
    assert "box_2d" not in dashboard._last_detection
    frame = client.get("/api/frame/top.jpg")
    assert frame.status_code == 200 and frame.headers["content-type"] == "image/jpeg"
    displaced = client.post("/api/mock/displace", json={"mode": "in_bounds"})
    assert displaced.status_code == 200 and displaced.json()["ok"] is True


def test_wrist_recovery_after_motion_binds_watch_to_current_pose(monkeypatch):
    client = TestClient(dashboard.app)
    _arm_wrist_watch(client)
    dashboard._armed_positions = {mid: pos + 100 for mid, pos in dashboard._armed_positions.items()}
    assert client.post("/api/localize", json={"query": "mug", "camera": "wrist", "use_gemini": False}).status_code == 200

    async def fake_guard(**kwargs):
        return {"ok": True, "action": "recalibrated", "camera": "wrist", "depth_m": 0.3,
                "pixel": [300.0, 220.0], "world": {"x": 0.2, "y": 0.0, "z": 0.0}}

    monkeypatch.setattr(srv, "robo_jev_guard", fake_guard)
    assert client.post("/api/robo_jev/recover").json()["action"] == "recalibrated"
    assert dashboard._armed_positions == dashboard._detection_positions is not None
    assert client.post("/api/robo_jev/check").json()["reason"] != "wrist_moved_relocalize"
    assert dashboard._detection_stale is False
    assert client.post("/api/robo_jev/arm").status_code == 200
