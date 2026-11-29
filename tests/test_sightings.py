"""Tests for the desk object sightings history store (issue #26)."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from desk_core import mcp_server as srv
from desk_core import sightings as sightings_module
from desk_core.sightings import DEFAULT_NORMFS_QUEUE, Sighting, SightingsStore
from desk_core.station_bridge import LiveStationBridge, MockStationBridge
from station_py import Client
from target.gen_python.protobuf.normfs import normfs as normfs_pb2


@dataclass
class _FakeEntryId:
    ID: bytes


@dataclass
class _FakeEntry:
    ID: _FakeEntryId
    Data: memoryview


class _FakeQueueRead:
    def __init__(self, entries: list[_FakeEntry]):
        self.data: asyncio.Queue = asyncio.Queue()
        self.err = None
        for entry in entries:
            self.data.put_nowait(entry)
        self.data.put_nowait(None)


class _FakeNormFSClient:
    """In-memory stand-in for `station_py.Client`."""

    def __init__(self, *, connected: bool = True, setup_done: bool = True, fail_write: Exception | None = None):
        self.connected = connected
        self.setup_done = setup_done
        self.fail_write = fail_write
        self.queues: dict[str, list[tuple[bytes, bytes]]] = {}

    async def enqueue(self, queue_id: str, data: bytes) -> memoryview:
        if self.fail_write is not None:
            raise self.fail_write
        bucket = self.queues.setdefault(queue_id, [])
        entry_id = len(bucket).to_bytes(8, "little")
        bucket.append((entry_id, bytes(data)))
        return memoryview(entry_id)

    def read_from_offset(self, queue_id: str, offset: bytes, limit: int, step: int, buf_size: int) -> _FakeQueueRead:
        bucket = self.queues.get(queue_id, [])
        start = int.from_bytes(offset, "little") if offset else 0
        selected = bucket[start : start + limit : max(1, step)]
        entries = [_FakeEntry(_FakeEntryId(eid), memoryview(payload)) for eid, payload in selected]
        return _FakeQueueRead(entries)

    def read_from_tail(self, queue_id: str, offset: bytes, limit: int, step: int, buf_size: int) -> _FakeQueueRead:
        bucket = self.queues.get(queue_id, [])
        if not bucket:
            return _FakeQueueRead([])
        shift = int.from_bytes(offset, "little") if offset else 0
        start = max(0, len(bucket) - 1 - shift)
        return self.read_from_offset(queue_id, start.to_bytes(8, "little"), limit, step, buf_size)

def test_normfs_primary_write_and_read(tmp_path):
    client = _FakeNormFSClient()
    db_path = tmp_path / "sightings.db"
    store = SightingsStore(normfs_client=client, db_path=db_path)

    res1 = asyncio.run(
        store.record("keys", 0.27, -0.06, time_s=1700000001.5, frame_ref="normfs://usbvideo/abc#01", z=0.0, camera="top", confidence=0.95)
    )
    res2 = asyncio.run(
        store.record("mug", 0.30, 0.02, time_s=1700000005.0, frame_ref="normfs://usbvideo/abc#02", z=0.0, camera="top", confidence=0.88)
    )

    assert res1.backend == "normfs"
    assert res1.record_id == (0).to_bytes(8, "little").hex()
    assert res1.fallback_reason is None
    assert res2.backend == "normfs"
    assert res2.record_id == (1).to_bytes(8, "little").hex()
    assert not db_path.exists()

    raw_entries = client.queues[DEFAULT_NORMFS_QUEUE]
    assert len(raw_entries) == 2
    first_payload = json.loads(raw_entries[0][1].decode("utf-8"))
    assert first_payload["label"] == "keys"
    assert first_payload["x"] == pytest.approx(0.27)
    assert first_payload["y"] == pytest.approx(-0.06)
    assert first_payload["time"] == pytest.approx(1700000001.5)
    assert first_payload["frame_ref"] == "normfs://usbvideo/abc#01"

    all_sightings = asyncio.run(store.read_normfs())
    assert [s.label for s in all_sightings] == ["mug", "keys"]

    only_keys = asyncio.run(store.read_normfs(label="KEYS"))
    assert len(only_keys) == 1
    assert only_keys[0].frame_ref == "normfs://usbvideo/abc#01"


def test_read_normfs_filtered_paginates_past_1000_entries(tmp_path):
    client = _FakeNormFSClient()
    store = SightingsStore(normfs_client=client, db_path=tmp_path / "sightings.db")

    async def populate_and_query():
        await store.record("keys", 0.11, 0.22, time_s=10.0, frame_ref="normfs://cam#0")
        for i in range(1200):
            await store.record("mug", 0.30, 0.02, time_s=100.0 + i, frame_ref=f"normfs://cam#{i + 1}")
        await store.record("keys", 0.12, 0.23, time_s=2000.0, frame_ref="normfs://cam#1201")
        by_label = await store.read_normfs(limit=10, label="keys")
        by_cutoff = await store.read_normfs(limit=10, before_time=50.0)
        return by_label, by_cutoff

    by_label, by_cutoff = asyncio.run(populate_and_query())
    # Must find both the newest match on the tail page and the oldest match >1000 entries back.
    assert [s.frame_ref for s in by_label] == ["normfs://cam#1201", "normfs://cam#0"]
    assert len(by_cutoff) == 1
    assert by_cutoff[0].frame_ref == "normfs://cam#0"


def test_sqlite_fallback_when_normfs_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("DESK_SIGHTINGS_NORMFS", "0")
    client = _FakeNormFSClient()
    db_path = tmp_path / "sightings.db"
    store = SightingsStore(normfs_client=client, db_path=db_path)

    res = asyncio.run(
        store.record("keys", 0.27, -0.06, time_s=1700000100.25, frame_ref="mock://top#1", z=0.0, camera="top", confidence=0.9)
    )

    assert res.backend == "sqlite"
    assert res.fallback_reason == "normfs_disabled"
    assert client.queues == {}
    assert db_path.exists()

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT label, x, y, time, frame_ref FROM sightings").fetchall()
    conn.close()
    assert rows == [("keys", 0.27, -0.06, 1700000100.25, "mock://top#1")]

    loaded = store.read_sqlite()
    assert len(loaded) == 1
    assert loaded[0] == Sighting(
        label="keys",
        x=0.27,
        y=-0.06,
        time=1700000100.25,
        frame_ref="mock://top#1",
        z=0.0,
        camera="top",
        confidence=0.9,
    )


def test_sqlite_unicode_case_insensitive_label_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("DESK_SIGHTINGS_NORMFS", "0")
    store = SightingsStore(db_path=tmp_path / "sightings.db")
    asyncio.run(store.record("café", 0.25, 0.05, time_s=1700000100.0, frame_ref="mock://top#1"))

    matches = store.read_sqlite(label="CAFÉ")
    assert len(matches) == 1
    assert matches[0].label == "café"


@pytest.mark.parametrize(
    "client,expected_reason",
    [
        (None, "normfs_unavailable"),
        (_FakeNormFSClient(connected=False), "normfs_unavailable"),
        (_FakeNormFSClient(setup_done=False), "normfs_unavailable"),
        (_FakeNormFSClient(fail_write=RuntimeError("broken pipe")), "RuntimeError: broken pipe"),
    ],
)
def test_sqlite_fallback_when_normfs_unavailable_or_errors(tmp_path, client, expected_reason):
    db_path = tmp_path / "sightings.db"
    store = SightingsStore(normfs_client=client, db_path=db_path, normfs_enabled=True)

    res = asyncio.run(store.record("pen", 0.15, 0.08, time_s=1700000200.0, frame_ref="mock://top#3"))

    assert res.backend == "sqlite"
    assert res.fallback_reason == expected_reason
    rows = store.read_sqlite()
    assert len(rows) == 1
    assert rows[0].label == "pen"
    assert rows[0].x == pytest.approx(0.15)
    assert rows[0].y == pytest.approx(0.08)
    assert rows[0].frame_ref == "mock://top#3"


def test_list_sightings_merges_normfs_and_sqlite_with_filters(tmp_path):
    client = _FakeNormFSClient()
    db_path = tmp_path / "sightings.db"
    store = SightingsStore(normfs_client=client, db_path=db_path, normfs_enabled=True)

    # First sighting lands in NormFS
    r1 = asyncio.run(store.record("keys", 0.20, 0.01, time_s=100.0, frame_ref="normfs://cam#1"))
    assert r1.backend == "normfs"

    # Simulate temporary NormFS outage -> second sighting lands in SQLite
    client.connected = False
    r2 = asyncio.run(store.record("keys", 0.22, 0.03, time_s=200.0, frame_ref="normfs://cam#2"))
    assert r2.backend == "sqlite"

    # NormFS recovers -> third sighting lands in NormFS
    client.connected = True
    r3 = asyncio.run(store.record("mug", 0.30, 0.05, time_s=300.0, frame_ref="normfs://cam#3"))
    assert r3.backend == "normfs"

    merged = asyncio.run(store.list_sightings())
    assert [(s.label, s.time) for s in merged] == [("mug", 300.0), ("keys", 200.0), ("keys", 100.0)]

    before = asyncio.run(store.list_sightings(label="keys", before_time=150.0))
    assert len(before) == 1
    assert before[0].time == 100.0


@pytest.mark.parametrize("station_available", [True, False])
def test_mcp_history_reads_normfs_and_sqlite_on_cold_start(tmp_path, monkeypatch, mock_bridge, station_available):
    client = _FakeNormFSClient()
    db_path = tmp_path / "sightings.db"
    writer = SightingsStore(normfs_client=client, db_path=db_path, normfs_enabled=True)
    mock_bridge.client = client

    def create_bridge(*, follow_motor_rx):
        if not station_available:
            async def connect():
                raise OSError("Station offline")
            monkeypatch.setattr(mock_bridge, "connect", connect)
        return mock_bridge

    monkeypatch.setenv("DESK_SIGHTINGS_DB", str(db_path))
    monkeypatch.setenv("DESK_SIGHTINGS_NORMFS", "1")
    monkeypatch.setattr(srv, "_bridge", None)
    monkeypatch.setattr(srv, "_connect_cooldown_until", 0.0)
    monkeypatch.setattr(srv, "_sightings", None)
    monkeypatch.setattr(srv, "create_bridge", create_bridge)

    async def run():
        client.connected = False
        await writer.record("keys", 0.20, 0.01, time_s=100.0, frame_ref="mock://top#1")
        client.connected = True
        await writer.record("keys", 0.23, 0.04, time_s=200.0, frame_ref="normfs://cam#2")

        latest = await srv.last_seen(" KEYS ")
        assert latest["found"] is True
        assert (latest["time"], latest["frame_ref"]) == (
            (200.0, "normfs://cam#2") if station_available else (100.0, "mock://top#1")
        )
        assert await srv.where_was("keys", 150.0) == {
            "found": True, "label": "keys", "x": 0.20, "y": 0.01, "time": 100.0, "frame_ref": "mock://top#1",
        }

    asyncio.run(run())


def test_mcp_history_finds_matches_beyond_first_normfs_page(tmp_path, monkeypatch, mock_bridge):
    client = _FakeNormFSClient()
    store = SightingsStore(normfs_client=client, db_path=tmp_path / "sightings.db", normfs_enabled=True)
    monkeypatch.setattr(srv, "_sightings", store)
    monkeypatch.setattr(srv, "_bridge", mock_bridge)

    async def run():
        await store.record("keys", 0.2, 0.1, time_s=20.0, frame_ref="old-keys")
        await store.record("pen", 0.3, 0.1, time_s=30.0, frame_ref="old-pen")
        for _ in range(1000):
            await store.record("mug", 0.2, 0.1, time_s=40.0, frame_ref="mug")
        await store.record("pen", 0.1, 0.2, time_s=50.0, frame_ref="new-pen")

        client.connected = False
        await store.record("keys", 0.4, 0.1, time_s=10.0, frame_ref="older-sqlite-keys")
        client.connected = True

        assert (await srv.last_seen("keys"))["frame_ref"] == "old-keys"
        assert (await srv.where_was("pen", 30.0))["frame_ref"] == "old-pen"
        assert (await srv.last_seen("pen"))["frame_ref"] == "new-pen"

    asyncio.run(run())


def test_normfs_page_deadline_cancels_backpressured_reader(tmp_path, monkeypatch):
    sighting = Sighting("keys", 0.2, 0.1, 20.0, "old-keys")
    from_bytes = Sighting.from_bytes
    now = 0.0

    async def wait_for_connection(self):
        await asyncio.Future()

    def expire_after_first_entry(data):
        nonlocal now
        now = 5.0
        return from_bytes(data)

    monkeypatch.setattr(Client, "manage_connection", wait_for_connection)
    monkeypatch.setattr(sightings_module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(Sighting, "from_bytes", staticmethod(expire_after_first_entry))

    async def run():
        client = Client("localhost:8888", logging.getLogger(__name__))
        client.connected = client.setup_done = True
        page = client.read_from_tail(DEFAULT_NORMFS_QUEUE, offset=b"\x00", limit=4, step=1, buf_size=1)
        backpressured = asyncio.Event()
        put = page.data.put

        async def track_put(entry):
            if page.data.full():
                backpressured.set()
            await put(entry)

        monkeypatch.setattr(page.data, "put", track_put)
        await asyncio.wait_for(client.c2s.get(), timeout=1.0)
        read_id, responses = next(iter(client.pending_reads.items()))
        response_type = normfs_pb2.ReadResponse_Result
        def respond(result, **fields):
            response = normfs_pb2.ServerResponse(read=normfs_pb2.ReadResponse(read_id=read_id, result=result, **fields))
            responses.put_nowait(normfs_pb2.ServerResponseReader(response.encode()))

        respond(response_type.RR_START)
        for _ in range(3):
            respond(response_type.RR_ENTRY, id=normfs_pb2.Id(raw=b"\x00"), data=sighting.to_bytes())

        await asyncio.wait_for(backpressured.wait(), timeout=1.0)
        monkeypatch.setattr(client, "read_from_tail", lambda *args, **kwargs: page)
        store = SightingsStore(normfs_client=client, db_path=tmp_path / "sightings.db", normfs_enabled=True)
        assert await asyncio.wait_for(store.read_normfs(label="keys", limit=1), timeout=1.0) == [sighting]
        assert not client.pending_reads
        assert page._task.cancelled()

    asyncio.run(run())


def test_sighting_validation(tmp_path):
    store = SightingsStore(db_path=tmp_path / "sightings.db", normfs_enabled=False)
    with pytest.raises(ValueError):
        asyncio.run(store.record("   ", 0.1, 0.2, time_s=1.0, frame_ref="f1"))
    with pytest.raises(ValueError):
        asyncio.run(store.record("keys", float("nan"), 0.2, time_s=1.0, frame_ref="f1"))


def test_bridge_last_frame_ref():
    mock = MockStationBridge(num_joints=8)
    assert mock.last_frame_ref("top") is None
    asyncio.run(mock.get_frame("top"))
    assert mock.last_frame_ref("top") == "mock://top#1"
    asyncio.run(mock.get_frame("top"))
    assert mock.last_frame_ref("top") == "mock://top#2"
    asyncio.run(mock.get_frame("wrist"))
    assert mock.last_frame_ref("wrist") == "mock://wrist#1"

    live = LiveStationBridge(follow_motor_rx=False)
    live._frames["cam_top_uid"] = b"\xff\xd8\xff\xd9"
    live._frame_order.append("cam_top_uid")
    live._key_to_qid["cam_top_uid"] = "usbvideo/0123456789abcdef0123456789abcdef"
    live._record_frame_receipt("cam_top_uid", b"\xff\xd8\xff\xd9", 123456789, b"\x00\x2a")
    assert live.last_frame_ref("top") == "normfs://usbvideo/0123456789abcdef0123456789abcdef#002a"


def test_live_bridge_denoised_frame_ref_tracks_selected_frame():
    import cv2
    import numpy as np

    def _jpeg(val: int) -> bytes:
        img = np.full((32, 32, 3), val, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        return enc.tobytes()

    clean_a = _jpeg(120)
    clean_b = _jpeg(121)
    clean_c = _jpeg(120)
    noisy_latest = _jpeg(10)

    live = LiveStationBridge(follow_motor_rx=False)
    qid = "usbvideo/0123456789abcdef0123456789abcdef"
    live._frames["cam_top_uid"] = clean_a
    live._frame_order.append("cam_top_uid")
    live._key_to_qid["cam_top_uid"] = qid

    async def fake_tail(_qid, count=1, timeout_s=3.0):
        return [
            ("cam_top_uid", clean_a, 100, memoryview(b"\x00\x01")),
            ("cam_top_uid", clean_b, 200, memoryview(b"\x00\x02")),
            ("cam_top_uid", clean_c, 300, memoryview(b"\x00\x03")),
            ("cam_top_uid", noisy_latest, 400, memoryview(b"\x00\x04")),
        ]

    live._fetch_tail_frames = fake_tail  # type: ignore[method-assign]
    chosen = asyncio.run(live.get_frame("top", denoise=True))
    assert chosen != noisy_latest
    # Must reference the denoised frame (0001..0003), NOT the noisy latest frame (0004).
    assert live.last_frame_ref("top") in {
        f"normfs://{qid}#0001",
        f"normfs://{qid}#0002",
        f"normfs://{qid}#0003",
    }

    # Simulate probe + cached-buffer fallback when on-demand tail fetch returns empty.
    async def empty_tail(_qid, count=1, timeout_s=3.0):
        return []

    live._fetch_tail_frames = empty_tail  # type: ignore[method-assign]
    live._last_selected_ref["cam_top_uid"] = "normfs://stale#dead"
    fallback_chosen = asyncio.run(live.get_frame("top", denoise=True))
    assert fallback_chosen != noisy_latest
    assert live.last_frame_ref("top") in {
        f"normfs://{qid}#0001",
        f"normfs://{qid}#0002",
        f"normfs://{qid}#0003",
    }


def test_mcp_localize_3d_logs_to_sqlite_in_mock_simulation(tmp_path, monkeypatch, mock_bridge):
    monkeypatch.setenv("DESK_MOCK_SYNTHETIC", "1")
    monkeypatch.setenv("DESK_SIGHTINGS_DB", str(tmp_path / "sightings.db"))
    monkeypatch.setattr(srv, "_bridge", mock_bridge)
    monkeypatch.setattr(srv, "_logger", None)
    store = SightingsStore(client_provider=lambda: getattr(srv._bridge, "client", None), db_path=tmp_path / "sightings.db")
    monkeypatch.setattr(srv, "_sightings", store)

    res = asyncio.run(srv.localize_3d(query="blue keys", camera="top", use_gemini=False, denoise=False))

    assert res["found"] is True
    assert res["sighting"]["backend"] == "sqlite"
    assert res["sighting"]["frame_ref"] == "mock://top#1"

    rows = store.read_sqlite()
    assert len(rows) == 1
    assert rows[0].label == res["label"]
    assert rows[0].x == pytest.approx(res["world"]["x"])
    assert rows[0].y == pytest.approx(res["world"]["y"])
    assert rows[0].frame_ref == "mock://top#1"
    assert rows[0].time == pytest.approx(res["sighting"]["time"])


def test_mcp_localize_3d_logs_to_normfs_when_available_and_skips_when_not_found(tmp_path, monkeypatch, mock_bridge):
    monkeypatch.setenv("DESK_MOCK_SYNTHETIC", "1")
    fake_client = _FakeNormFSClient()
    mock_bridge.client = fake_client
    db_path = tmp_path / "sightings.db"
    store = SightingsStore(client_provider=lambda: getattr(srv._bridge, "client", None), db_path=db_path)
    monkeypatch.setattr(srv, "_bridge", mock_bridge)
    monkeypatch.setattr(srv, "_logger", None)
    monkeypatch.setattr(srv, "_sightings", store)

    res = asyncio.run(srv.localize_3d(query="blue keys", camera="top", use_gemini=False, denoise=False))
    assert res["found"] is True
    assert res["sighting"]["backend"] == "normfs"
    assert not db_path.exists()

    normfs_rows = asyncio.run(store.read_normfs())
    assert len(normfs_rows) == 1
    assert normfs_rows[0].label == res["label"]
    assert normfs_rows[0].x == pytest.approx(res["world"]["x"])
    assert normfs_rows[0].y == pytest.approx(res["world"]["y"])
    assert normfs_rows[0].frame_ref == "mock://top#1"

    # With NormFS disabled, the next scan goes to SQLite instead.
    monkeypatch.setenv("DESK_SIGHTINGS_NORMFS", "0")
    res2 = asyncio.run(srv.localize_3d(query="red cube", camera="top", use_gemini=False, denoise=False))
    assert res2["found"] is True
    assert res2["sighting"]["backend"] == "sqlite"
    assert res2["sighting"]["fallback_reason"] == "normfs_disabled"
    assert len(store.read_sqlite()) == 1
    assert len(fake_client.queues[DEFAULT_NORMFS_QUEUE]) == 1

    # A blank frame (not found) must not log any sighting.
    import cv2
    import numpy as np

    blank = np.full((480, 640, 3), 240, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    mock_bridge.set_frame_override("top", enc.tobytes())
    res3 = asyncio.run(srv.localize_3d(query="blue keys", camera="top", use_gemini=False, denoise=False))
    assert res3["found"] is False
    assert "sighting" not in res3
    assert len(store.read_sqlite()) == 1


def test_hung_normfs_enqueue_falls_back_within_write_timeout(tmp_path):
    import time

    class _HangingClient:
        connected = True
        setup_done = True

        async def enqueue(self, queue_id: str, data: bytes):
            await asyncio.sleep(5.0)
            return b"\x00"

    store = SightingsStore(
        normfs_client=_HangingClient(),
        db_path=tmp_path / "sightings.db",
        timeout_s=5.0,
        write_timeout_s=0.05,
    )
    t0 = time.monotonic()
    res = asyncio.run(store.record("keys", 0.25, 0.05, time_s=1700000100.0, frame_ref="normfs://cam#1"))
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert res.backend == "sqlite"
    assert res.fallback_reason is not None and "TimeoutError" in res.fallback_reason


def test_mcp_localize_3d_logs_warning_on_sighting_write_failure(tmp_path, monkeypatch, mock_bridge, caplog):
    import logging
    import desk_core.mcp_server as srv

    monkeypatch.setenv("DESK_MOCK_SYNTHETIC", "1")
    # Point SQLite db_path at an existing directory so sqlite3.connect fails.
    bad_db_path = tmp_path / "not_a_file"
    bad_db_path.mkdir()
    store = SightingsStore(db_path=bad_db_path, normfs_enabled=False)
    monkeypatch.setattr(srv, "_sightings", store)

    with caplog.at_level(logging.WARNING, logger="desk_core.mcp_server"):
        res = asyncio.run(srv.localize_3d(query="blue block", camera="top", use_gemini=False, denoise=False))

    assert res["found"] is True
    assert "sighting" not in res
    assert any("Failed to record sighting" in rec.message for rec in caplog.records)


def test_drain_past_deadline_keeps_consuming_so_reader_finishes(tmp_path):
    store = SightingsStore(normfs_client=_FakeNormFSClient(), db_path=tmp_path / "sightings.db")

    class _Read:
        data: asyncio.Queue

    async def scenario():
        qr = _Read()
        qr.data = asyncio.Queue(maxsize=1)

        async def reader():
            for _ in range(5):
                await qr.data.put(object())
            await qr.data.put(None)

        producer = asyncio.create_task(reader())
        await store._drain_queue_read(qr, deadline=0.0)
        await asyncio.wait_for(producer, timeout=1.0)

    asyncio.run(scenario())


def test_mock_and_live_sqlite_histories_stay_separate(tmp_path):
    db = tmp_path / "sightings.db"
    live = SightingsStore(db_path=db, normfs_enabled=False, source="live")
    mock = SightingsStore(db_path=db, normfs_enabled=False, source="mock")

    async def run():
        await live.record("keys", 0.2, 0.1, time_s=100.0, frame_ref="normfs://usbvideo/top#1")
        await mock.record("keys", 0.9, 0.9, time_s=200.0, frame_ref="mock://top#1")
        # The newer simulated sighting must not leak into live results.
        assert [r.time for r in await live.list_sightings(label="keys")] == [100.0]
        assert [r.time for r in await mock.list_sightings(label="keys")] == [200.0]

    asyncio.run(run())


def test_legacy_shared_rows_classified_by_frame_ref(tmp_path):
    db = tmp_path / "legacy.db"
    legacy = SightingsStore(db_path=db, normfs_enabled=False)  # writes NULL source

    async def run():
        await legacy.record("keys", 0.9, 0.9, time_s=200.0, frame_ref="mock://top#9")
        await legacy.record("keys", 0.2, 0.1, time_s=100.0, frame_ref="normfs://usbvideo/top#1")
        live = SightingsStore(db_path=db, normfs_enabled=False, source="live")
        mock = SightingsStore(db_path=db, normfs_enabled=False, source="mock")
        assert [r.time for r in await live.list_sightings(label="keys")] == [100.0]
        assert [r.time for r in await mock.list_sightings(label="keys")] == [200.0]

    asyncio.run(run())


def test_source_column_migrates_pre_source_database(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE sightings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL, x REAL NOT NULL, y REAL NOT NULL,
            time REAL NOT NULL, frame_ref TEXT NOT NULL,
            z REAL, camera TEXT, confidence REAL
        );
        """
    )
    conn.execute(
        "INSERT INTO sightings (label, x, y, time, frame_ref) VALUES ('keys', 0.9, 0.9, 200.0, 'mock://top#9')"
    )
    conn.commit()
    conn.close()

    live = SightingsStore(db_path=db, normfs_enabled=False, source="live")
    assert asyncio.run(live.list_sightings(label="keys")) == []
    mock = SightingsStore(db_path=db, normfs_enabled=False, source="mock")
    assert [r.time for r in asyncio.run(mock.list_sightings(label="keys"))] == [200.0]


async def _real_station_client(monkeypatch):
    """A live station_py Client whose connection task is parked; reads are driven by hand."""
    async def wait_for_connection(self):
        await asyncio.Future()

    monkeypatch.setattr(Client, "manage_connection", wait_for_connection)
    client = Client("localhost:8888", logging.getLogger(__name__))
    client.connected = client.setup_done = True
    return client


def _respond(responses, read_id, result, **fields):
    response = normfs_pb2.ServerResponse(
        read=normfs_pb2.ReadResponse(read_id=read_id, result=result, **fields)
    )
    responses.put_nowait(normfs_pb2.ServerResponseReader(response.encode()))


def test_normfs_pagination_against_real_station_client(tmp_path, monkeypatch):
    """Page-back through >1 page using the real client and wire protobufs, not a fake."""
    store = SightingsStore(db_path=tmp_path / "sightings.db", normfs_enabled=True)
    keys_new = Sighting("keys", 0.4, 0.1, 50.0, "new-keys")
    keys_old = Sighting("keys", 0.2, 0.1, 10.0, "old-keys")
    mug = Sighting("mug", 0.3, 0.2, 30.0, "mug")
    result_type = normfs_pb2.ReadResponse_Result

    async def run():
        client = await _real_station_client(monkeypatch)
        store._normfs_client = client
        # Filtered read: page_size 1000 from the tail, then page back to the head.
        reading = asyncio.create_task(store.read_normfs(limit=10, label="keys"))
        await asyncio.wait_for(client.c2s.get(), timeout=1.0)
        read_id, responses = next(iter(client.pending_reads.items()))
        _respond(responses, read_id, result_type.RR_START)
        for i in range(201, 1201):
            entry = keys_new if i == 1200 else mug
            _respond(responses, read_id, result_type.RR_ENTRY,
                     id=normfs_pb2.Id(raw=i.to_bytes(4, "little")), data=entry.to_bytes())
        _respond(responses, read_id, result_type.RR_END)
        await asyncio.sleep(0)  # let the first page drain and the page-back read start
        await asyncio.wait_for(client.c2s.get(), timeout=1.0)
        read_id, responses = next(iter(client.pending_reads.items()))
        _respond(responses, read_id, result_type.RR_START)
        for i in range(1, 202):
            entry = keys_old if i == 150 else mug
            _respond(responses, read_id, result_type.RR_ENTRY,
                     id=normfs_pb2.Id(raw=i.to_bytes(4, "little")), data=entry.to_bytes())
        _respond(responses, read_id, result_type.RR_END)
        rows = await asyncio.wait_for(reading, timeout=5.0)
        assert [r.frame_ref for r in rows] == ["new-keys", "old-keys"]
        assert not client.pending_reads

    asyncio.run(run())


def test_second_read_completes_after_deadline_abandon(tmp_path, monkeypatch):
    """A read abandoned at the deadline cancels its producer; the next read still works."""
    store = SightingsStore(db_path=tmp_path / "sightings.db", normfs_enabled=True, timeout_s=0.3)
    sighting = Sighting("keys", 0.2, 0.1, 20.0, "keys")
    result_type = normfs_pb2.ReadResponse_Result

    async def run():
        client = await _real_station_client(monkeypatch)
        store._normfs_client = client
        # First read: the stream starts but never finishes -> deadline abandon.
        first = asyncio.create_task(store.read_normfs(limit=1))
        await asyncio.wait_for(client.c2s.get(), timeout=1.0)
        read_id, responses = next(iter(client.pending_reads.items()))
        _respond(responses, read_id, result_type.RR_START)
        assert await asyncio.wait_for(first, timeout=5.0) == []
        assert not client.pending_reads

        # Second read on the same client completes normally.
        second = asyncio.create_task(store.read_normfs(limit=1))
        await asyncio.wait_for(client.c2s.get(), timeout=1.0)
        read_id, responses = next(iter(client.pending_reads.items()))
        _respond(responses, read_id, result_type.RR_START)
        _respond(responses, read_id, result_type.RR_ENTRY,
                 id=normfs_pb2.Id(raw=b"\x01"), data=sighting.to_bytes())
        _respond(responses, read_id, result_type.RR_END)
        rows = await asyncio.wait_for(second, timeout=5.0)
        assert [r.frame_ref for r in rows] == ["keys"]
        assert not client.pending_reads

    asyncio.run(run())
