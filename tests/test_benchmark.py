import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from desk_core import benchmark, dashboard
from desk_core.benchmark_sim import ST3215_OVERLOAD, run_sim, run_trial
from desk_core.runlog import RunLogger
from desk_core.station_bridge import MockStationBridge


@pytest.fixture
def trial_log(tmp_path, monkeypatch):
    monkeypatch.setenv("DESK_MOCK_HIVE_SEED", "5")
    logger = RunLogger(tmp_path, {"mode": "mock", "seed": 16})
    asyncio.run(run_sim(logger, pairs=3, seed=16))
    logger.close()
    return logger.run_dir / "calls.jsonl"


def test_mock_trials_use_matched_offsets_and_measure_released_positions(trial_log):
    trials = benchmark.read_trials(trial_log)
    assert len(trials) == 6
    for pair in range(1, 4):
        baseline, enhanced = sorted((t for t in trials if t["pair"] == pair), key=lambda t: t["mode"])
        assert baseline["coarse_xy_m"] == enhanced["coarse_xy_m"]
        assert baseline["target_xy_m"] == enhanced["target_xy_m"]
        assert baseline["pick_success"] and enhanced["pick_success"]
        assert baseline["placement_error_mm"] > 1
        assert enhanced["placement_error_mm"] <= 0.99
        assert baseline["ibvs_frames"] == 0 < enhanced["ibvs_frames"]
        assert enhanced["tool_turns"] == ["pick_align_place"]
        assert baseline["tool_turns"] == ["pick", "place"]


def test_fault_is_counted_once_and_failed_picks_do_not_have_placement():
    bridge = MockStationBridge(num_joints=8, use_env_scene=False)
    bridge.add_mock_object("keys", 0.7, 0.7)
    motors = asyncio.run(bridge.get_state()).motors
    motors[0].error_status = ST3215_OVERLOAD
    motors[1].error_status = 1
    trial = asyncio.run(run_trial(bridge, "baseline", 1, (0, 0)))
    assert not trial["pick_success"]
    assert trial["placed_xy_m"] is None and trial["placement_error_mm"] is None
    assert trial["overload_faults"] == 1
    assert trial["overloaded_motor_ids"] == [motors[0].id]
    assert trial["tool_turns"] == ["pick"]


def test_markdown_and_dashboard_use_the_same_logged_values(trial_log, monkeypatch):
    monkeypatch.setenv("DESK_BENCHMARK_LOG", str(trial_log))
    monkeypatch.setenv("DASHBOARD_TOKEN", "test-token")
    rows = benchmark.scoreboard(benchmark.read_trials(trial_log))
    markdown = benchmark.markdown(rows)
    assert "| Pick success | 100.0% (3/3) | 100.0% (3/3) |" in markdown
    assert "| Agent tool turns saved per matched trial | — | 1.00 (n=3) |" in markdown
    assert "| LLM provider round-trips saved | Not measured | Not measured |" in markdown
    assert "| Overload faults observed (mock telemetry) | 0 | 0 |" in markdown
    with TestClient(dashboard.app) as client:
        assert client.get("/benchmark").status_code == 401
        response = client.get("/benchmark", headers={"x-dashboard-token": "test-token"})
        assert response.status_code == 200
        for label, baseline, enhanced in rows:
            assert f'<th scope="row">{label}</th><td>{baseline}</td><td>{enhanced}</td>' in response.text
        monkeypatch.setenv("DESK_BENCHMARK_LOG", str(trial_log.with_name("missing.jsonl")))
        assert client.get("/benchmark", headers={"x-dashboard-token": "test-token"}).status_code == 503


def test_duplicate_trial_rejected(trial_log, tmp_path):
    trial = benchmark.read_trials(trial_log)[0]
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text((json.dumps(trial) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate.jsonl:2: invalid or duplicate"):
        benchmark.read_trials(duplicate)
