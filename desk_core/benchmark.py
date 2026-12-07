"""Build the benchmark scoreboard from a DESK-CORE run log."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from statistics import mean

HEADERS = ("Metric", "Baseline", "DESK-CORE")
TITLE = "Pick & Place Benchmark — Station mock (simulation only)"
MODES = ("baseline", "desk-core")
DEFAULT_LOG = Path(__file__).resolve().parents[1] / "docs" / "benchmark-sim.jsonl"
NOTE = ("Placement error uses released objects only. Cycle time is local mock execution, not arm "
        "travel time. Agent tool turns are an offline proxy; no LLM provider was called. "
        "The mock does not model hardware overload trips.")


def read_trials(path: Path) -> list[dict]:
    trials = []
    seen = set()
    with path.open(encoding="utf-8") as log:
        for lineno, line in enumerate(log, 1):
            if not line.strip():
                continue
            try:
                trial = json.loads(line)
                if trial.get("event") != "benchmark_trial":
                    continue
                key = (trial["pair"], trial["mode"])
                if (trial["source"] != "station-mock" or trial["mode"] not in MODES
                        or type(trial["pair"]) is not int or trial["pair"] < 1 or key in seen
                        or type(trial["pick_success"]) is not bool
                        or not _measurement(trial["cycle_time_s"])
                        or (trial["placement_error_mm"] is not None and not _measurement(trial["placement_error_mm"]))
                        or type(trial["overload_faults"]) is not int or trial["overload_faults"] < 0
                        or not isinstance(trial["tool_turns"], list)
                        or any(not isinstance(turn, str) for turn in trial["tool_turns"])
                        or trial["llm_round_trips"] is not None):
                    raise ValueError("invalid or duplicate simulation trial")
                seen.add(key)
                trials.append(trial)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{lineno}: {exc}") from exc
    if not trials:
        raise ValueError(f"{path.name}: no benchmark trials found")
    return trials


def _measurement(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def scoreboard(trials: list[dict]) -> list[tuple[str, str, str]]:
    grouped = [{t["pair"]: t for t in trials if t["mode"] == mode} for mode in MODES]
    rows = []

    def row(label, stat):
        rows.append((label, *(stat(list(group.values())) if group else "—" for group in grouped)))

    def pick_rate(group):
        picks = sum(t["pick_success"] for t in group)
        return f"{picks / len(group):.1%} ({picks}/{len(group)})"

    def placement(group):
        measured = [t["placement_error_mm"] for t in group if t["placement_error_mm"] is not None]
        return f"{mean(measured):.2f} (n={len(measured)})" if measured else "—"

    row("Logged trials", lambda group: str(len(group)))
    row("Pick success", pick_rate)
    row("Completed placements", lambda group: f"{sum(t['placement_error_mm'] is not None for t in group)}/{len(group)}")
    row("Mean cycle time (ms)", lambda group: f"{mean(t['cycle_time_s'] for t in group) * 1000:.3f}")
    row("Mean XY placement error (mm; IBVS in DESK-CORE)", placement)
    row("Mean agent tool turns", lambda group: f"{mean(len(t['tool_turns']) for t in group):.2f}")
    baseline, desk_core = grouped
    pairs = baseline.keys() & desk_core.keys()
    saved = mean(len(baseline[i]["tool_turns"]) - len(desk_core[i]["tool_turns"]) for i in pairs) if pairs else None
    rows.append(("Agent tool turns saved per matched trial", "—", f"{saved:.2f} (n={len(pairs)})" if pairs else "—"))
    rows.append(("LLM provider round-trips saved", "Not measured", "Not measured"))
    row("Overload faults observed (mock telemetry)", lambda group: str(sum(t["overload_faults"] for t in group)))
    return rows


def markdown(rows: list[tuple[str, str, str]]) -> str:
    lines = [f"# {TITLE}", "", "| " + " | ".join(HEADERS) + " |", "| --- | ---: | ---: |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.extend(("", NOTE))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("simulate", help="record paired Station-mock trials (never connects to Station)")
    sim.add_argument("--runs-dir", type=Path, default=Path("runs/benchmark"))
    sim.add_argument("--pairs", type=int, default=15)
    sim.add_argument("--seed", type=int, default=16)
    report = commands.add_parser("report", help="render a Markdown scoreboard")
    report.add_argument("log", type=Path, nargs="?", default=DEFAULT_LOG)
    args = parser.parse_args()
    if args.command == "simulate":
        from .benchmark_sim import run_sim
        from .runlog import RunLogger

        if args.pairs < 1:
            parser.error("--pairs must be positive")
        logger = RunLogger(args.runs_dir, {"mode": "mock", "benchmark": "pick-place", "seed": args.seed})
        try:
            asyncio.run(run_sim(logger, args.pairs, args.seed))
        finally:
            logger.close()
        print(logger.run_dir / "calls.jsonl")
    else:
        try:
            print(markdown(scoreboard(read_trials(args.log))))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
