#!/usr/bin/env python3
"""Morning lighting/tripod re-anchor + 15-rep reliability stress test CLI (issue #15).

Runs the post-freeze pre-demo reliability suite against norma-core's internal
simulation (MockStationBridge + MuJoCoPlanner + RoboJevGatekeeper):
  1. <60s morning tripod re-anchor + overhead lighting/glare check (<=1 cm error)
  2. N consecutive end-to-end trials (default 15):
     - "I'm Heading Out" (MuJoCo-preflighted mug-avoiding keys transfer)
     - "Cleanup" (MuJoCo-preflighted pen sweep_aside)
     - Judge perturbation (<150 ms Robo-Jev reflex abort + guarded_recover)

Examples:
  DESK_MOCK=1 uv run --managed-python python scripts/reliability_stress_test.py
  DESK_MOCK=1 uv run --managed-python python scripts/reliability_stress_test.py --trials 15 --json
  DESK_MOCK=1 uv run --managed-python python scripts/reliability_stress_test.py --output /tmp/stress.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from desk_core.reliability_stress import (  # noqa: E402
    DEFAULT_MIN_RELIABILITY,
    DEFAULT_REANCHOR_BUDGET_S,
    DEFAULT_REFLEX_BUDGET_MS,
    DEFAULT_TORQUE_LIMIT_NM,
    DEFAULT_TRIALS,
    run_reliability_stress_test,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run morning re-anchor + 15-rep reliability stress test in norma-core simulation."
    )
    ap.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="Number of consecutive trials (default: 15).")
    ap.add_argument(
        "--min-reliability",
        type=float,
        default=DEFAULT_MIN_RELIABILITY,
        help="Minimum required end-to-end pass rate in (0, 1] (default: 0.90).",
    )
    ap.add_argument(
        "--torque-limit",
        type=float,
        default=DEFAULT_TORQUE_LIMIT_NM,
        help="Maximum allowed shoulder torque in N*m (default: 0.6).",
    )
    ap.add_argument(
        "--reflex-budget-ms",
        type=float,
        default=DEFAULT_REFLEX_BUDGET_MS,
        help="Maximum allowed Robo-Jev perturbation reflex latency in ms (default: 150.0).",
    )
    ap.add_argument(
        "--reanchor-budget-s",
        type=float,
        default=DEFAULT_REANCHOR_BUDGET_S,
        help="Maximum allowed morning re-anchor time in seconds (default: 60.0).",
    )
    ap.add_argument("--calib", type=Path, default=None, help="Optional path to rig_calib.json.")
    ap.add_argument("--seed", type=int, default=15, help="Deterministic RNG seed for trial jitter (default: 15).")
    ap.add_argument("--skip-reanchor", action="store_true", help="Skip morning re-anchor phase.")
    ap.add_argument("--output", type=Path, default=None, help="Write JSON report to this path.")
    ap.add_argument("--json", action="store_true", help="Print full JSON report to stdout.")
    args = ap.parse_args(argv)

    report = asyncio.run(
        run_reliability_stress_test(
            trials=args.trials,
            min_reliability=args.min_reliability,
            torque_limit_nm=args.torque_limit,
            reflex_budget_ms=args.reflex_budget_ms,
            reanchor_budget_s=args.reanchor_budget_s,
            calib_path=args.calib,
            seed=args.seed,
            run_reanchor=not args.skip_reanchor,
        )
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        verdict = "PASS" if report["passed"] else "FAIL"
        reanchor = report["reanchor"]
        if reanchor.get("skipped"):
            reanchor_line = "  re-anchor: skipped"
        else:
            reanchor_line = (
                f"  re-anchor: {'OK' if reanchor['ok'] else 'FAIL'} "
                f"({reanchor['elapsed_s']:.3f}s < {reanchor['budget_s']:.0f}s, "
                f"max_err={reanchor['max_error_mm']:.2f} mm, "
                f"lighting={'OK' if reanchor['lighting']['ok'] else 'FAIL'})"
            )
        print(
            f"[{verdict}] DESK-CORE Reliability Stress Test ({report['mode']} mode)\n"
            f"{reanchor_line}\n"
            f"  trials: {report['passed_trials']}/{report['total_trials']} passed "
            f"({report['reliability_rate'] * 100.0:.1f}% >= {report['min_reliability'] * 100.0:.0f}%)\n"
            f"  motor overload trips: {report['motor_overload_trips']} "
            f"(peak shoulder torque {report['max_peak_shoulder_torque_nm']:.3f} / {report['torque_limit_nm']:.3f} N*m)\n"
            f"  max judge-perturbation reflex latency: {report['max_perturbation_latency_ms']:.2f} ms "
            f"(< {report['reflex_budget_ms']:.0f} ms)\n"
            f"  elapsed: {report['elapsed_s']:.2f}s"
        )
        for trial in report["trials"]:
            if not trial["passed"]:
                print(f"  [trial {trial['trial']} FAIL] {'; '.join(trial['failure_reasons'])}")
        print(f"  note: {report['hardware_note']}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
