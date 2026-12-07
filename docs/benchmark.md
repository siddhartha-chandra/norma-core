# Pick & Place Benchmark

This is the **simulation-only** scoreboard for [issue #16](https://github.com/siddhartha-chandra/norma-core/issues/16).
It measures the Station mock's pick/place primitives and the wrist IBVS image-processing loop, not the full hardware demo.

## Reproduce

```sh
LOG=$(uv run --managed-python python -m desk_core.benchmark simulate --pairs 15 --seed 16)
uv run --managed-python python -m desk_core.benchmark report "$LOG"
DESK_MOCK=1 DESK_BENCHMARK_LOG="$LOG" uv run --managed-python python -m desk_core.dashboard
```

Open **Benchmark** in Mission Control or go directly to [the dashboard slide](http://127.0.0.1:8765/benchmark).
Without an explicit log path, the slide and the Markdown command use the checked-in
[sample trial log](benchmark-sim.jsonl). Run the report command without a log argument to reproduce
the checked-in [sample Markdown scoreboard](benchmark-sim.md).

## What is measured

- Both modes start with fresh copies of the same mock scene and the same known keys pickup point. Each
  matched pair gets the same seeded XY offset on the drop estimate. Baseline releases at the estimate;
  DESK-CORE runs the real `alignment_step` on synthetic wrist frames and releases at the corrected point.
  The mock applies commanded poses directly; no dynamics, IK, slip, or physical camera are modeled here.
- Pick success requires the mock gripper to report holding the **keys**. A pick can succeed even if
  placement fails. Placement error is the horizontal distance from the actual released mock object
  to the marker center; failed placements are excluded. The table reports each denominator.
- Cycle time is local elapsed time from starting dispatch to completion or failure. It includes synthetic
  frame processing in DESK-CORE, but excludes scene setup, logging, model/network latency and motor travel.
- Tool turns count the offline dispatcher requests: separate pick and place vs. one bundled
  pick–align–place. The savings are calculated for matched pairs. This is an agent-facing proxy;
  there are **no LLM provider calls** in either mode, so provider round-trips saved are not measured.
- Overload faults count distinct motor IDs with the ST3215 overload bit set during a trial. The mock
  exposes status bits but does not simulate motor load, so a zero is not a motor safety result.

The hardware runs in [#15](https://github.com/siddhartha-chandra/norma-core/issues/15)
were not run. The lighting check, perturbation and real payload trials (including real cycle time,
placement accuracy and overload trips) still need the calibrated arm and Station telemetry.
