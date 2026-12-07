# Pick & Place Benchmark — Station mock (simulation only)

| Metric | Baseline | DESK-CORE |
| --- | ---: | ---: |
| Logged trials | 15 | 15 |
| Pick success | 100.0% (15/15) | 100.0% (15/15) |
| Completed placements | 15/15 | 14/15 |
| Mean cycle time (ms) | 0.034 | 2.297 |
| Mean XY placement error (mm; IBVS in DESK-CORE) | 11.71 (n=15) | 0.15 (n=14) |
| Mean agent tool turns | 2.00 | 1.00 |
| Agent tool turns saved per matched trial | — | 1.00 (n=15) |
| LLM provider round-trips saved | Not measured | Not measured |
| Overload faults observed (mock telemetry) | 0 | 0 |

Placement error uses released objects only. Cycle time is local mock execution, not arm travel time. Agent tool turns are an offline proxy; no LLM provider was called. The mock does not model hardware overload trips.
