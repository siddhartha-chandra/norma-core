# NormaCore

### The Unified Toolkit for Physical System Development & Operations

**NormaCore** is a unified toolkit designed to facilitate the development and deployment of physical systems. From complex robotics to distributed sensor networks and hobby projects, the system provides a solid foundation to manage them all. To achieve this goal, the platform combines a unified API, high-performance data pipelines, and visual tooling to help you build and manage your entire ecosystem as one.

**Developer experience sits at the heart of our design philosophy.**

To fully realize the potential of this approach, we had to build a lot from scratch, rethinking traditional solutions from a practical perspective. This includes not just software, but complete hardware systems like our **7+1 DoF robotic arm** with a **parallel jaw gripper** - tools designed to open up a whole new dimension of applications for home and research robotics without significant cost or investment.

## What's inside

| Project | Path | Description |
|---|---|---|
| **ElRobot** | [`hardware/elrobot/`](hardware/elrobot/) | Fully 3D-printed 7+1 DoF robotic arm for imitation learning |
| **Parallel Jaw Gripper** | [`hardware/pgripper/`](hardware/pgripper/) | Modular gripper for the SO-101 arm |
| **Lamp** | [`hardware/lamp/`](hardware/lamp/) | Fully 3D-printed 5 DoF robotic desk lamp with an optional LED ring and web UI |
| **Station** | [`software/station/bin/station/`](software/station/bin/station/) | Real-time robotics platform — data collection, inference, control. Single binary, web UI |
| **SmolVLA fine-tune** | [`software/ai/smolvla_py/`](software/ai/smolvla_py/) | Train + deploy a [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) policy on the SO-101 arm |
| **Gremlin** | [`shared/gremlin_go/`](shared/gremlin_go/) · [`shared/gremlin_py/`](shared/gremlin_py/) | High-performance Protobuf SDK for Go and Python — used across the station + drivers stack |

## DESK-CORE: reproduce the desk concierge

DESK-CORE turns requests like “I'm Heading Out” into robot tool calls. It uses overhead and wrist cameras to find desk objects, plans a path in a digital twin, and monitors for hazards during execution.

**Simulation only.** The steps and feature checks below use the built-in Station mock and, for motion planning and preflight, MuJoCo. Nothing here was verified on the physical arm. No robot, Station daemon or API key is required.

### Run the mock demo

Use a checkout of `desk-core` and run from the repository root. The first sync needs network access; `uv` installs the project's managed Python and locked dependencies. If you don't have `uv`, install it with `python3 -m pip install --user uv` and make sure it is on `PATH`.

```sh
uv sync --managed-python
export DESK_MOCK=1 DESK_NO_DOTENV=1
uv run --managed-python python scripts/guided_tour.py --auto
```

The tour starts FastMCP over stdio and walks through observation, localization, obstacle registration, pick, place, verification and E-stop on a synthetic desk. It ends with `TOUR COMPLETE` and records tool calls in `runs/<UTC>/calls.jsonl`. Remove `--auto` for step-by-step pauses in a terminal. `DESK_MOCK=1` forces the mock bridge, and `DESK_NO_DOTENV=1` prevents the checkout's `.env` from loading.

To open Mission Control with mock camera feeds and telemetry, run the following in the same mock-configured shell, visit [localhost:8765](http://127.0.0.1:8765), then stop it with Ctrl+C:

```sh
uv run --managed-python python -m desk_core.dashboard
```

### Verify the mock setup

```sh
uv run --managed-python pytest -q
uv run --managed-python python scripts/mcp_smoke.py
uv run --managed-python python scripts/test_primitives.py
uv run --managed-python python scripts/test_reconnect.py
```

These are the Desk-Core PR checks: the Python suite, end-to-end MCP calls, motion primitives, and reconnect/stale-telemetry handling.

### Tri-Core architecture

```mermaid
flowchart TD
    Operator["Operator / agent: Claude Code, Codex or TUI"] --> MCP["FastMCP: tool calls and motion gate"]
    subgraph TriCore["DESK-CORE Tri-Core"]
        Sense["1. Perception and intent<br/>Command planner, vision model / OpenCV, sightings"]
        Plan["2. Geometry and motion<br/>Calibration, FK / IK, wrist IBVS, MuJoCo preflight"]
        Guard["3. Execution and reflexes<br/>Guarded motion, Robo-Jev, E-stop"]
        Sense -->|"Target and intent"| Plan
        Plan -->|"Checked trajectory"| Guard
    end
    MCP --> Sense
    Guard -->|"Bounded commands"| Mock["MockStationBridge: simulated arm and desk"]
    Mock -->|"Overhead and wrist frames"| Sense
    Mock -->|"Frames and telemetry"| Guard
    MCP --> Logs["Run logs: tool calls and frames"]
    Mock --> Dashboard["Mission Control: cameras and status"]
```

The diagram shows the mock path. The [technical documentation](docs/technical-documentation.md) covers the full stack, including the separate live Station bridge. For onboarding, open the [interactive repository guide](docs/interactive-guide.html) in a browser; see [AGENTS.md](AGENTS.md) for operator rules.

### Reproduce features from the companion PRs

The base demo and checks above do not depend on these PRs. Use the commands in this table on a checkout that contains the corresponding change (its PR branch before merge, or `desk-core` after merge), with the same mock flags and setup as above.

| Feature | What to check | Reproduction |
|---|---|---|
| [#50 — Benchmark scoreboard](https://github.com/siddhartha-chandra/norma-core/pull/50) | Compare paired Baseline and DESK-CORE mock trials. The Markdown report and Mission Control's `/benchmark` slide use the same trial JSONL. Mock timing, placement error and overload counts are not hardware measurements. | `uv run --managed-python python -m desk_core.benchmark report` renders the checked-in sample. See [the benchmark guide in #50](https://github.com/siddhartha-chandra/norma-core/pull/50/files) for fresh trials. |
| [#51 — Mission Control X-Ray](https://github.com/siddhartha-chandra/norma-core/pull/51) | With X-Ray enabled, the top feed draws red obstacle outlines and the green preflight route from the MCP process that owns the plan. When that process exits, the feed returns to the plain view. | `uv run --managed-python pytest -q tests/test_xray_mission_control.py` |
| [#52 — Unbury and fetch keys](https://github.com/siddhartha-chandra/norma-core/pull/52) | In the synthetic Heading Out scene, “Where are my keys?” uses sightings to identify up to two covers to park, preflights the transfers, and fetches keys to the departure tray. Unrecorded covers do not trigger motion. | `uv run --managed-python pytest -q tests/test_unbury.py` sets up the mock occlusions and exercises the command over MCP. |
| [#53 — Thinking idle](https://github.com/siddhartha-chandra/norma-core/pull/53) | With TUI arm motion enabled, small preflighted wrist and jaw gestures run while the backend is working and stop before planned motion. Held objects and overhead scans suppress the gestures. | `uv run --managed-python pytest -q tests/test_thinking_idle.py` |
| [#54 — Re-anchor and reliability stress test](https://github.com/siddhartha-chandra/norma-core/pull/54) | Refit the tabletop mapping on a temporary calibration copy, check mock lighting, and run 15 Heading Out, Cleanup and perturbation/recovery trials. The report includes reliability, overloads, simulated shoulder torque and reflex latency. | `uv run --managed-python python scripts/reliability_stress_test.py --trials 15` |
| [#55 — Fist-bump celebration](https://github.com/siddhartha-chandra/norma-core/pull/55), stacked on #52 | After a successful mock fetch, simulated contact at the expected location opens the jaws; early obstacle contact aborts, and no contact times out. Simulated load is not calibrated force. | `uv run --managed-python pytest -q tests/test_fist_bump.py tests/test_unbury.py` |

**Website:** [normacore.dev](https://normacore.dev)

**Follow us:**
- 🐦 [X/Twitter](https://x.com/norma_core_dev)
- 🎥 [YouTube](https://www.youtube.com/@normacoredev)
- 💼 [LinkedIn](https://www.linkedin.com/company/normacore/)
- 📢 [Reddit](https://www.reddit.com/r/NormaCore/)

**Join & Contribute:**
- 💬 [Discord](https://discord.gg/Z4Ytw3QfHP) - Chat with the community
- 🐙 [GitHub](https://github.com/norma-core/norma-core) - Source code & issues
