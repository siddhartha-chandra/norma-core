#!/usr/bin/env python3
"""Guided onboarding tour: a complete vision-to-grasp workflow on the mock desk.

Spawns the desk-core MCP server exactly the way Claude Code / the TUIs do, then
walks through a full pick-and-place on the synthetic simulation, narrating each
step and showing the exact tool call an agent would make. No hardware, no API
keys, no Station needed.

Usage:
  uv run --offline --managed-python python scripts/guided_tour.py          # interactive (Enter between steps)
  uv run --offline --managed-python python scripts/guided_tour.py --auto   # no pauses (CI / quick check)

See docs/interactive-guide.html for the full repository guide.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

CYAN, GREEN, YELLOW, DIM, BOLD, RESET = (
    "\033[36m", "\033[32m", "\033[33m", "\033[2m", "\033[1m", "\033[0m",
)


def server_params() -> StdioServerParameters:
    env = dict(os.environ)
    env["DESK_MOCK"] = "1"
    env["DESK_MOCK_SYNTHETIC"] = "1"
    env["DESK_NO_DOTENV"] = "1"
    env["STATION_HOST"] = ""
    env.setdefault("DESK_RUNLOG", "1")
    return StdioServerParameters(
        command=sys.executable, args=["-m", "desk_core.mcp_server"], env=env, cwd=str(REPO_ROOT),
    )


def result_json(res) -> dict:
    if getattr(res, "structuredContent", None):
        sc = res.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    for block in res.content:
        if getattr(block, "type", None) != "text":
            continue
        for candidate in (block.text, *re.findall(r"(\{.*\}|\[.*\])", block.text, flags=re.S)):
            try:
                parsed = json.loads(candidate)
            except (ValueError, TypeError):
                continue
            return parsed.get("result", parsed) if isinstance(parsed, dict) and set(parsed) == {"result"} else parsed
    raise RuntimeError(f"no JSON in tool result: {res.content[:1]!r}")


class Tour:
    def __init__(self, auto: bool):
        self.auto = auto
        self.session: ClientSession | None = None
        self.step_no = 0

    def pause(self) -> None:
        if not self.auto:
            try:
                answer = input(f"\n{DIM}  Press Enter for the next step (q to quit)...{RESET} ")
                if answer.strip().lower() in {"q", "quit"}:
                    raise KeyboardInterrupt
            except EOFError:
                pass

    def banner(self, title: str, explain: str) -> None:
        self.step_no += 1
        print(f"\n{BOLD}{CYAN}━━ Step {self.step_no}: {title} ━━{RESET}")
        for line in explain.strip().splitlines():
            print(f"  {line.strip()}")

    async def call(self, tool: str, args: dict, timeout_s: float = 120.0) -> dict:
        print(f"\n  {YELLOW}MCP call:{RESET} {tool}({json.dumps(args)})")
        t0 = time.perf_counter()
        res = await asyncio.wait_for(self.session.call_tool(tool, args), timeout_s)
        dt = (time.perf_counter() - t0) * 1000
        if getattr(res, "isError", False):
            raise RuntimeError(f"{tool} returned an error: {res.content[:1]!r}")
        out = result_json(res)
        print(f"  {GREEN}result ({dt:.0f} ms):{RESET} {json.dumps(out, default=str)[:600]}")
        return out

    async def run(self) -> None:
        print(f"{BOLD}DESK-CORE guided tour — synthetic mock desk (no hardware){RESET}")
        print("Every step below is a real MCP tool call against desk_core.mcp_server,")
        print("the same server Claude Code, Codex and the TUIs drive.\n")
        self.pause()

        async with stdio_client(server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                self.session = session
                await session.initialize()

                # 1 ─ Observe -------------------------------------------------
                self.banner("observe — always start here", """
                    Returns both camera frames (top + wrist), all 8 motor positions,
                    and link health. Rule #1 of the operator guide: never move before
                    observing. Check link.bridge says 'mock' here; on a rig it must
                    say 'live' or your commands move nothing.""")
                obs = await self.call("observe", {"views": ["top", "wrist"]})
                assert obs["link"]["bridge"] == "mock", "expected the mock bridge"
                print(f"  {DIM}→ {len(obs.get('joints', []))} motors, bridge={obs['link']['bridge']}. "
                      f"Frames are also saved under runs/<timestamp>/frames/.{RESET}")
                self.pause()

                # 2 ─ Scene inventory ------------------------------------------
                self.banner("mock_scene_state — what is on the simulated desk", """
                    Mock-only helper: the ground-truth object inventory (position,
                    colour, shape) plus the gripper pose and what it holds. On a real
                    rig you would instead look at the observe() images.""")
                scene = await self.call("mock_scene_state", {})
                keys = scene["objects"]["keys"]
                mug = scene["objects"]["mug"]
                print(f"  {DIM}→ keys at ({keys['x']}, {keys['y']}) m, mug at ({mug['x']}, {mug['y']}) m "
                      f"in the robot base frame.{RESET}")
                self.pause()

                # 3 ─ Localize --------------------------------------------------
                self.banner("localize_3d — find the keys with vision", """
                    Sends the top frame to a vision model (Gemini/Claude/OpenAI) or,
                    with use_gemini=False / no API key, to the OpenCV HSV fallback.
                    Returns a pixel, a 2D box and a metric 6D pose in base_link.
                    The fallback even masks out the arm's orange servo horns.""")
                loc = await self.call("localize_3d", {"query": "blue keys", "camera": "top", "use_gemini": False})
                assert loc.get("found"), "localize_3d did not find the keys"
                px = loc.get("pixel") or [loc["pose_6d"]["x"], loc["pose_6d"]["y"]]
                pose = loc["pose_6d"]
                print(f"  {DIM}→ found '{loc.get('label')}' at pixel {px}, "
                      f"world pose x={pose['x']:.3f} y={pose['y']:.3f} z={pose['z']:.3f} m.{RESET}")
                self.pause()

                # 4 ─ Geometry ---------------------------------------------------
                self.banner("pixel_to_world + get_metric_depth — the geometry layer", """
                    pixel_to_world undistorts the pixel with the camera intrinsics,
                    casts a ray through the calibrated camera pose, and intersects it
                    with the tabletop plane at z_table. get_metric_depth returns the
                    ray length. This is calibrated geometry, not a learned estimate —
                    which is why calibration quality matters (see the guide).""")
                await self.call("pixel_to_world", {"x": float(px[0]), "y": float(px[1]), "camera": "top"})
                await self.call("get_metric_depth", {"x": float(px[0]), "y": float(px[1]), "camera": "top"})
                self.pause()

                # 5 ─ Obstacles ---------------------------------------------------
                self.banner("update_scene_obstacle — register the mug before moving", """
                    Rule #2: register tabletop obstacles before any motion. IK and the
                    MuJoCo preflight plan around these cylinders/boxes. Coordinates are
                    object centres in base_link metres.""")
                await self.call("update_scene_obstacle", {
                    "name": "mug", "x": mug["x"], "y": mug["y"], "z": 0.045,
                    "shape": "cylinder", "radius_m": 0.035, "height_m": 0.09,
                })
                self.pause()

                # 6 ─ Pick ----------------------------------------------------------
                self.banner("pick_at — the composite pick", """
                    One call does: release (open jaws) → solve_ik + move_joint to a
                    hover 6 cm above the target → descend → grasp with jaw-slack
                    verification → retract. Prefer composites over raw tick guesses.
                    ok=True only when the gripper reports holding AND the retract
                    succeeded.""")
                pick = await self.call("pick_at", {"x": pose["x"], "y": pose["y"], "z": pose["z"]})
                assert pick.get("ok"), f"pick failed: {pick}"
                print(f"  {DIM}→ holding={pick['grasp'].get('holding')}, retract_ok={pick.get('retract_ok')}.{RESET}")
                self.pause()

                # 7 ─ Place ----------------------------------------------------------
                self.banner("mock_add_object + place_at — carry to a tray", """
                    Add a tray to the simulated desk, then place_at: hover above the
                    drop point → lower → release jaws → retract → go_home. On the real
                    rig the drop point comes from calib/drop_location.json instead.""")
                await self.call("mock_add_object", {
                    "name": "tray", "x": 0.18, "y": 0.12, "color": "green", "shape": "tray", "radius_m": 0.04,
                })
                place = await self.call("place_at", {"x": 0.18, "y": 0.12, "z": 0.04})
                assert place.get("ok"), f"place failed: {place}"
                self.pause()

                # 8 ─ Verify ----------------------------------------------------------
                self.banner("mock_scene_state — verify the outcome", """
                    Never trust a returned True alone: re-observe. Here the ground
                    truth confirms the keys moved from their start spot to the tray.""")
                after = await self.call("mock_scene_state", {})
                moved = after["objects"]["keys"]
                print(f"  {DIM}→ keys now at ({moved['x']}, {moved['y']}, {moved['z']}) m, "
                      f"held_object={after['held_object']}.{RESET}")
                assert abs(moved["x"] - 0.18) < 0.05 and abs(moved["y"] - 0.12) < 0.05, "keys did not arrive at the tray"
                self.pause()

                # 9 ─ Safety + replay ---------------------------------------------------
                self.banner("estop + replay — the safety net and the black box", """
                    estop() holds the arm at its current position (it does not drop
                    torque). Every call you just made was logged to runs/<UTC>/calls.jsonl
                    with args, results and durations; observe frames went to frames/.
                    Replay any session with:
                      uv run python scripts/replay_run.py --latest""")
                await self.call("estop", {})
                runs = sorted((REPO_ROOT / "runs").glob("20*"), key=lambda p: p.name)
                if runs:
                    print(f"  {DIM}→ this tour's log: {runs[-1].relative_to(REPO_ROOT)}/calls.jsonl{RESET}")

        print(f"\n{BOLD}{GREEN}TOUR COMPLETE{RESET} — you just ran observe → localize → geometry →")
        print("obstacles → pick → place → verify → estop, the full DESK-CORE loop.")
        print(f"\nNext steps:")
        print(f"  • Explore every tool interactively:  uv run python scripts/mcp_tui.py --mock")
        print(f"  • Voice/text agent with camera view: uv run python scripts/agent_tui.py --mock")
        print(f"  • Full guide (calibration deep-dive included): docs/interactive-guide.html")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto", action="store_true", help="run without interactive pauses")
    args = ap.parse_args()
    if not sys.stdout.isatty():
        args.auto = True
    try:
        asyncio.run(Tour(args.auto).run())
    except KeyboardInterrupt:
        print("\nTour stopped. Nothing on the (simulated) desk was harmed.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
