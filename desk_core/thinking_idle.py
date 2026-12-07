"""Short, preemptible idle gestures and the interlock with overhead scans."""
from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

try:
    import fcntl
except ImportError:
    fcntl = None

START_DELAY_S = 0.35
PERIOD_S = 0.08
MAX_IDLE_S = 30.0
MAX_STEP_TICKS = 9
PULSE_TICKS = 20
GESTURES = ((7, 44), (6, -32), (8, -18))
SCAN_LOCK = Path.home() / ".cache" / "desk-core" / "overhead-scan.lock"
log = logging.getLogger(__name__)


def gesture(sample: int, center: dict[int, int], ranges: dict[int, tuple[int, int]]) -> tuple[int, int]:
    phase, offset = divmod(sample, PULSE_TICKS)
    mid, amplitude = GESTURES[phase % len(GESTURES)]
    lo, hi = ranges[mid]
    peak = min(hi, max(lo, center[mid] + amplitude))
    if peak == center[mid] and mid != 8:
        peak = min(hi, max(lo, center[mid] - amplitude))
    return mid, round(center[mid] + (peak - center[mid]) * math.sin(math.pi * (offset + 1) / PULSE_TICKS) ** 2)


@contextmanager
def _scan_lock(mode):
    SCAN_LOCK.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with SCAN_LOCK.open("ab") as handle:
        def acquire():
            try:
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

        yield acquire


@contextmanager
def idle_window():
    if fcntl is None:
        yield False
    else:
        with _scan_lock(fcntl.LOCK_EX) as acquire:
            yield acquire()


@asynccontextmanager
async def overhead_scan():
    if fcntl is None:
        yield
    else:
        with _scan_lock(fcntl.LOCK_SH) as acquire:
            while not acquire():
                await asyncio.sleep(0.02)
            yield


async def paused(stop: asyncio.Event, delay: float) -> bool:
    try:
        await asyncio.wait_for(stop.wait(), delay)
    except TimeoutError:
        pass
    return stop.is_set()


@dataclass
class _IdleRun:
    lease: str
    stop: asyncio.Event
    task: asyncio.Task


class ThinkingIdle:
    def __init__(self):
        self._run: _IdleRun | None = None
        self.write_lock = asyncio.Lock()

    def start(self, play: Callable[[asyncio.Event], Awaitable[None]]) -> str | None:
        if self._run is not None and not (self._run.task.done() or self._run.stop.is_set()):
            return None
        stop = asyncio.Event()

        async def run():
            try:
                if not await paused(stop, START_DELAY_S):
                    deadline = asyncio.get_running_loop().call_later(MAX_IDLE_S, stop.set)
                    try:
                        await play(stop)
                    finally:
                        deadline.cancel()
            except Exception as exc:
                log.warning("Thinking idle stopped: %s", exc)

        lease = uuid4().hex
        self._run = _IdleRun(lease, stop, asyncio.create_task(run()))
        return lease

    def interrupt(self, lease: str | None = None):
        run = self._run
        if run is not None and (lease is None or run.lease == lease):
            run.stop.set()

    async def stop(self, lease: str | None = None):
        self.interrupt(lease)
        # Let the last submitted step settle or abort before handing over control.
        async with self.write_lock:
            pass
