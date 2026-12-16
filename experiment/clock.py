"""Host clocks captured before an environment freezes Python's time functions."""
from __future__ import annotations

import time
from collections.abc import Callable


def elapsed_time(_clock: Callable[[], float] = time.perf_counter) -> float:
    # Freezegun also patches module-level aliases of perf_counter. Function
    # defaults keep the original callable intact across world start/close.
    return _clock()


def wall_time(_clock: Callable[[], float] = time.time) -> float:
    return _clock()
