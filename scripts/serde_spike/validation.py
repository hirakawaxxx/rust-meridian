"""Mean comparison and step runner for serde spike scripts."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable

_REL_TOL = 1e-5
_ABS_TOL = 1e-6

logger = logging.getLogger(__name__)


def check_mean(channel: str, metric: str, official: float, rust: float) -> None:
    finite = math.isfinite(official) and math.isfinite(rust)
    if finite and math.isclose(official, rust, rel_tol=_REL_TOL, abs_tol=_ABS_TOL):
        return
    reason = "mean mismatch" if finite else "non-finite value"
    raise ValueError(
        f"{reason}: channel={channel!r} metric={metric!r} official={official} "
        f"rust={rust} rel_tol={_REL_TOL} abs_tol={_ABS_TOL}"
    )


def run_steps(steps: Iterable[tuple[str, Callable[[], object]]]) -> int:
    failed = False
    for name, fn in steps:
        start = time.perf_counter()
        try:
            result = fn()
            elapsed = time.perf_counter() - start
            suffix = f": {result}" if result is not None else ""
            print(f"[OK]   {name} ({elapsed:.1f}s){suffix}")
        except Exception:
            failed = True
            logger.exception("[FAIL] %s", name)
    return 1 if failed else 0
