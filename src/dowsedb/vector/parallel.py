"""Automatic CPU core detection and parallel dispatch gating for Numba kernels.

Reads `NUMBA_NUM_THREADS`, Linux scheduler affinity, and cgroup v2/v1 CPU
quotas on import so Numba threads stay within container CPU limits.
"""

from __future__ import annotations

import os
from pathlib import Path

from numba import get_num_threads, set_num_threads


def _read_cgroup_v2_limit() -> int | None:
    try:
        with Path("/sys/fs/cgroup/cpu.max").open(encoding="ascii") as handle:
            parts = handle.read().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def _read_cgroup_v1_limit() -> int | None:
    try:
        with Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").open(encoding="ascii") as quota_file:
            quota = int(quota_file.read().strip())
        with Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").open(encoding="ascii") as period_file:
            period = int(period_file.read().strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def _cgroup_cpu_limit() -> int | None:
    """Return the container CPU quota on Linux (cgroup v2, then v1), if present."""
    limit = _read_cgroup_v2_limit()
    return limit if limit is not None else _read_cgroup_v1_limit()


def _detect_available_cores() -> int:
    numba_limit = max(1, int(get_num_threads()))
    env_threads = os.environ.get("NUMBA_NUM_THREADS")
    if env_threads is not None:
        try:
            requested = int(env_threads)
            if requested >= 1:
                return min(requested, numba_limit)
        except ValueError:
            pass
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    cgroup_limit = _cgroup_cpu_limit()
    if cgroup_limit is not None:
        cores = min(cores, cgroup_limit)
    return max(1, min(cores, numba_limit))


_DETECTED_CORES = _detect_available_cores()
if get_num_threads() > _DETECTED_CORES:
    set_num_threads(_DETECTED_CORES)


def available_cores() -> int:
    """Return the active CPU core count available to Numba kernels.

    Returns:
        int: Positive thread count bounded by detected cores and
            `numba.get_num_threads()`.
    """
    return max(1, min(_DETECTED_CORES, int(get_num_threads())))


def parallel_enabled(work_units: int, threshold: int) -> bool:
    """Return `True` when multiple cores are active and work meets `threshold`.

    Args:
        work_units (int): Estimated number of loop operations or rows.
        threshold (int): Minimum `work_units` required to justify parallel
            thread dispatch.

    Returns:
        bool: `True` if `available_cores() > 1` and `work_units >= threshold`.
    """
    return available_cores() > 1 and work_units >= threshold
