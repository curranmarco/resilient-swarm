"""Per-run metrics. Pure functions over recorded time series, no simulator imports."""
from __future__ import annotations

import math

import numpy as np


def time_to_threshold(t, values, threshold: float) -> float:
    """First time at which `values` reaches `threshold`; NaN if it never does."""
    values = np.asarray(values, dtype=float)
    hit = np.nonzero(values >= threshold)[0]
    return float(np.asarray(t, dtype=float)[hit[0]]) if hit.size else math.nan


def summarise_run(t, coverage, fresh_coverage, detection_times) -> dict:
    """Scalar summary of one run (one CSV row).

    t, coverage, fresh_coverage: equal-length series sampled over the run.
    detection_times: time of every detection event (may be empty).
    """
    t = np.asarray(t, dtype=float)
    if len(t) == 0 or len(coverage) != len(t) or len(fresh_coverage) != len(t):
        raise ValueError("t, coverage and fresh_coverage must be non-empty and the same length")
    detection_times = sorted(detection_times)
    return {
        "detected": bool(detection_times),
        "first_detection_s": detection_times[0] if detection_times else math.nan,
        "n_detections": len(detection_times),
        "final_coverage": float(coverage[-1]),
        "t_cov50_s": time_to_threshold(t, coverage, 0.5),
        "t_cov90_s": time_to_threshold(t, coverage, 0.9),
        "mean_fresh_coverage": float(np.mean(fresh_coverage)),
    }


def recovery_time(t, values, t_fail: float, healthy: float) -> float:
    """Seconds after t_fail until `values` is back at or above `healthy` for good.

    0.0  never dipped below `healthy` after the failure (within the run)
    NaN  still below `healthy` at the end of the run (never recovered)
    """
    t = np.asarray(t, dtype=float)
    values = np.asarray(values, dtype=float)
    after = t >= t_fail
    below = np.nonzero(after & (values < healthy))[0]
    if below.size == 0:
        return 0.0
    last_below = below[-1]
    if last_below == len(t) - 1:
        return math.nan
    return float(t[last_below + 1] - t_fail)


def summarise_failure(t, fresh_coverage, detection_times, t_fail: float | None,
                      healthy: float = 0.95) -> dict:
    """What happened after the first failure (all NaN if the run had no failure).

    fresh_coverage is the signal that shows a failure: the lost drone's area
    stops being revisited and goes stale. `healthy` is the fresh-coverage level
    we treat as "the team is doing its job" (all-healthy runs sit at 100%).
    """
    keys = ("failure_t_s", "mean_fresh_after_failure", "min_fresh_after_failure",
            "recovery_s", "detections_after_failure", "time_to_detect_after_failure_s")
    if t_fail is None:
        return dict.fromkeys(keys, math.nan)
    t = np.asarray(t, dtype=float)
    fresh = np.asarray(fresh_coverage, dtype=float)
    after = t >= t_fail
    later = sorted(d for d in detection_times if d >= t_fail)
    return {
        "failure_t_s": float(t_fail),
        "mean_fresh_after_failure": float(fresh[after].mean()) if after.any() else math.nan,
        "min_fresh_after_failure": float(fresh[after].min()) if after.any() else math.nan,
        "recovery_s": recovery_time(t, fresh, t_fail, healthy),
        "detections_after_failure": len(later),
        "time_to_detect_after_failure_s": later[0] - t_fail if later else math.nan,
    }
