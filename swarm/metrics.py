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
