import math

import pytest

from swarm.metrics import recovery_time, summarise_failure, summarise_run, time_to_threshold
from swarm.world import CoverageGrid


# ---------------- fresh coverage on the grid ----------------
def test_last_seen_updates_but_first_seen_does_not():
    g = CoverageGrid(100, 100, 10)
    g.mark_footprint(50, 50, 15, t=1.0)
    g.mark_footprint(50, 50, 15, t=5.0)
    r, c = g.cell_of(50, 50)
    assert g.first_seen[r, c] == 1.0
    assert g.last_seen[r, c] == 5.0


def test_fresh_coverage_expires_after_horizon():
    g = CoverageGrid(100, 100, 10)
    g.mark_footprint(50, 50, 500, t=0.0)            # see everything at t=0
    assert g.fresh_coverage(t=100, horizon=120) == 1.0
    assert g.fresh_coverage(t=200, horizon=120) == 0.0
    assert g.coverage() == 1.0                      # classic coverage never decays


def test_fresh_coverage_of_empty_grid_is_zero():
    assert CoverageGrid(100, 100, 10).fresh_coverage(t=0, horizon=60) == 0.0


# ---------------- time series metrics ----------------
def test_time_to_threshold_first_crossing():
    assert time_to_threshold([0, 10, 20, 30], [0.1, 0.4, 0.6, 0.9], 0.5) == 20


def test_time_to_threshold_never_reached_is_nan():
    assert math.isnan(time_to_threshold([0, 10], [0.1, 0.2], 0.5))


def test_summary_with_detections():
    s = summarise_run([0, 10, 20], [0.2, 0.6, 0.95], [0.2, 0.6, 0.9], [15.0, 12.0])
    assert s["detected"] and s["n_detections"] == 2
    assert s["first_detection_s"] == 12.0           # earliest, even if given out of order
    assert s["t_cov50_s"] == 10 and s["t_cov90_s"] == 20
    assert s["final_coverage"] == 0.95
    assert s["mean_fresh_coverage"] == pytest.approx(0.5667, abs=1e-4)


def test_summary_without_detections_uses_nan_not_zero():
    """0 would look like an instant detection and wreck the averages; NaN means 'never'."""
    s = summarise_run([0, 10], [0.1, 0.2], [0.1, 0.2], [])
    assert not s["detected"]
    assert math.isnan(s["first_detection_s"])


def test_summary_rejects_mismatched_series():
    with pytest.raises(ValueError):
        summarise_run([0, 10], [0.1], [0.1, 0.2], [])


# --- Week 3: post-failure metrics -------------------------------------------


def test_recovery_time_cases():
    t = [0, 10, 20, 30, 40, 50]
    assert recovery_time(t, [1, 1, 1, 1, 1, 1], t_fail=10, healthy=0.95) == 0.0   # never dipped
    assert recovery_time(t, [1, 1, 0.8, 0.9, 1, 1], t_fail=10, healthy=0.95) == 30.0
    assert math.isnan(recovery_time(t, [1, 1, 0.8, 0.9, 1, 0.7], t_fail=10, healthy=0.95))


def test_summarise_failure_counts_only_what_happens_after_the_failure():
    t = [0, 10, 20, 30]
    out = summarise_failure(t, [1.0, 1.0, 0.6, 0.8], detection_times=[5, 25, 28], t_fail=10)
    assert out["failure_t_s"] == 10
    assert out["min_fresh_after_failure"] == 0.6
    assert out["detections_after_failure"] == 2
    assert out["time_to_detect_after_failure_s"] == 15
    assert math.isnan(out["recovery_s"])


def test_summarise_failure_without_failure_is_all_nan():
    out = summarise_failure([0, 1], [1, 1], [0.5], t_fail=None)
    assert all(math.isnan(v) for v in out.values())
