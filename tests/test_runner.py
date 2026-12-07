import csv
import math
from itertools import pairwise

import numpy as np
import pytest

from experiments.runner import RunSettings, run_batch, run_one

SHORT = RunSettings(duration=120.0)


def test_same_seed_gives_identical_summary():
    a, _ = run_one("static", 4, SHORT)
    b, _ = run_one("static", 4, SHORT)
    assert {k: v for k, v in a.items() if not (isinstance(v, float) and math.isnan(v))} == \
           {k: v for k, v in b.items() if not (isinstance(v, float) and math.isnan(v))}


def test_timeseries_is_sampled_at_fixed_interval_and_monotone():
    _, series = run_one("static", 0, RunSettings(duration=60.0, sample_every=5.0))
    ts = [r["t_s"] for r in series]
    assert ts[0] == 0 and ts[-1] == 60
    assert len(ts) == 13                                   # 0, 5, ..., 60
    cov = [r["coverage"] for r in series]
    assert all(b >= a for a, b in pairwise(cov))       # coverage never decreases


def test_batch_writes_csvs(tmp_path):
    _, sp, tp = run_batch("static", range(3), tmp_path, SHORT)
    assert sp.name == "static_none_summary.csv"
    with sp.open() as fh:
        rows = list(csv.DictReader(fh))
    assert [r["seed"] for r in rows] == ["0", "1", "2"]
    assert "first_detection_s" in rows[0]
    with tp.open() as fh:
        assert {r["seed"] for r in csv.DictReader(fh)} == {"0", "1", "2"}


def test_week2_done_criterion_twenty_seeded_baseline_runs(tmp_path):
    """Done when: 20 seeded baseline runs produce a results CSV."""
    summaries, sp, _ = run_batch("static", range(20), tmp_path)
    with sp.open() as fh:
        assert len(list(csv.DictReader(fh))) == 20
    assert sum(r["detected"] for r in summaries) >= 18
    assert all(r["final_coverage"] > 0.99 for r in summaries)


# --- Week 3: failure scenarios and reassignment -----------------------------
MID = RunSettings(scenario="mid")


def test_both_methods_identical_until_the_failure():
    """Same seed + same scenario: static and reassign fly the same paths until the
    failure is detected, so any later difference is caused by the reaction."""
    from experiments.runner import simulate
    s_sim, _, _ = simulate("static", 3, MID)
    r_sim, r_ctl, _ = simulate("reassign", 3, MID)
    declared = r_ctl.declared_failed[1]
    k = s_sim.history.t.index(declared) - 1             # last step before the re-plan
    assert np.allclose(s_sim.history.drone_pos[k], r_sim.history.drone_pos[k])
    assert np.allclose(s_sim.history.target_pos, r_sim.history.target_pos)


def test_failure_is_declared_within_the_heartbeat_timeout():
    row, _ = run_one("reassign", 0, MID)
    assert row["failure_t_s"] == 450
    assert 0 < row["detect_latency_s"] <= MID.heartbeat_timeout + MID.heartbeat_period


def test_static_never_declares_anything():
    row, _ = run_one("static", 0, MID)
    assert math.isnan(row["detect_latency_s"])


@pytest.mark.parametrize("kind", ["battery", "comms"])
def test_week3_done_criterion_reassign_takes_over_lost_area(kind):
    """Done when: a drone dies and the others take over. Measured: after the
    failure, reassign keeps the arena fresh and recovers; static does not."""
    s = RunSettings(scenario="mid", failure_kind=kind)
    for seed in range(5):
        static, _ = run_one("static", seed, s)
        reassign, _ = run_one("reassign", seed, s)
        assert reassign["mean_fresh_after_failure"] > static["mean_fresh_after_failure"] + 0.05
        assert reassign["recovery_s"] == reassign["recovery_s"]      # not NaN: recovered
        assert math.isnan(static["recovery_s"])                     # static never recovers


def test_double_failure_leaves_one_drone_searching_everything():
    from experiments.runner import simulate
    sim, ctl, _ = simulate("reassign", 0, RunSettings(scenario="double"))
    assert sorted(ctl.declared_failed) == [0, 1]
    xs = [w[0] for w in sim.drones[2].waypoints]
    assert min(xs) < 30 and max(xs) > 370
