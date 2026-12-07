import csv
import math
from itertools import pairwise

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
