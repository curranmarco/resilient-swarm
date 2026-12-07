"""Seeded scenario runner: run one method over many seeds and write results CSVs.

Usage (from the repo root):
    python -m experiments.runner --method static --seeds 20
    python -m experiments.runner --method static --seeds 20 --duration 900 --out experiments/results

Writes two files per batch:
    <out>/<method>_summary.csv     one row per seed (the numbers for the results table)
    <out>/<method>_timeseries.csv  coverage / fresh coverage / drones alive every few seconds
                                   (the data behind "coverage over time" plots)
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from sim2d.sim import SimConfig, Simulation
from swarm.metrics import summarise_run
from swarm.partition import StaticPartition


# ----------------------------------------------------------------------------
# Controllers: the glue between a planner in swarm/ and the simulator.
# on_start is called once before the first step, on_step after every step.
# Week 3's reassign-on-failure controller will do its work in on_step.
# ----------------------------------------------------------------------------
class StaticController:
    def __init__(self, cfg: SimConfig):
        spacing = 2 * cfg.sensor_radius * 0.9   # 10% overlap between neighbouring passes
        self.planner = StaticPartition(cfg.width, cfg.height, spacing)

    def on_start(self, sim: Simulation) -> None:
        plans = self.planner.plan([d.pos for d in sim.drones])
        for drone, plan in zip(sim.drones, plans):
            drone.set_waypoints(plan)

    def on_step(self, sim: Simulation) -> None:
        pass   # static: never re-plans


METHODS = {"static": StaticController}


@dataclass
class RunSettings:
    duration: float = 900.0         # s, equal to one full battery
    sample_every: float = 5.0       # s between time-series samples
    fresh_horizon: float = 300.0    # s; a cell is "fresh" if seen in the last 300 s
    sim_overrides: dict = field(default_factory=dict)   # e.g. {"n_drones": 2}


def run_one(method: str, seed: int, settings: RunSettings | None = None):
    """Run one seeded scenario. Returns (summary_row, timeseries_rows)."""
    s = settings or RunSettings()
    cfg = SimConfig(seed=seed, **s.sim_overrides)
    sim = Simulation(cfg)
    controller = METHODS[method](cfg)
    controller.on_start(sim)

    every = max(1, round(s.sample_every / cfg.dt))
    n_steps = round(s.duration / cfg.dt)
    ts, cov, fresh, alive = [], [], [], []

    def sample() -> None:
        ts.append(sim.t)
        cov.append(sim.grid.coverage())
        fresh.append(sim.grid.fresh_coverage(sim.t, s.fresh_horizon))
        alive.append(sum(d.alive for d in sim.drones))

    sample()
    for k in range(1, n_steps + 1):
        sim.step()
        controller.on_step(sim)
        if k % every == 0 or k == n_steps:
            sample()
        if not any(d.alive for d in sim.drones):
            if ts[-1] != sim.t:
                sample()
            break

    summary = {"method": method, "seed": seed, "duration_s": s.duration}
    summary.update(summarise_run(ts, cov, fresh, [d.t for d in sim.detections]))
    series = [
        {"method": method, "seed": seed, "t_s": t, "coverage": c, "fresh_coverage": f,
         "drones_alive": a}
        for t, c, f, a in zip(ts, cov, fresh, alive)
    ]
    return summary, series


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def run_batch(method: str, seeds, out_dir, settings: RunSettings | None = None):
    """Run every seed, write the two CSVs, return (summary_rows, summary_path, series_path)."""
    out_dir = Path(out_dir)
    summaries, series = [], []
    for seed in seeds:
        row, ts = run_one(method, seed, settings)
        summaries.append(row)
        series += ts
    summary_path = out_dir / f"{method}_summary.csv"
    series_path = out_dir / f"{method}_timeseries.csv"
    _write_csv(summary_path, summaries)
    _write_csv(series_path, series)
    return summaries, summary_path, series_path


def describe(summaries: list[dict]) -> str:
    """One-paragraph console summary of a batch."""
    n = len(summaries)
    found = [r["first_detection_s"] for r in summaries if r["detected"]]
    median = statistics.median(found) if found else math.nan
    cov = sum(r["final_coverage"] for r in summaries) / n
    fresh = sum(r["mean_fresh_coverage"] for r in summaries) / n
    return (f"{summaries[0]['method']}: detected {len(found)}/{n} | "
            f"median first detection {median:.1f} s | "
            f"mean final coverage {cov * 100:.1f}% | mean fresh coverage {fresh * 100:.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--method", default="static", choices=sorted(METHODS))
    ap.add_argument("--seeds", type=int, default=20, help="run seeds 0..N-1")
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--out", default="experiments/results")
    args = ap.parse_args()

    settings = RunSettings(duration=args.duration)
    summaries, sp, tp = run_batch(args.method, range(args.seeds), args.out, settings)
    print(describe(summaries))
    print(f"wrote {sp}\nwrote {tp}")


if __name__ == "__main__":
    main()
