"""Seeded scenario runner: run one method over many seeds and write results CSVs.

Usage (from the repo root):
    python -m experiments.runner --method static --seeds 20
    python -m experiments.runner --method reassign --scenario mid --kind battery --seeds 20
    python -m experiments.runner --method all --scenario mid --seeds 20   # every method

Writes two files per (method, scenario):
    <out>/<method>_<tag>_summary.csv     one row per seed (the numbers for the results table)
    <out>/<method>_<tag>_timeseries.csv  coverage / fresh coverage / drones alive every few
                                         seconds (the data behind "coverage over time" plots)
where <tag> is the scenario name, plus the failure kind if there is a failure
(e.g. reassign_mid_battery_summary.csv, static_none_summary.csv).
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from experiments.scenarios import SCENARIOS, failures_for
from sim2d.failures import KINDS
from sim2d.sim import SimConfig, Simulation
from swarm.failure_detector import HeartbeatMonitor
from swarm.metrics import summarise_failure, summarise_run
from swarm.partition import ReassignOnFailure, StaticPartition


@dataclass
class RunSettings:
    duration: float = 900.0         # s, equal to one full battery
    sample_every: float = 5.0       # s between time-series samples
    fresh_horizon: float = 300.0    # s; a cell is "fresh" if seen in the last 300 s
    scenario: str = "none"          # key of experiments.scenarios.SCENARIOS
    failure_kind: str = "battery"   # "battery" or "comms"
    heartbeat_period: float = 1.0   # s between heartbeats (MAVLink HEARTBEAT is 1 Hz)
    heartbeat_timeout: float = 3.0  # s of silence before a drone is declared lost
    sim_overrides: dict = field(default_factory=dict)   # e.g. {"n_drones": 2}

    @property
    def tag(self) -> str:
        return self.scenario if self.scenario == "none" else f"{self.scenario}_{self.failure_kind}"


# ----------------------------------------------------------------------------
# Controllers: the glue between a planner in swarm/ and the simulator.
# on_start is called once before the first step, on_step after every step.
# A controller plays the ground station: it may read drone positions
# (telemetry) and receive heartbeats, but it is never told about failures.
# ----------------------------------------------------------------------------
class StaticController:
    planner_cls = StaticPartition

    def __init__(self, cfg: SimConfig, settings: RunSettings):
        spacing = 2 * cfg.sensor_radius * 0.9   # 10% overlap between neighbouring passes
        self.planner = self.planner_cls(cfg.width, cfg.height, spacing)
        self.declared_failed: dict[int, float] = {}   # stays empty: static never notices

    def on_start(self, sim: Simulation) -> None:
        plans = self.planner.plan([d.pos for d in sim.drones])
        for drone, plan in zip(sim.drones, plans):
            drone.set_waypoints(plan)

    def on_step(self, sim: Simulation) -> None:
        pass   # static: never re-plans


class ReassignController(StaticController):
    """Same start as static; re-splits the arena among survivors when a drone goes silent."""

    planner_cls = ReassignOnFailure

    def __init__(self, cfg: SimConfig, settings: RunSettings):
        super().__init__(cfg, settings)
        self.hb_every = max(1, round(settings.heartbeat_period / cfg.dt))   # in sim steps
        self.timeout = settings.heartbeat_timeout
        self.monitor: HeartbeatMonitor | None = None
        self._steps = 0

    def on_start(self, sim: Simulation) -> None:
        super().on_start(sim)
        self.monitor = HeartbeatMonitor([d.id for d in sim.drones], self.timeout, t0=sim.t)
        self.declared_failed = self.monitor.declared_failed   # same dict, kept up to date

    def on_step(self, sim: Simulation) -> None:
        self._steps += 1
        if self._steps % self.hb_every == 0:
            # Only drones whose link works can get a heartbeat through.
            for d in sim.drones:
                if d.contributing:
                    self.monitor.beat(d.id, sim.t)
        if not self.monitor.check(sim.t):
            return
        survivors = {i: sim.drones[i].pos for i in self.monitor.alive_ids}
        for i, plan in self.planner.replan(survivors).items():
            # A command to a drone whose link is down never arrives. (Only matters if a
            # second drone dropped in the last few seconds and has not been declared yet.)
            if sim.drones[i].link_up:
                sim.drones[i].set_waypoints(plan)


METHODS = {"static": StaticController, "reassign": ReassignController}


# ----------------------------------------------------------------------------
def simulate(method: str, seed: int, settings: RunSettings | None = None):
    """Run one seeded scenario. Returns (sim, controller, series) where series is
    a dict of equal-length lists sampled every `sample_every` seconds."""
    s = settings or RunSettings()
    cfg = SimConfig(seed=seed, **s.sim_overrides)
    sim = Simulation(cfg, failures=failures_for(s.scenario, s.failure_kind))
    controller = METHODS[method](cfg, s)
    controller.on_start(sim)

    every = max(1, round(s.sample_every / cfg.dt))
    n_steps = round(s.duration / cfg.dt)
    series = {"t_s": [], "coverage": [], "fresh_coverage": [], "drones_active": []}

    def sample() -> None:
        series["t_s"].append(sim.t)
        series["coverage"].append(sim.grid.coverage())
        series["fresh_coverage"].append(sim.grid.fresh_coverage(sim.t, s.fresh_horizon))
        series["drones_active"].append(sum(d.contributing for d in sim.drones))

    sample()
    for k in range(1, n_steps + 1):
        sim.step()
        controller.on_step(sim)
        if k % every == 0 or k == n_steps:
            sample()
        if not any(d.contributing for d in sim.drones):
            if series["t_s"][-1] != sim.t:
                sample()
            break
    return sim, controller, series


def run_one(method: str, seed: int, settings: RunSettings | None = None):
    """Run one seeded scenario. Returns (summary_row, timeseries_rows)."""
    s = settings or RunSettings()
    sim, controller, series = simulate(method, seed, s)
    ts, fresh = series["t_s"], series["fresh_coverage"]
    det_times = [d.t for d in sim.detections]
    t_fail = sim.failure_log[0].t if sim.failure_log else None

    summary = {"method": method, "scenario": s.scenario,
               "failure_kind": s.failure_kind if s.scenario != "none" else "",
               "seed": seed, "duration_s": s.duration}
    summary.update(summarise_run(ts, series["coverage"], fresh, det_times))
    summary.update(summarise_failure(ts, fresh, det_times, t_fail))
    # Detection latency: real failure -> failure declared by the heartbeat monitor.
    if t_fail is not None and sim.failure_log[0].drone_id in controller.declared_failed:
        summary["detect_latency_s"] = controller.declared_failed[sim.failure_log[0].drone_id] - t_fail
    else:
        summary["detect_latency_s"] = math.nan

    rows = [
        {"method": method, "scenario": s.tag, "seed": seed, "t_s": t, "coverage": c,
         "fresh_coverage": f, "drones_active": a}
        for t, c, f, a in zip(ts, series["coverage"], fresh, series["drones_active"])
    ]
    return summary, rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def run_batch(method: str, seeds, out_dir, settings: RunSettings | None = None):
    """Run every seed, write the two CSVs, return (summary_rows, summary_path, series_path)."""
    s = settings or RunSettings()
    out_dir = Path(out_dir)
    summaries, series = [], []
    for seed in seeds:
        row, ts = run_one(method, seed, s)
        summaries.append(row)
        series += ts
    summary_path = out_dir / f"{method}_{s.tag}_summary.csv"
    series_path = out_dir / f"{method}_{s.tag}_timeseries.csv"
    _write_csv(summary_path, summaries)
    _write_csv(series_path, series)
    return summaries, summary_path, series_path


def _mean(rows, key) -> float:
    vals = [r[key] for r in rows if not (isinstance(r[key], float) and math.isnan(r[key]))]
    return sum(vals) / len(vals) if vals else math.nan


def describe(summaries: list[dict]) -> str:
    """Console summary of a batch."""
    n = len(summaries)
    found = [r["first_detection_s"] for r in summaries if r["detected"]]
    median = statistics.median(found) if found else math.nan
    r0 = summaries[0]
    line = (f"{r0['method']} [{r0['scenario']} {r0['failure_kind']}]: detected {len(found)}/{n} | "
            f"median first detection {median:.1f} s | "
            f"mean fresh coverage {_mean(summaries, 'mean_fresh_coverage') * 100:.1f}%")
    if r0["scenario"] != "none":
        recovered = sum(not math.isnan(r["recovery_s"]) for r in summaries)
        line += (f"\n    after failure: mean fresh {_mean(summaries, 'mean_fresh_after_failure') * 100:.1f}%"
                 f" | min fresh {_mean(summaries, 'min_fresh_after_failure') * 100:.1f}%"
                 f" | recovered {recovered}/{n}"
                 f" | detections {_mean(summaries, 'detections_after_failure'):.0f}"
                 f" | detect latency {_mean(summaries, 'detect_latency_s'):.1f} s")
    return line


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--method", default="static", choices=[*sorted(METHODS), "all"])
    ap.add_argument("--scenario", default="none", choices=sorted(SCENARIOS))
    ap.add_argument("--kind", default="battery", choices=KINDS, help="failure kind")
    ap.add_argument("--seeds", type=int, default=20, help="run seeds 0..N-1")
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--out", default="experiments/results")
    args = ap.parse_args()

    settings = RunSettings(duration=args.duration, scenario=args.scenario, failure_kind=args.kind)
    methods = sorted(METHODS) if args.method == "all" else [args.method]
    for m in methods:
        summaries, sp, tp = run_batch(m, range(args.seeds), args.out, settings)
        print(describe(summaries))
        print(f"    wrote {sp}\n    wrote {tp}")


if __name__ == "__main__":
    main()
