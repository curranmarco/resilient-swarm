"""Week 1 demo: 3 drones sweep the arena in strips and look for the moving target.

Usage (from the repo root):
    python -m experiments.week1_demo --seed 0 --gif docs/media/week1_sweep.gif
"""
from __future__ import annotations

import argparse

from sim2d.animate import animate
from sim2d.scripted import strip_sweeps
from sim2d.sim import SimConfig, Simulation


def run(seed: int, duration: float = 900.0) -> Simulation:
    cfg = SimConfig(seed=seed)
    sim = Simulation(cfg)
    plans = strip_sweeps(cfg.width, cfg.height, cfg.n_drones,
                         spacing=2 * cfg.sensor_radius * 0.9, repeats=10)
    for drone, plan in zip(sim.drones, plans):
        drone.set_waypoints(plan)
    sim.run(duration)
    return sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--gif", default=None, help="write an animation to this path (.gif or .mp4)")
    args = ap.parse_args()

    sim = run(args.seed, args.duration)
    first = sim.first_detection_time
    print(f"seed={args.seed}  final coverage={sim.grid.coverage()*100:.1f}%  "
          f"first detection={'none' if first is None else f'{first:.1f}s'}  "
          f"detections={len(sim.detections)}")
    if args.gif:
        animate(sim, args.gif)
        print(f"wrote {args.gif}")


if __name__ == "__main__":
    main()
