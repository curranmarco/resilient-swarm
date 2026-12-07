"""Hand-scripted sweep plans used to exercise the simulator in Week 1.

This is NOT the Week 2 baseline allocator (that is swarm.partition.StaticPartition);
it is the simplest plan that proves drones can sweep the arena and find the target.
Kept so the Week 1 demo and tests still run unchanged.
"""
from __future__ import annotations

import numpy as np


def lawnmower(x0: float, x1: float, height: float, spacing: float) -> list[np.ndarray]:
    """Vertical back-and-forth passes covering the strip x0..x1, spaced `spacing` apart."""
    xs = np.arange(x0 + spacing / 2, x1, spacing)
    wps = []
    for i, x in enumerate(xs):
        ys = (0.0, height) if i % 2 == 0 else (height, 0.0)
        wps.append(np.array([x, ys[0]]))
        wps.append(np.array([x, ys[1]]))
    return wps


def strip_sweeps(width: float, height: float, n_drones: int, spacing: float, repeats: int = 1):
    """One lawnmower per equal-width vertical strip, flown `repeats` times (out and back).

    A moving target can walk into an already-swept strip, so one pass is not enough.
    """
    edges = np.linspace(0, width, n_drones + 1)
    plans = []
    for i in range(n_drones):
        one = lawnmower(edges[i], edges[i + 1], height, spacing)
        plan = []
        for r in range(repeats):
            plan += one if r % 2 == 0 else one[::-1]
        plans.append(plan)
    return plans
