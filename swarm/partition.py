"""Static area partition: the baseline allocator.

Split the arena into one rectangular region per drone, give each drone the
region that is cheapest for it to reach, and fly a lawnmower over it for the
whole mission. Nothing reacts to failures: that is the point of a baseline.

Simulator-independent: positions in, waypoint lists out.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class Region:
    """Axis-aligned rectangle [x0, x1] x [y0, y1]."""

    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def contains(self, x: float, y: float, tol: float = 1e-9) -> bool:
        return (self.x0 - tol <= x <= self.x1 + tol) and (self.y0 - tol <= y <= self.y1 + tol)


def strip_partition(width: float, height: float, n: int) -> list[Region]:
    """n equal-width vertical strips that exactly tile the arena, left to right."""
    if n < 1:
        raise ValueError("need at least one region")
    edges = np.linspace(0.0, width, n + 1)
    return [Region(float(edges[i]), float(edges[i + 1]), 0.0, height) for i in range(n)]


def lawnmower(region: Region, spacing: float) -> list[np.ndarray]:
    """Vertical back-and-forth passes over `region`, `spacing` metres apart.

    The first and last passes sit spacing/2 in from the edges, so with
    spacing <= 2 * sensor_radius every point in the region is swept.
    """
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    n_passes = max(1, int(np.ceil(region.width / spacing)))
    # Spread the passes evenly so the strip is covered edge to edge
    # even when width is not a multiple of spacing.
    step = region.width / n_passes
    xs = region.x0 + step * (np.arange(n_passes) + 0.5)
    wps = []
    for i, x in enumerate(xs):
        ys = (region.y0, region.y1) if i % 2 == 0 else (region.y1, region.y0)
        wps.append(np.array([x, ys[0]]))
        wps.append(np.array([x, ys[1]]))
    return wps


def assign_regions(starts, entry_points) -> list[int]:
    """Give each drone one region, minimising total distance to the regions' entry points.

    Returns `assignment` where assignment[drone_index] = region_index.
    Brute force over permutations: exact, and cheap for the 2-5 drones we use.
    (Week 3's reassignment can swap in the Hungarian algorithm if n grows.)
    """
    starts = np.asarray(starts, dtype=float)
    entry_points = np.asarray(entry_points, dtype=float)
    n = len(starts)
    if len(entry_points) != n:
        raise ValueError("need exactly one region per drone")
    if n > 8:
        raise ValueError("brute-force assignment is only meant for small teams (n <= 8)")
    cost = np.linalg.norm(starts[:, None, :] - entry_points[None, :, :], axis=2)
    best = min(permutations(range(n)), key=lambda p: sum(cost[i, p[i]] for i in range(n)))
    return list(best)


class StaticPartition:
    """Baseline planner: fixed strips, fixed assignment, repeated lawnmower sweeps."""

    name = "static"

    def __init__(self, width: float, height: float, spacing: float, repeats: int = 20):
        self.width = width
        self.height = height
        self.spacing = spacing
        self.repeats = repeats
        self.regions: list[Region] = []
        self.assignment: list[int] = []

    def plan(self, drone_positions) -> list[list[np.ndarray]]:
        """One waypoint list per drone, in the same order as `drone_positions`."""
        n = len(drone_positions)
        self.regions = strip_partition(self.width, self.height, n)
        sweeps = [lawnmower(r, self.spacing) for r in self.regions]
        self.assignment = assign_regions(drone_positions, [s[0] for s in sweeps])
        plans = []
        for region_idx in self.assignment:
            one = sweeps[region_idx]
            plan: list[np.ndarray] = []
            for r in range(self.repeats):
                # Reverse every other pass so the drone never flies back across the strip empty.
                plan += one if r % 2 == 0 else one[::-1]
            plans.append(plan)
        return plans
