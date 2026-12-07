"""Area partition planners.

StaticPartition (baseline): split the arena into one rectangular strip per
drone, give each drone the strip that is cheapest for it to reach, and fly a
lawnmower over it for the whole mission. Nothing reacts to failures: that is
the point of a baseline.

ReassignOnFailure: identical plan at the start, but when the failure detector
declares a drone lost, the arena is re-split among the survivors and each
survivor is sent to its new strip (optimal assignment by travel distance).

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


def assign_min_cost(cost) -> list[int]:
    """Optimal one-to-one assignment for a square cost matrix.

    cost[i, j] = cost of giving region j to drone i. Returns `assignment`
    with assignment[i] = j, minimising the total cost. Brute force over all
    permutations: exact (the same answer the Hungarian algorithm gives) and
    cheap for the 2-5 drones we use. If teams grow past ~8, swap this for
    scipy.optimize.linear_sum_assignment.
    """
    cost = np.asarray(cost, dtype=float)
    n = cost.shape[0]
    if cost.shape != (n, n):
        raise ValueError("cost matrix must be square (one region per drone)")
    if n > 8:
        raise ValueError("brute-force assignment is only meant for small teams (n <= 8)")
    best = min(permutations(range(n)), key=lambda p: sum(cost[i, p[i]] for i in range(n)))
    return list(best)


def assign_regions(starts, entry_points) -> list[int]:
    """Give each drone one region, minimising total distance to the regions' entry points.

    Returns `assignment` where assignment[drone_index] = region_index.
    """
    starts = np.asarray(starts, dtype=float)
    entry_points = np.asarray(entry_points, dtype=float)
    if len(entry_points) != len(starts):
        raise ValueError("need exactly one region per drone")
    cost = np.linalg.norm(starts[:, None, :] - entry_points[None, :, :], axis=2)
    return assign_min_cost(cost)


def lawnmower_from(region: Region, spacing: float, start) -> list[np.ndarray]:
    """The lawnmower over `region` that begins at the corner nearest `start`.

    A region can be swept four ways (passes left-to-right or right-to-left,
    first pass going up or down). They cover exactly the same ground; the only
    difference is where the drone has to fly to begin. A drone that is
    re-tasked mid-mission should not cross the arena to reach a fixed corner.
    """
    base = lawnmower(region, spacing)
    start = np.asarray(start, dtype=float)
    variants = []
    for flip_x in (False, True):
        for flip_y in (False, True):
            wps = [
                np.array([region.x0 + region.x1 - w[0] if flip_x else w[0],
                          region.y0 + region.y1 - w[1] if flip_y else w[1]])
                for w in base
            ]
            variants.append(wps)
    return min(variants, key=lambda wps: float(np.linalg.norm(wps[0] - start)))


def _repeat(sweep: list[np.ndarray], repeats: int) -> list[np.ndarray]:
    """Fly the same sweep `repeats` times, looping back to its first corner each time.

    Why a loop and not back-and-forth (sweep, then the sweep reversed): with
    back-and-forth, the passes at the ends of the region are flown twice in a
    row and then not again for two whole sweeps, so their revisit gap is 2x
    the sweep time. With a loop, every cell is revisited once per sweep plus
    the short flight back. For a 200 m strip (2 survivors) that is ~430 s vs
    ~240 s, i.e. the difference between parts of the strip going stale or not
    under the 300 s freshness horizon. The flight back costs ~10%, but
    persistent search cares about the worst revisit gap, not total distance.
    """
    plan: list[np.ndarray] = []
    for _ in range(repeats):
        plan += sweep
    return plan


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
        return [_repeat(sweeps[region_idx], self.repeats) for region_idx in self.assignment]


class ReassignOnFailure(StaticPartition):
    """Reassign-on-failure planner.

    plan() is inherited unchanged, so before any failure this method flies
    exactly the same paths as the static baseline. Any difference in the
    results is therefore caused by the reaction to the failure, nothing else.

    replan() is called when the failure detector declares drones lost. A
    persistent search never "finishes" an area (the target keeps moving, so
    every strip has to be revisited forever), so the lost drone's work is its
    whole strip. Rather than bolting that strip onto one neighbour, the arena
    is split again into equal strips, one per survivor: each survivor's strip
    simply widens to absorb the gap, and the load stays balanced. Survivors are
    matched to the new strips by optimal assignment on travel distance, and
    each starts its sweep from the corner nearest to where it is.
    """

    name = "reassign"

    def replan(self, survivor_positions: dict) -> dict[int, list[np.ndarray]]:
        """survivor_positions: {drone_id: (x, y)}. Returns {drone_id: waypoints}."""
        if not survivor_positions:
            return {}
        ids = sorted(survivor_positions)
        pos = np.array([survivor_positions[i] for i in ids], dtype=float)
        self.regions = strip_partition(self.width, self.height, len(ids))
        # Cost of region j for drone i = distance to that region's best starting corner.
        cost = np.array([
            [np.linalg.norm(lawnmower_from(r, self.spacing, p)[0] - p) for r in self.regions]
            for p in pos
        ])
        self.assignment = assign_min_cost(cost)
        return {
            i: _repeat(lawnmower_from(self.regions[j], self.spacing, p), self.repeats)
            for i, p, j in zip(ids, pos, self.assignment)
        }
