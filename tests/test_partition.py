from itertools import pairwise

import numpy as np
import pytest

from swarm.partition import (
    ReassignOnFailure,
    Region,
    StaticPartition,
    assign_min_cost,
    assign_regions,
    lawnmower,
    lawnmower_from,
    strip_partition,
)
from swarm.world import CoverageGrid


def test_strips_tile_arena_without_gaps_or_overlap():
    regions = strip_partition(400, 300, 3)
    assert regions[0].x0 == 0 and regions[-1].x1 == 400
    for a, b in pairwise(regions):
        assert a.x1 == pytest.approx(b.x0)          # neighbours touch: no gap, no overlap
    assert sum(r.width * r.height for r in regions) == pytest.approx(400 * 300)


def test_strip_partition_rejects_zero_regions():
    with pytest.raises(ValueError):
        strip_partition(100, 100, 0)


def test_lawnmower_stays_inside_its_region():
    r = Region(100, 233, 0, 400)
    assert all(r.contains(*w) for w in lawnmower(r, 45))


@pytest.mark.parametrize("width", [133.3, 135, 90, 44])
def test_lawnmower_covers_whole_region(width):
    """With spacing <= 2 * sensor radius, flying the waypoints sees every cell."""
    r = Region(0, width, 0, 200)
    radius = 25
    grid = CoverageGrid(width, 200, 5)
    wps = lawnmower(r, spacing=2 * radius * 0.9)
    for a, b in pairwise(wps):                  # sample densely along each leg
        for s in np.linspace(0, 1, 50):
            p = a + s * (b - a)
            grid.mark_footprint(p[0], p[1], radius, t=0)
    assert grid.coverage() == 1.0


def test_assignment_matches_nearest_strip():
    starts = [(300, 0), (50, 0), (200, 0)]           # deliberately out of order
    entries = [(25, 0), (175, 0), (325, 0)]
    assert assign_regions(starts, entries) == [2, 0, 1]


def test_assignment_needs_one_region_per_drone():
    with pytest.raises(ValueError):
        assign_regions([(0, 0)], [(0, 0), (1, 1)])


def test_static_partition_gives_each_drone_a_different_strip():
    planner = StaticPartition(400, 400, spacing=45, repeats=2)
    plans = planner.plan([(100, 0), (200, 0), (300, 0)])
    assert len(plans) == 3
    assert sorted(planner.assignment) == [0, 1, 2]
    for plan, idx in zip(plans, planner.assignment):
        assert all(planner.regions[idx].contains(*w) for w in plan)


def test_repeats_loop_back_to_the_same_start_corner():
    """Looped sweeps (not back-and-forth) so every cell has the same revisit gap."""
    planner = StaticPartition(100, 100, spacing=50, repeats=2)
    plan = planner.plan([(50, 0)])[0]
    half = len(plan) // 2
    assert all(np.allclose(a, b) for a, b in zip(plan[:half], plan[half:]))


# --- Week 3: reassign on failure ------------------------------------------


def test_assign_min_cost_finds_cheapest_matching():
    cost = np.array([[1, 9, 9], [9, 9, 1], [9, 1, 9]])
    assert assign_min_cost(cost) == [0, 2, 1]


def test_lawnmower_from_starts_at_nearest_corner_and_covers_same_ground():
    r = Region(0, 100, 0, 400)
    base = lawnmower(r, 45)
    for start in [(0, 0), (100, 0), (0, 400), (100, 400)]:
        wps = lawnmower_from(r, 45, start)
        assert np.linalg.norm(wps[0] - np.array(start)) < 30          # begins in that corner
        assert sorted(map(tuple, np.round(wps, 6))) == sorted(map(tuple, np.round(base, 6)))


def test_reassign_initial_plan_is_identical_to_static():
    starts = [(100, 0), (200, 0), (300, 0)]
    a = StaticPartition(400, 400, 45).plan(starts)
    b = ReassignOnFailure(400, 400, 45).plan(starts)
    assert all(np.allclose(np.array(p), np.array(q)) for p, q in zip(a, b))


def test_replan_splits_arena_among_survivors_and_keeps_them_close():
    planner = ReassignOnFailure(400, 400, 45)
    planner.plan([(100, 0), (200, 0), (300, 0)])
    # Drone 1 (middle strip) lost; drone 0 is in the left strip, drone 2 in the right.
    plans = planner.replan({0: (60, 200), 2: (330, 200)})
    assert sorted(plans) == [0, 2]
    left, right = Region(0, 200, 0, 400), Region(200, 400, 0, 400)
    assert all(left.contains(*w) for w in plans[0])      # each survivor widens its own side
    assert all(right.contains(*w) for w in plans[2])


def test_replan_with_one_survivor_covers_whole_arena():
    planner = ReassignOnFailure(400, 400, 45)
    plans = planner.replan({2: (300, 100)})
    xs = [w[0] for w in plans[2]]
    assert min(xs) < 30 and max(xs) > 370
    assert planner.replan({}) == {}
