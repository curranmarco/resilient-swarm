import numpy as np
import pytest

from sim2d.entities import Drone, Sensor, Target
from sim2d.scripted import strip_sweeps
from sim2d.sim import SimConfig, Simulation
from swarm.world import CoverageGrid


# ---------------- CoverageGrid ----------------
def test_grid_shape_rounds_up():
    g = CoverageGrid(95, 40, 10)
    assert (g.ny, g.nx) == (4, 10)
    assert g.coverage() == 0.0


def test_footprint_marks_only_new_cells_and_keeps_first_time():
    g = CoverageGrid(100, 100, 10)
    n1 = g.mark_footprint(50, 50, 15, t=1.0)
    assert n1 > 0
    assert g.mark_footprint(50, 50, 15, t=2.0) == 0          # nothing new
    assert np.nanmax(g.first_seen) == 1.0                    # first time kept


def test_full_coverage():
    g = CoverageGrid(100, 100, 10)
    g.mark_footprint(50, 50, 200, t=0.0)
    assert g.coverage() == 1.0


def test_cell_of_clips():
    g = CoverageGrid(100, 100, 10)
    assert g.cell_of(-5, 250) == (9, 0)


def test_grid_rejects_bad_size():
    with pytest.raises(ValueError):
        CoverageGrid(100, 100, 0)


# ---------------- Drone ----------------
def test_drone_reaches_waypoint_without_overshoot():
    d = Drone(0, pos=(0, 0), max_speed=10)
    d.set_waypoints([(15, 0)])
    d.step(1.0)
    assert np.allclose(d.pos, (10, 0))
    d.step(1.0)
    assert np.allclose(d.pos, (15, 0)) and not d.waypoints


def test_drone_uses_leftover_budget_on_next_waypoint():
    d = Drone(0, pos=(0, 0), max_speed=10)
    d.set_waypoints([(5, 0), (5, 10)])
    d.step(1.0)
    assert np.allclose(d.pos, (5, 5))


def test_drone_dies_when_battery_empty():
    d = Drone(0, pos=(0, 0), drain_per_s=0.5)
    d.set_waypoints([(100, 0)])
    d.step(1.0)
    assert d.alive
    d.step(1.0)
    assert not d.alive
    p = d.pos.copy()
    d.step(1.0)
    assert np.allclose(d.pos, p)   # dead drones don't move


# ---------------- Target / Sensor ----------------
def test_target_stays_in_arena():
    rng = np.random.default_rng(1)
    t = Target(pos=(50, 50), speed=5, width=100, height=100, rng=rng)
    for _ in range(2000):
        t.step(0.5)
        assert 0 <= t.pos[0] <= 100 and 0 <= t.pos[1] <= 100


def test_sensor_never_detects_out_of_range():
    s = Sensor(radius=10, p_detect=1.0)
    rng = np.random.default_rng(0)
    assert s.detect(np.array([0, 0]), np.array([5, 5]), rng)
    assert not s.detect(np.array([0, 0]), np.array([20, 0]), rng)


# ---------------- Simulation ----------------
def _run(seed):
    cfg = SimConfig(seed=seed)
    sim = Simulation(cfg)
    for d, plan in zip(sim.drones, strip_sweeps(cfg.width, cfg.height, 3, 45, repeats=10)):
        d.set_waypoints(plan)
    sim.run(900)
    return sim


def test_repeated_sweep_reverses_direction():
    one = strip_sweeps(100, 100, 1, 50, repeats=1)[0]
    two = strip_sweeps(100, 100, 1, 50, repeats=2)[0]
    assert len(two) == 2 * len(one)
    assert np.allclose(two[len(one)], one[-1])   # second pass starts where the first ended


def test_same_seed_is_reproducible():
    a, b = _run(3), _run(3)
    assert a.first_detection_time == b.first_detection_time
    assert np.allclose(a.history.target_pos, b.history.target_pos)


def test_target_path_independent_of_drone_plan():
    cfg = SimConfig(seed=5)
    idle = Simulation(cfg)
    idle.run(100)
    moving = Simulation(cfg)
    for d, plan in zip(moving.drones, strip_sweeps(cfg.width, cfg.height, 3, 45)):
        d.set_waypoints(plan)
    moving.run(100)
    assert np.allclose(idle.history.target_pos, moving.history.target_pos)


def test_week1_done_criterion_three_drones_sweep_and_detect():
    """Done when: 3 drones can be scripted to sweep the arena and detect the target."""
    found = 0
    for seed in range(10):
        sim = _run(seed)
        assert sim.grid.coverage() > 0.95
        found += sim.first_detection_time is not None
    assert found >= 9
