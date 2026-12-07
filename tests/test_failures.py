import numpy as np
import pytest

from sim2d.failures import FailureEvent
from sim2d.sim import SimConfig, Simulation
from swarm.failure_detector import HeartbeatMonitor


# --- failure injection (simulator) ----------------------------------------
def _sim(failures):
    sim = Simulation(SimConfig(seed=0), failures=failures)
    for d in sim.drones:                       # simple plan: fly straight up the arena
        d.set_waypoints([(d.pos[0], 400.0)])
    return sim


def test_battery_failure_stops_drone_at_scheduled_time():
    sim = _sim([FailureEvent(drone_id=1, t=10.0, kind="battery")])
    sim.run(9.5)
    assert sim.drones[1].alive
    sim.run(0.5)                               # now t = 10.0
    d = sim.drones[1]
    assert not d.alive and d.battery == 0.0
    frozen = d.pos.copy()
    sim.run(20.0)
    assert np.allclose(d.pos, frozen)          # a dead drone does not move
    assert [f.drone_id for f in sim.failure_log] == [1]


def test_comms_failure_returns_home_and_stops_contributing():
    sim = _sim([FailureEvent(drone_id=0, t=10.0, kind="comms")])
    sim.run(10.0)
    d = sim.drones[0]
    assert d.alive and not d.link_up and not d.contributing
    seen_before = sim.grid.seen_mask().copy()
    sim.run(30.0)                              # 100 m up, back down at 10 m/s: home by now
    assert np.allclose(d.pos, d.home)
    # It flew back over its own track, but nothing it saw reached the shared grid:
    # the only new cells come from the other two drones' columns.
    new_cols = np.nonzero((sim.grid.seen_mask() & ~seen_before).any(axis=0))[0]
    assert all(abs((c + 0.5) * 10 - d.home[0]) > 25 for c in new_cols)


def test_failures_do_not_change_target_path():
    """Fair comparison: the same seed gives the same target path whatever fails."""
    a = _sim([])
    b = _sim([FailureEvent(0, 5.0, "battery"), FailureEvent(2, 8.0, "comms")])
    a.run(60.0)
    b.run(60.0)
    assert np.allclose(np.array(a.history.target_pos), np.array(b.history.target_pos))


def test_bad_failure_events_are_rejected():
    with pytest.raises(ValueError):
        FailureEvent(0, 10.0, "engine")
    with pytest.raises(ValueError):
        Simulation(SimConfig(), failures=[FailureEvent(7, 10.0, "battery")])


# --- heartbeat detector (swarm) --------------------------------------------
def test_monitor_declares_silent_drone_after_timeout():
    m = HeartbeatMonitor([0, 1, 2], timeout=3.0)
    for t in range(11):                     # 1 Hz heartbeats; drone 1 stops after t = 5
        for i in (0, 2):
            m.beat(i, t)
        if t <= 5:
            m.beat(1, t)
        newly = m.check(t)
        if t < 9:
            assert newly == []                 # 8 - 5 = 3 is not *more* than the timeout
        elif t == 9:
            assert newly == [1]
        else:
            assert newly == []                 # reported once, not every check
    assert m.alive_ids == [0, 2]
    assert m.declared_failed == {1: 9}


def test_monitor_catches_drone_that_never_beats_and_ignores_late_beats():
    m = HeartbeatMonitor([0, 1], timeout=2.0)
    m.beat(0, 2.5)
    assert m.check(2.5) == [1]                 # silent since t0 = 0
    m.beat(1, 3.0)                             # comes back: stays written off
    assert m.alive_ids == [0]
