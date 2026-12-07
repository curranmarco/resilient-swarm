"""Heartbeat-timeout failure detector.

Every healthy drone sends a small "I'm alive" message at a fixed rate (MAVLink
drones send HEARTBEAT at 1 Hz). The coordinator remembers when it last heard
from each drone; if a drone has been silent for longer than `timeout`, it is
declared failed.

This is the only failure information the allocators get. They are never told
*why* a drone went quiet (battery or comms), and they find out late: the gap
between the real failure and the declaration is the detection latency, which
the experiment measures.

Simulator-independent: drone ids and timestamps in, failed ids out.
"""
from __future__ import annotations


class HeartbeatMonitor:
    def __init__(self, drone_ids, timeout: float = 3.0, t0: float = 0.0):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        # Treat the start of the mission as a heartbeat from everyone, so a drone
        # that never says anything is still caught after `timeout` seconds.
        self.last_heard: dict[int, float] = {i: t0 for i in drone_ids}
        self.declared_failed: dict[int, float] = {}   # drone id -> time it was declared

    def beat(self, drone_id: int, t: float) -> None:
        """Record a heartbeat. Heartbeats from a drone already declared failed are
        ignored: once a drone is written off, its area has been handed to others,
        and taking it back is a different feature (re-joining) we do not need."""
        if drone_id in self.declared_failed:
            return
        self.last_heard[drone_id] = max(t, self.last_heard.get(drone_id, t))

    def check(self, t: float) -> list[int]:
        """Declare every drone silent for more than `timeout`. Returns only the
        drones newly declared on this call (sorted), so a caller can re-plan once."""
        newly = sorted(
            i for i, last in self.last_heard.items()
            if i not in self.declared_failed and t - last > self.timeout
        )
        for i in newly:
            self.declared_failed[i] = t
        return newly

    @property
    def alive_ids(self) -> list[int]:
        """Drones not (yet) declared failed, sorted."""
        return sorted(i for i in self.last_heard if i not in self.declared_failed)
