"""Failure injection for the 2D simulator.

A failure is scheduled before the run ("drone 1 loses comms at t = 450 s") and
applied by the simulator at that time, so every allocator faces exactly the
same failure. Two kinds, matching the two ways a real drone drops out:

    battery  The drone dies where it is: stops moving, stops sensing.
    comms    The datalink drops. The drone is physically fine, so (like PX4's
             default datalink-loss failsafe) it abandons the mission and flies
             back to its launch point. Its sensor may still see things, but
             nothing reaches the team, so it no longer counts for coverage or
             detections.

In both cases the drone's heartbeats stop, which is the only thing the team's
failure detector can observe.
"""
from __future__ import annotations

from dataclasses import dataclass

KINDS = ("battery", "comms")


@dataclass(frozen=True)
class FailureEvent:
    drone_id: int
    t: float      # s, mission time at which the failure happens
    kind: str     # "battery" or "comms"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown failure kind {self.kind!r}; expected one of {KINDS}")
        if self.t < 0:
            raise ValueError("failure time must be >= 0")
