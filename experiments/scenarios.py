"""Named failure scenarios, shared by every method so comparisons are like for like.

Drone ids come from the launch line (left to right at x = 100, 200, 300 m).
With 3 drones the static assignment gives drone 1 the middle strip, so the
single-failure scenarios knock out the middle of the arena: the case where
the lost area borders two survivors. "double" then also loses drone 0
(an edge strip), leaving one drone to search everything.
"""
from __future__ import annotations

from sim2d.failures import KINDS, FailureEvent

# scenario name -> [(drone_id, failure time in s), ...]
SCENARIOS: dict[str, list[tuple[int, float]]] = {
    "none": [],
    "early": [(1, 150.0)],
    "mid": [(1, 450.0)],
    "late": [(1, 700.0)],
    "double": [(1, 300.0), (0, 500.0)],
}


def failures_for(scenario: str, kind: str = "battery") -> list[FailureEvent]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {sorted(SCENARIOS)}")
    if kind not in KINDS:
        raise ValueError(f"unknown failure kind {kind!r}; expected one of {KINDS}")
    return [FailureEvent(drone_id=i, t=t, kind=kind) for i, t in SCENARIOS[scenario]]
