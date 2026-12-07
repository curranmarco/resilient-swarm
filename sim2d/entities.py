"""Drones, target and sensor for the Level-0 2D simulator."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Drone:
    """Point-mass drone that flies straight to its next waypoint at max speed.

    Battery is a fraction in [0, 1] drained at a constant rate while alive
    (hovering costs the same as flying, which is close enough for multirotors).

    Two flags describe its state, because a drone can drop out in two ways:
      alive    physically flying (False after a crash / battery death)
      link_up  its datalink works, so its observations and heartbeats reach
               the team (False after a comms loss)
    Only a drone that is both alive and linked contributes to the mission.
    """

    id: int
    pos: np.ndarray
    max_speed: float = 10.0          # m/s
    battery: float = 1.0             # fraction
    drain_per_s: float = 1.0 / 900   # full battery lasts 15 min
    waypoints: list[np.ndarray] = field(default_factory=list)
    alive: bool = True
    link_up: bool = True
    home: np.ndarray | None = None   # launch point; defaults to the start position

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float)
        self.home = self.pos.copy() if self.home is None else np.asarray(self.home, dtype=float)

    @property
    def contributing(self) -> bool:
        """True if this drone's sensing and heartbeats reach the team."""
        return self.alive and self.link_up

    def fail_battery(self) -> None:
        """Battery death: the drone stops where it is."""
        self.battery = 0.0
        self.alive = False
        self.waypoints = []

    def fail_comms(self) -> None:
        """Datalink loss: the drone drops the mission and returns to launch."""
        self.link_up = False
        self.set_waypoints([self.home])

    def set_waypoints(self, waypoints) -> None:
        self.waypoints = [np.asarray(w, dtype=float) for w in waypoints]

    def step(self, dt: float) -> None:
        if not self.alive:
            return
        self.battery = max(0.0, self.battery - self.drain_per_s * dt)
        if self.battery <= 0.0:
            self.alive = False
            return
        budget = self.max_speed * dt
        # Consume as many waypoints as this step's travel budget allows.
        while self.waypoints and budget > 0:
            delta = self.waypoints[0] - self.pos
            dist = float(np.hypot(*delta))
            if dist <= budget:
                self.pos = self.waypoints.pop(0).copy()
                budget -= dist
            else:
                self.pos = self.pos + delta / dist * budget
                budget = 0.0


@dataclass
class Target:
    """Ground target doing a random-waypoint walk inside the arena."""

    pos: np.ndarray
    speed: float
    width: float
    height: float
    rng: np.random.Generator
    goal: np.ndarray | None = None

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float)
        if self.goal is None:
            self.goal = self._new_goal()

    def _new_goal(self) -> np.ndarray:
        return self.rng.uniform([0.0, 0.0], [self.width, self.height])

    def step(self, dt: float) -> None:
        delta = self.goal - self.pos
        dist = float(np.hypot(*delta))
        step = self.speed * dt
        if dist <= step:
            self.pos = self.goal.copy()
            self.goal = self._new_goal()
        else:
            self.pos = self.pos + delta / dist * step


@dataclass
class Sensor:
    """Downward camera abstraction: fixed footprint radius, per-step detection probability."""

    radius: float = 25.0   # m
    p_detect: float = 0.8  # probability of detecting a target inside the footprint, per step

    def in_range(self, drone_pos: np.ndarray, target_pos: np.ndarray) -> bool:
        return float(np.hypot(*(drone_pos - target_pos))) <= self.radius

    def detect(self, drone_pos, target_pos, rng: np.random.Generator) -> bool:
        return self.in_range(drone_pos, target_pos) and rng.random() < self.p_detect
