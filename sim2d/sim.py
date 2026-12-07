"""Fixed-timestep 2D simulation loop with a recorded history."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim2d.entities import Drone, Sensor, Target
from sim2d.failures import FailureEvent
from swarm.world import CoverageGrid


@dataclass
class SimConfig:
    width: float = 400.0       # m
    height: float = 400.0      # m
    cell_size: float = 10.0    # m
    dt: float = 0.5            # s
    n_drones: int = 3
    drone_speed: float = 10.0  # m/s
    target_speed: float = 1.5  # m/s (walking pace)
    sensor_radius: float = 25.0
    p_detect: float = 0.8
    seed: int = 0
    record_grid_every: int = 0  # >0: keep a copy of the grid's last_seen every N steps (for GIFs)


@dataclass
class Detection:
    t: float
    drone_id: int
    target_pos: tuple[float, float]


@dataclass
class History:
    t: list[float] = field(default_factory=list)
    drone_pos: list[np.ndarray] = field(default_factory=list)   # each (n_drones, 2)
    drone_alive: list[np.ndarray] = field(default_factory=list)
    drone_link: list[np.ndarray] = field(default_factory=list)
    drone_battery: list[np.ndarray] = field(default_factory=list)
    target_pos: list[np.ndarray] = field(default_factory=list)
    coverage: list[float] = field(default_factory=list)
    # history index -> copy of grid.last_seen at that moment (only if record_grid_every > 0)
    grid_last_seen: dict[int, np.ndarray] = field(default_factory=dict)


class Simulation:
    """Owns the world. Controllers act by setting drone waypoints between steps.

    `failures` is a list of FailureEvent applied at their scheduled times.
    The simulator knows the truth about failures (failure_log); controllers
    are not told and must work it out from heartbeats.
    """

    def __init__(self, cfg: SimConfig, start_positions=None, failures=()):
        self.cfg = cfg
        # Separate streams so that changing the drone plan never changes the target's path.
        ss = np.random.SeedSequence(cfg.seed)
        target_seed, sensor_seed = ss.spawn(2)
        self.target_rng = np.random.default_rng(target_seed)
        self.sensor_rng = np.random.default_rng(sensor_seed)

        self.grid = CoverageGrid(cfg.width, cfg.height, cfg.cell_size)
        self.sensor = Sensor(cfg.sensor_radius, cfg.p_detect)

        if start_positions is None:
            # Line up at the bottom edge, like a launch point.
            xs = np.linspace(0, cfg.width, cfg.n_drones + 2)[1:-1]
            start_positions = [(x, 0.0) for x in xs]
        self.drones = [
            Drone(id=i, pos=p, max_speed=cfg.drone_speed)
            for i, p in enumerate(start_positions)
        ]
        self.target = Target(
            pos=self.target_rng.uniform([0, 0], [cfg.width, cfg.height]),
            speed=cfg.target_speed,
            width=cfg.width,
            height=cfg.height,
            rng=self.target_rng,
        )
        for f in failures:
            if not 0 <= f.drone_id < len(self.drones):
                raise ValueError(f"failure for unknown drone {f.drone_id}")
        self.pending_failures: list[FailureEvent] = sorted(failures, key=lambda f: f.t)
        self.failure_log: list[FailureEvent] = []   # failures that have happened, in order
        self.t = 0.0
        self.detections: list[Detection] = []
        self.history = History()
        self._observe()   # t = 0 snapshot

    # ------------------------------------------------------------------
    @property
    def first_detection_time(self) -> float | None:
        return self.detections[0].t if self.detections else None

    def step(self) -> None:
        dt = self.cfg.dt
        self.t += dt
        self._apply_failures()
        self.target.step(dt)
        for d in self.drones:
            d.step(dt)
        self._observe()

    def run(self, duration: float, stop_on_detection: bool = False) -> None:
        n = round(duration / self.cfg.dt)
        for _ in range(n):
            self.step()
            if stop_on_detection and self.detections:
                break
            if not any(d.alive for d in self.drones):
                break

    # ------------------------------------------------------------------
    def _apply_failures(self) -> None:
        # The 1e-9 absorbs float drift in t (0.5 s steps add up exactly, but be safe).
        while self.pending_failures and self.pending_failures[0].t <= self.t + 1e-9:
            f = self.pending_failures.pop(0)
            drone = self.drones[f.drone_id]
            if f.kind == "battery":
                drone.fail_battery()
            else:
                drone.fail_comms()
            self.failure_log.append(f)

    def _observe(self) -> None:
        for d in self.drones:
            # A drone with a dead link may still see the target, but the team never
            # hears about it, so it neither covers cells nor counts as a detection.
            if not d.contributing:
                continue
            self.grid.mark_footprint(d.pos[0], d.pos[1], self.sensor.radius, self.t)
            if self.sensor.detect(d.pos, self.target.pos, self.sensor_rng):
                self.detections.append(
                    Detection(self.t, d.id, (float(self.target.pos[0]), float(self.target.pos[1])))
                )
        h = self.history
        h.t.append(self.t)
        h.drone_pos.append(np.array([d.pos for d in self.drones]))
        h.drone_alive.append(np.array([d.alive for d in self.drones]))
        h.drone_link.append(np.array([d.link_up for d in self.drones]))
        h.drone_battery.append(np.array([d.battery for d in self.drones]))
        h.target_pos.append(self.target.pos.copy())
        h.coverage.append(self.grid.coverage())
        k = len(h.t) - 1
        if self.cfg.record_grid_every and k % self.cfg.record_grid_every == 0:
            h.grid_last_seen[k] = self.grid.last_seen.copy()
