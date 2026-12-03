"""Fixed-timestep 2D simulation loop with a recorded history."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim2d.entities import Drone, Sensor, Target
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
    drone_battery: list[np.ndarray] = field(default_factory=list)
    target_pos: list[np.ndarray] = field(default_factory=list)
    coverage: list[float] = field(default_factory=list)


class Simulation:
    """Owns the world. Controllers act by setting drone waypoints between steps."""

    def __init__(self, cfg: SimConfig, start_positions=None):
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
    def _observe(self) -> None:
        for d in self.drones:
            if not d.alive:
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
        h.drone_battery.append(np.array([d.battery for d in self.drones]))
        h.target_pos.append(self.target.pos.copy())
        h.coverage.append(self.grid.coverage())
