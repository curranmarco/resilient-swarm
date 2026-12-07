"""Coverage grid: the shared world model.

Simulator-independent: it only knows about positions and a sensor radius,
so the same class can be reused by the ROS 2 layer later.
"""
from __future__ import annotations

import numpy as np


class CoverageGrid:
    """Square-cell grid over a rectangular arena.

    Each cell stores the time it was first seen and the time it was last seen
    (NaN = never seen). A cell counts as seen when its centre lies within a
    sensor footprint.

    first_seen answers "has this ever been searched?" (classic coverage %).
    last_seen answers "how stale is our picture here?" (fresh coverage), which
    is what drops when a drone dies and its area stops being revisited.
    """

    def __init__(self, width: float, height: float, cell_size: float):
        if width <= 0 or height <= 0 or cell_size <= 0:
            raise ValueError("width, height and cell_size must be positive")
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.nx = int(np.ceil(width / cell_size))
        self.ny = int(np.ceil(height / cell_size))
        self.first_seen = np.full((self.ny, self.nx), np.nan)
        self.last_seen = np.full((self.ny, self.nx), np.nan)
        # Cell centres, shape (ny, nx)
        xs = (np.arange(self.nx) + 0.5) * cell_size
        ys = (np.arange(self.ny) + 0.5) * cell_size
        self._cx, self._cy = np.meshgrid(xs, ys)

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """(row, col) of the cell containing point (x, y), clipped to the grid."""
        col = int(np.clip(x // self.cell_size, 0, self.nx - 1))
        row = int(np.clip(y // self.cell_size, 0, self.ny - 1))
        return row, col

    def mark_footprint(self, x: float, y: float, radius: float, t: float) -> int:
        """Mark cells whose centre is within `radius` of (x, y) as seen at time t.

        Returns the number of newly seen cells (never seen before).
        """
        inside = (self._cx - x) ** 2 + (self._cy - y) ** 2 <= radius ** 2
        new = inside & np.isnan(self.first_seen)
        self.first_seen[new] = t
        self.last_seen[inside] = t
        return int(new.sum())

    def seen_mask(self) -> np.ndarray:
        return ~np.isnan(self.first_seen)

    def coverage(self) -> float:
        """Fraction of cells seen at least once, in [0, 1]."""
        return float(self.seen_mask().sum()) / self.n_cells

    def fresh_coverage(self, t: float, horizon: float) -> float:
        """Fraction of cells seen within the last `horizon` seconds before time t."""
        with np.errstate(invalid="ignore"):   # NaN comparisons are False, which is what we want
            fresh = self.last_seen >= t - horizon
        return float(fresh.sum()) / self.n_cells
